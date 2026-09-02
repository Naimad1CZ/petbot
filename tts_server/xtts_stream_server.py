import argparse
import itertools
import logging
import queue
import re
import time
from pathlib import Path
from typing import Any, Iterator

import torch
from flask import Flask, Response, jsonify, request, stream_with_context

from TTS.api import TTS

from czech_text_normalizer import CzechTextNormalizer
from morphodita_downloader import ensure_czech_model


logger = logging.getLogger("xtts_stream_server")
logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s - %(message)s")

class WorkerContext:
    def __init__(self, worker_id: int, tts: TTS):
        self.worker_id = worker_id
        self.tts = tts
        self.xtts = tts.synthesizer.tts_model
        self.sample_rate = int(tts.synthesizer.output_sample_rate)
        self.latent_cache: dict[str, tuple[torch.Tensor, torch.Tensor]] = {}


def _parse_bool(value: Any, default: bool) -> bool:
    if value is None:
        return default
    if isinstance(value, bool):
        return value
    return str(value).strip().lower() in {"1", "true", "yes", "on"}


def _ensure_list(value: Any) -> list[str] | None:
    if value is None:
        return None
    if isinstance(value, list):
        return [str(v) for v in value if str(v).strip()]
    text = str(value).strip()
    if not text:
        return None
    if "," in text:
        return [p.strip() for p in text.split(",") if p.strip()]
    return [text]


def _flatten_csv_args(values: list[str] | None) -> list[str]:
    if not values:
        return []
    out: list[str] = []
    for value in values:
        items = _ensure_list(value)
        if items:
            out.extend(items)
    return out


def _pcm16_bytes(chunk: torch.Tensor) -> bytes:
    # XTTS returns float waveform chunks in [-1, 1].
    chunk = chunk.detach().cpu().clamp(-1.0, 1.0)
    return (chunk * 32767.0).to(torch.int16).numpy().tobytes()


def _fmt_bytes(num_bytes: int) -> str:
    value = float(num_bytes)
    for unit in ("B", "KiB", "MiB", "GiB", "TiB"):
        if value < 1024.0 or unit == "TiB":
            return f"{value:.1f} {unit}"
        value /= 1024.0
    return f"{num_bytes} B"


def _fmt_delta(num_bytes: int) -> str:
    sign = "+" if num_bytes >= 0 else "-"
    return f"{sign}{_fmt_bytes(abs(num_bytes))}"


def _cuda_memory_snapshot(device: str) -> dict[str, int] | None:
    if not device.startswith("cuda") or not torch.cuda.is_available():
        return None

    dev = torch.device(device)
    torch.cuda.synchronize(dev)

    free_bytes, total_bytes = torch.cuda.mem_get_info(dev)
    allocated_bytes = torch.cuda.memory_allocated(dev)
    reserved_bytes = torch.cuda.memory_reserved(dev)
    max_allocated_bytes = torch.cuda.max_memory_allocated(dev)
    max_reserved_bytes = torch.cuda.max_memory_reserved(dev)

    return {
        "allocated": allocated_bytes,
        "reserved": reserved_bytes,
        "max_allocated": max_allocated_bytes,
        "max_reserved": max_reserved_bytes,
        "free": free_bytes,
        "total": total_bytes,
        "used_global": total_bytes - free_bytes,
    }


def _log_cuda_memory(tag: str, device: str, include_processes: bool = False) -> None:
    snapshot = _cuda_memory_snapshot(device)
    if snapshot is None:
        logger.info("[%s] CUDA memory: device=%s (CUDA not in use)", tag, device)
        return

    logger.info(
        "[%s] CUDA memory: allocated=%s reserved=%s peak_allocated=%s peak_reserved=%s used_global=%s free=%s total=%s",
        tag,
        _fmt_bytes(snapshot["allocated"]),
        _fmt_bytes(snapshot["reserved"]),
        _fmt_bytes(snapshot["max_allocated"]),
        _fmt_bytes(snapshot["max_reserved"]),
        _fmt_bytes(snapshot["used_global"]),
        _fmt_bytes(snapshot["free"]),
        _fmt_bytes(snapshot["total"]),
    )

    if include_processes:
        try:
            proc_dump = torch.cuda.list_gpu_processes(device)
            logger.info("[%s] CUDA processes:\n%s", tag, proc_dump)
        except Exception as exc:
            logger.debug("[%s] Could not list GPU processes: %s", tag, exc)


def _extract_latents_from_speaker_data(speaker_name: str, speaker_data: Any) -> tuple[torch.Tensor, torch.Tensor]:
    if isinstance(speaker_data, dict):
        gpt_cond_latent = speaker_data.get("gpt_cond_latent")
        if gpt_cond_latent is None:
            gpt_cond_latent = speaker_data.get("gpt_conditioning_latents")
        speaker_embedding = speaker_data.get("speaker_embedding")
        if gpt_cond_latent is not None and speaker_embedding is not None:
            return gpt_cond_latent, speaker_embedding

        tensor_values = [v for v in speaker_data.values() if torch.is_tensor(v)]
        if len(tensor_values) >= 2:
            return tensor_values[0], tensor_values[1]

        raise ValueError(
            f"Speaker '{speaker_name}' exists but has unsupported latent structure. "
            f"Available keys: {sorted(speaker_data.keys())}"
        )

    if isinstance(speaker_data, (list, tuple)) and len(speaker_data) >= 2:
        if torch.is_tensor(speaker_data[0]) and torch.is_tensor(speaker_data[1]):
            return speaker_data[0], speaker_data[1]

    raise ValueError(f"Speaker '{speaker_name}' has unsupported value type: {type(speaker_data).__name__}")


def _resolve_latents(
    worker: WorkerContext,
    speaker: str | None,
    speaker_wav: list[str] | None,
) -> tuple[torch.Tensor, torch.Tensor, str, bool]:
    if speaker:
        cache_key = f"speaker::{speaker}"
        if cache_key in worker.latent_cache:
            gpt_cond_latent, speaker_embedding = worker.latent_cache[cache_key]
            return gpt_cond_latent, speaker_embedding, "speaker", True

        speaker_table = getattr(worker.xtts.speaker_manager, "speakers", {}) if worker.xtts.speaker_manager else {}
        selected_speaker = speaker
        if speaker not in speaker_table and isinstance(speaker, str):
            casefold_map = {str(name).casefold(): name for name in speaker_table.keys()}
            selected_speaker = casefold_map.get(speaker.casefold(), speaker)

        if selected_speaker in speaker_table:
            speaker_data = speaker_table[selected_speaker]
            gpt_cond_latent, speaker_embedding = _extract_latents_from_speaker_data(selected_speaker, speaker_data)
            worker.latent_cache[cache_key] = (gpt_cond_latent, speaker_embedding)
            return gpt_cond_latent, speaker_embedding, "speaker", False

        if not speaker_wav:
            valid = sorted(speaker_table.keys()) if speaker_table else []
            raise ValueError(
                f"Unknown speaker '{speaker}'. Provide a valid XTTS speaker name or speaker_wav."
                + (f" Available speakers: {valid}" if valid else "")
            )

    if speaker_wav:
        normalized = [str(Path(p).expanduser().resolve()) for p in speaker_wav]
        cache_key = "wav::" + "|".join(normalized)
        if cache_key not in worker.latent_cache:
            gpt_cond_latent, speaker_embedding = worker.xtts.get_conditioning_latents(audio_path=normalized)
            worker.latent_cache[cache_key] = (gpt_cond_latent, speaker_embedding)
            return gpt_cond_latent, speaker_embedding, "speaker_wav", False

        gpt_cond_latent, speaker_embedding = worker.latent_cache[cache_key]
        return gpt_cond_latent, speaker_embedding, "speaker_wav", True

    raise ValueError(
        "Provide either 'speaker' (preset XTTS speaker) or 'speaker_wav' (path/list of wav files). "
        "Call GET /api/speakers to list available preset speakers."
    )


def create_app(
    model_name: str,
    device: str,
    default_language: str,
    default_speaker: str | None = None,
    preload_speakers: list[str] | None = None,
    workers_count: int = 1,
    czech_normalizer: bool = True,
) -> Flask:
    app = Flask(__name__)

    if workers_count < 1:
        raise ValueError("workers_count must be >= 1")

    normalizer: CzechTextNormalizer | None = None
    _normalizer_lock = __import__("threading").Lock()

    def _get_normalizer() -> CzechTextNormalizer:
        """Return the Czech normalizer, lazily downloading the model if needed."""
        nonlocal normalizer
        if normalizer is not None:
            return normalizer
        with _normalizer_lock:
            if normalizer is not None:
                return normalizer
            logger.info("Ensuring Czech MorphoDiTa model is available...")
            tagger_path = ensure_czech_model(models_dir="models")
            normalizer = CzechTextNormalizer(str(tagger_path))
            logger.info("CzechTextNormalizer ready (tagger: %s)", tagger_path)
            return normalizer

    if czech_normalizer:
        _get_normalizer()

    workers: list[WorkerContext] = []
    sample_rate: int | None = None

    if device.startswith("cuda") and torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats(torch.device(device))
        _log_cuda_memory("startup/before_load", device, include_processes=True)

    for idx in range(workers_count):
        worker_id = idx + 1
        logger.info("Loading worker %d/%d: model '%s' on %s...", worker_id, workers_count, model_name, device)

        before = _cuda_memory_snapshot(device)

        tts = TTS(model_name).to(device)
        if "xtts" not in tts.model_name.lower():
            raise RuntimeError(f"Model '{tts.model_name}' is not XTTS. This server expects XTTS.")

        after = _cuda_memory_snapshot(device)
        if before is not None and after is not None:
            logger.info(
                "[worker:%d] load delta: allocated=%s reserved=%s used_global=%s",
                worker_id,
                _fmt_delta(after["allocated"] - before["allocated"]),
                _fmt_delta(after["reserved"] - before["reserved"]),
                _fmt_delta(after["used_global"] - before["used_global"]),
            )

        worker = WorkerContext(worker_id=worker_id, tts=tts)
        if sample_rate is None:
            sample_rate = worker.sample_rate
        elif sample_rate != worker.sample_rate:
            raise RuntimeError(
                f"Workers have inconsistent sample rates: {sample_rate} vs {worker.sample_rate}."
            )
        workers.append(worker)

        _log_cuda_memory(f"worker:{worker_id}/after_load", device)

    assert sample_rate is not None
    request_counter = itertools.count(1)

    if workers[0].tts.speakers:
        logger.info("Loaded %d speakers. Example: %s", len(workers[0].tts.speakers), workers[0].tts.speakers[:5])
    if default_speaker:
        logger.info("Default speaker: %s", default_speaker)

    available_workers: queue.Queue[int] = queue.Queue()
    for idx in range(workers_count):
        available_workers.put(idx)

    if preload_speakers:
        unique_speakers = list(dict.fromkeys([s.strip() for s in preload_speakers if s and s.strip()]))
        logger.info("Preloading %d speaker(s) into latent cache for each worker...", len(unique_speakers))
        for worker in workers:
            loaded = 0
            failed = 0
            for speaker_name in unique_speakers:
                try:
                    _resolve_latents(worker, speaker_name, None)
                    loaded += 1
                except Exception as exc:
                    failed += 1
                    logger.warning("Worker %d preload failed for '%s': %s", worker.worker_id, speaker_name, exc)
            logger.info("Worker %d preload finished: loaded=%d failed=%d", worker.worker_id, loaded, failed)

    _log_cuda_memory("startup/after_preload", device)

    def _warmup_worker(worker: WorkerContext, language: str, speaker: str | None) -> None:
        warm_text = "Ahoj."
        if speaker is None:
            raise ValueError("Warmup needs a speaker. Set default speaker or preload at least one speaker.")

        logger.info("Warmup worker %d started with speaker '%s'...", worker.worker_id, speaker)

        gpt_cond_latent, speaker_embedding, _, _ = _resolve_latents(worker, speaker, None)

        start = time.perf_counter()
        chunks_count = 0

        with torch.inference_mode():
            for _chunk in worker.xtts.inference_stream(
                    text=warm_text,
                    language=language,
                    gpt_cond_latent=gpt_cond_latent,
                    speaker_embedding=speaker_embedding,
                    stream_chunk_size=20,
                    overlap_wav_len=1024,
                    temperature=0.75,
                    speed=1.0,
                    enable_text_splitting=False,
            ):
                chunks_count += 1

        if device.startswith("cuda"):
            torch.cuda.synchronize()

        logger.info(
            "Warmup worker %d finished in %.3fs (chunks=%d)",
            worker.worker_id,
            time.perf_counter() - start,
            chunks_count,
        )

    warmup_speaker = default_speaker
    if warmup_speaker is None and preload_speakers:
        warmup_speaker = preload_speakers[0]

    if warmup_speaker:
        logger.info("Running XTTS warmup for %d worker(s) with speaker '%s'...", workers_count, warmup_speaker)
        for worker in workers:
            try:
                _warmup_worker(worker, default_language, warmup_speaker)
            except Exception as exc:
                logger.warning("Warmup failed for worker %d: %s", worker.worker_id, exc)
    else:
        logger.warning("Skipping XTTS warmup: no default/preloaded speaker available.")

    _log_cuda_memory("startup/after_warmup", device, include_processes=True)

    @app.get("/health")
    def health() -> Any:
        return jsonify(
            {
                "status": "ok",
                "model": workers[0].tts.model_name,
                "device": device,
                "sample_rate": sample_rate,
                "default_language": default_language,
                "workers_total": workers_count,
                "workers_available": available_workers.qsize(),
            }
        )

    @app.get("/api/speakers")
    def speakers() -> Any:
        return jsonify({"speakers": workers[0].tts.speakers or []})

    @app.post("/api/tts/stream")
    def tts_stream() -> Any:
        req_id = next(request_counter)
        req_start = time.perf_counter()

        payload = request.get_json(silent=True)
        if not isinstance(payload, dict):
            payload = {}
        if not payload:
            payload = request.values.to_dict(flat=True)

        # remove leading and trailing whitespaces, and possibly traling dot(s) - TTS sometimes produces weird noise in place of dots.
        text = (payload.get("text") or "").strip().rstrip(".")
        if not text:
            msg = "'text' is required"
            logger.warning("Bad request: %s. payload_keys=%s", msg, sorted(payload.keys()))
            return jsonify({"error": msg}), 400

        language = (payload.get("language") or default_language).strip()

        if language == "cs":
            # Need to replace ordinals like 1., 2., 3. with their word forms; num2word used by XTTS throws "NotImplementedError" for Czech ordinals
            # Need to replace ° with stupeň/stupňů/stupně
            logger.info("[req:%s] Normalizing Czech text: %s", req_id, text)

            # Main normalization step
            text = _get_normalizer().normalize_text(text)

            # Replace sentence-final number-dot with number-comma so downstream num2words does not interpret it
            # as an ordinal (num2word used by XTTS tokenizer throws "NotImplementedError" for Czech ordinals,
            # so we need to prevent it from seeing them)
            text = re.sub(r'(\d+)\.', r'\1,', text)

            logger.info("[req:%s] Normalized text: %s", req_id, text)

        speaker = payload.get("speaker") or payload.get("speaker_id") or payload.get("speaker-id") or default_speaker
        speaker_wav = _ensure_list(payload.get("speaker_wav") or payload.get("speaker-wav"))

        stream_chunk_size = int(payload.get("stream_chunk_size", 20))
        overlap_wav_len = int(payload.get("overlap_wav_len", 1024))
        temperature = float(payload.get("temperature", 0.75))
        speed = float(payload.get("speed", 1.0))
        enable_text_splitting = _parse_bool(payload.get("enable_text_splitting"), True)

        text_preview = text if len(text) <= 140 else (text[:137] + "...")
        logger.info("[req:%s] Input: %s", req_id, [text_preview])
        logger.info(
            "[req:%s] Params: language=%s speaker=%s speaker_wav=%s stream_chunk_size=%s overlap=%s speed=%.3f temperature=%.3f split=%s",
            req_id,
            language,
            speaker,
            speaker_wav,
            stream_chunk_size,
            overlap_wav_len,
            speed,
            temperature,
            enable_text_splitting,
        )

        queue_wait_start = time.perf_counter()
        worker_idx = available_workers.get()
        queue_wait_time = time.perf_counter() - queue_wait_start
        worker = workers[worker_idx]

        latent_prepare_start = time.perf_counter()
        try:
            gpt_cond_latent, speaker_embedding, latent_source, latent_cache_hit = _resolve_latents(
                worker,
                speaker,
                speaker_wav,
            )
        except Exception as exc:
            available_workers.put(worker_idx)
            logger.warning("Bad request: %s. speaker=%s speaker_wav=%s", str(exc), speaker, speaker_wav)
            return jsonify({"error": str(exc)}), 400
        latent_prepare_time = time.perf_counter() - latent_prepare_start

        def generate() -> Iterator[bytes]:
            synth_start = time.perf_counter()
            first_chunk_latency = None
            first_chunk_wall = None
            chunks_count = 0
            audio_samples_sent = 0
            chunk_ready_times: list[float] = []
            chunk_audio_times: list[float] = []
            try:
                with torch.inference_mode():
                    chunks = worker.xtts.inference_stream(
                        text=text,
                        language=language,
                        gpt_cond_latent=gpt_cond_latent,
                        speaker_embedding=speaker_embedding,
                        stream_chunk_size=stream_chunk_size,
                        overlap_wav_len=overlap_wav_len,
                        temperature=temperature,
                        speed=speed,
                        enable_text_splitting=enable_text_splitting,
                    )

                    for chunk in chunks:
                        if first_chunk_latency is None:
                            first_chunk_abs = time.perf_counter()
                            first_chunk_latency = first_chunk_abs - synth_start
                            first_chunk_wall = first_chunk_abs - req_start
                        pcm_bytes = _pcm16_bytes(chunk)
                        now_rel = time.perf_counter() - synth_start
                        chunk_duration = (len(pcm_bytes) // 2) / sample_rate
                        chunk_ready_times.append(now_rel)
                        chunk_audio_times.append(chunk_duration)
                        chunks_count += 1
                        audio_samples_sent += len(pcm_bytes) // 2
                        yield pcm_bytes
            except Exception as synth_exc:
                logger.exception("[req:%s] Streaming synthesis failed on worker %d", req_id, worker.worker_id)
                # If no audio was sent yet, yield a JSON error so consumers can detect the failure.
                # Prefix with 4 null bytes as a magic marker that distinguishes this from valid PCM audio.
                if chunks_count == 0:
                    import json as _json
                    import traceback as _tb
                    error_payload = _json.dumps({
                        "tts_error": True,
                        "message": f"{type(synth_exc).__name__}: {synth_exc}",
                        "traceback": _tb.format_exc(),
                    }).encode("utf-8")
                    yield b"\x00\x00\x00\x00" + error_payload
            finally:
                audio_time = audio_samples_sent / sample_rate if audio_samples_sent > 0 else 0.0

                first_chunk_ready = chunk_ready_times[0] if chunk_ready_times else 0.0
                last_chunk_ready = chunk_ready_times[-1] if chunk_ready_times else 0.0
                last_chunk_audio = chunk_audio_times[-1] if chunk_audio_times else 0.0
                generation_total = last_chunk_ready
                generation_after_first = max(0.0, last_chunk_ready - first_chunk_ready)

                stream_end_plus_last_audio = generation_after_first + last_chunk_audio
                if audio_time > 0:
                    realtime_factor = stream_end_plus_last_audio / audio_time
                    realtime_margin = audio_time - stream_end_plus_last_audio
                else:
                    realtime_factor = float("inf")
                    realtime_margin = 0.0

                late_chunks = 0
                worst_late = 0.0
                if chunk_ready_times:
                    cursor = 0.0
                    for idx, ready in enumerate(chunk_ready_times):
                        playback_slot_start = first_chunk_ready + cursor
                        headroom = playback_slot_start - ready
                        if headroom < 0:
                            late_chunks += 1
                            worst_late = min(worst_late, headroom)
                        cursor += chunk_audio_times[idx]

                req_to_first = latent_prepare_time + queue_wait_time + first_chunk_ready
                req_to_first_wall = first_chunk_wall if first_chunk_wall is not None else -1.0

                logger.info(
                    "[req:%s] Perf: worker=%d, request_to_first_chunk=%.3fs (prep=%.3fs, queue=%.3fs, generation=%.3fs, wall=%.3fs), gen_total=%.3fs, gen_after_first=%.3fs, audio_total=%.3fs, realtime_factor=%.3f, margin=%.3fs, late_chunks=%d/%d, worst_late=%.3fs, cache_hit=%s, source=%s",
                    req_id,
                    worker.worker_id,
                    req_to_first,
                    latent_prepare_time,
                    queue_wait_time,
                    first_chunk_latency if first_chunk_latency is not None else -1.0,
                    req_to_first_wall,
                    generation_total,
                    generation_after_first,
                    audio_time,
                    realtime_factor,
                    realtime_margin,
                    late_chunks,
                    chunks_count,
                    worst_late,
                    latent_cache_hit,
                    latent_source,
                )

                available_workers.put(worker_idx)

        headers = {
            "Cache-Control": "no-cache",
            "X-Accel-Buffering": "no",  # Disable proxy buffering when behind nginx.
        }
        mimetype = f"audio/L16; rate={sample_rate}; channels=1"
        return Response(stream_with_context(generate()), mimetype=mimetype, headers=headers)

    return app


def main() -> None:
    parser = argparse.ArgumentParser(description="XTTS streaming server")
    parser.add_argument("--host", default="0.0.0.0")
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--model", default="tts_models/multilingual/multi-dataset/xtts_v2")
    parser.add_argument("--language", default="cs")
    parser.add_argument("--default-speaker", default=None, help="Fallback speaker name if request omits speaker.")
    parser.add_argument(
        "--preload-speakers",
        action="append",
        default=[],
        help="Speakers to warm into cache at startup. Use multiple flags or comma-separated values.",
    )
    parser.add_argument("--workers", type=int, default=1, help="Number of internal XTTS workers (model replicas).")
    parser.add_argument("--device", default=("cuda" if torch.cuda.is_available() else "cpu"))
    parser.add_argument(
        "--czech-normalizer",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Download and initialise the Czech text normalizer at startup (default: true). "
             "Use --no-czech-normalizer to skip. The normalizer will still be lazily loaded "
             "if a Czech ('cs') request arrives.",
    )
    parser.add_argument("--debug", action="store_true")
    args = parser.parse_args()

    preload_speakers = _flatten_csv_args(args.preload_speakers)
    if args.default_speaker and args.default_speaker not in preload_speakers:
        preload_speakers.append(args.default_speaker)

    app = create_app(
        model_name=args.model,
        device=args.device,
        default_language=args.language,
        default_speaker=args.default_speaker,
        preload_speakers=preload_speakers,
        workers_count=args.workers,
        czech_normalizer=args.czech_normalizer,
    )
    app.run(host=args.host, port=args.port, debug=args.debug, use_reloader=False, threaded=True)


if __name__ == "__main__":
    main()
