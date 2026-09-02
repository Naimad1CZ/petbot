import json
import socket
import traceback
import hashlib
import re
from pathlib import Path
from uuid import uuid4
import requests
from flask import Flask, Response, jsonify, render_template, request, stream_with_context
import logging
from datetime import datetime
from geventwebsocket.websocket import WebSocketError
from petbot.llm_agent import OllamaAgent
from petbot.data import ConversationLogger, now_iso8601_ms
from petbot import CONFIG, GIT_ROOT_DIR
# from simple_websocket import Server  # use this for local development

app = Flask(__name__)

WS_ROUTE_SERVER = CONFIG["ws_route_server"]
WS_ROUTE_CLIENT = CONFIG["ws_route_client"]
HOST_PREFIX = CONFIG["host_prefix"]
WS_PROTOCOL = "wss" if CONFIG["ssl_websocket"] else "ws"
TTS_STREAM_URL = CONFIG.get("tts", {}).get("stream_url", "http://127.0.0.1:8000/api/tts/stream")
TTS_DEFAULT_LANG = CONFIG.get("tts", {}).get("default_language", "cs")
TTS_SPEAKERS = CONFIG.get("tts", {}).get("speakers", [])
ASR_AUDIO_CFG = CONFIG.get("asr_audio", {})
ASR_AUDIO_ENABLED = bool(ASR_AUDIO_CFG.get("enabled", True))
ASR_AUDIO_DIR = Path(ASR_AUDIO_CFG.get("dir", "log/audio"))
ASR_AUDIO_UPLOAD_MAX_MB = int(ASR_AUDIO_CFG.get("upload_max_mb", 12))

logging.warning(f"The websocket client will connect to {WS_PROTOCOL}://SOMEURL.info{WS_ROUTE_CLIENT}")
logging.warning(f"The websocket server is running on '{socket.gethostname()}' machine and routes webscocket at {WS_ROUTE_SERVER}")


def get_client_ip():
    """Get client IP address from request headers or remote address. Used for weather API."""
    if request.headers.get("X-Forwarded-For"):
        # If behind a proxy, get real IP
        return request.headers.get("X-Forwarded-For").split(",")[0]
    return request.remote_addr


def get_client_location(location_api_key, client_ip):
    location_api_url = f"https://api.ipgeolocation.io/ipgeo?apiKey={location_api_key}&ip={client_ip}"
    response = requests.get(location_api_url)
    if response.status_code == 200:
        location_data = response.json()
        return (location_data["latitude"], location_data["longitude"]), location_data["city"]
    return None


def _safe_id(raw_value):
    value = str(raw_value or "").strip()
    if not value:
        return "unknown"
    return re.sub(r"[^A-Za-z0-9_.-]", "_", value)


def _ext_from_mime(mime_type):
    mime = (mime_type or "").lower()
    if "webm" in mime:
        return "webm"
    if "ogg" in mime:
        return "ogg"
    if "wav" in mime:
        return "wav"
    if "mp4" in mime or "m4a" in mime:
        return "m4a"
    return "bin"


def _duration_seconds(start_iso, end_iso):
    if not start_iso or not end_iso:
        return None
    try:
        start_dt = datetime.fromisoformat(str(start_iso))
        end_dt = datetime.fromisoformat(str(end_iso))
    except ValueError:
        return None
    return max(0.0, (end_dt - start_dt).total_seconds())


@app.route(WS_ROUTE_SERVER, websocket=True)
def ollama():
    app.logger.warning("Connection established")
    ws = request.environ.get("wsgi.websocket")
    # ws = Server.accept(request.environ) # use this for local development instead
    if ws is None:
        app.logger.error("WebSocket upgrade failed (no wsgi.websocket).")
        return ""
    default_agent_id = CONFIG["default_agent"]
    oa, cl = None, None
    try:
        # Get client IP at connection time, used for weather API
        client_ip = get_client_ip()
        logging.info(f"Client connected from IP: {client_ip}")
        client_lat_long, client_city = get_client_location(CONFIG["ipgeolocation_io_api_key"], client_ip)

        passwd_message = json.loads(ws.receive())
        logging.info(f"{passwd_message=}")
        if passwd_message["token"] != CONFIG["access_token"]:
            logging.warning(f"Invalid token: {passwd_message['token']}")
            # left first 2 bytes as blank/space - they will get converted as code (weird library behavior)
            ws.close(message="  Nesprávné heslo!")
            return ""
        agent_id = passwd_message.get("agent", default_agent_id)
        agent_id = agent_id if agent_id in CONFIG["agents"] else default_agent_id
        client_id = passwd_message["clientid"]

        client_tts_mode = passwd_message.get("tts_mode", "off")

        oa = OllamaAgent(
            agent_id,
            client_id,
            client_lat_long=client_lat_long,
            client_city=client_city,
            websocket=ws,
            client_tts_mode=client_tts_mode,
        )

        cl = ConversationLogger(oa, client_id)
        # Send the agent info to the client. Should be hidden for the user - intended for debugging
        ws.send(json.dumps(cl.agent_info))
        prompt_time = now_iso8601_ms()
        # Send the llm first exchange. Again should be hidden for the user - intended for debugging
        first_oa_reply, non_corrected_sys_txt, intent_info, _ = oa.react_user(oa.first_message_to_llm_to_test_connection, direct=True)
        first_message_and_reply = cl.first_lllm_testing_message(oa.first_message_to_llm_to_test_connection, first_oa_reply, prompt_time)
        app.logger.debug(f"{first_message_and_reply=}")
        for m in first_message_and_reply:
            ws.send(json.dumps(m))
        # Now the user can interact with the LLM using the agent object
        while True:
            try:
                usr_msg = ws.receive()
                if usr_msg is None:
                    logging.warning("Client disconnected via Disconnect button, stopping message processing.")
                    break  # Stop processing immediately
            except WebSocketError:
                logging.warning("Client disconnected, stopping message processing.")
                break  # Stop processing immediately
            app.logger.debug(f"{usr_msg=}")

            try:
                usr_msg_json = json.loads(usr_msg)
                msg_type = usr_msg_json.get('type')
                if msg_type == 'ping':
                    app.logger.info("Received heartbeat ping")
                    continue  # Skip processing for heartbeat messages

                if msg_type == 'set_tts_settings':
                    oa.update_client_tts_settings(
                        tts_mode=usr_msg_json.get("tts_mode"),
                    )
                    continue

                # handle seeting knowledge base
                if msg_type == 'set_knowledge_base':
                    content = usr_msg_json.get('content', '')
                    source = usr_msg_json.get('source_name', 'custom')
                    oa.set_custom_knowledge_base(content, source)
                    ws.send(json.dumps({
                        "type": "knowledge_base_updated",
                        "info": oa.get_knowledge_base_info()
                    }))
                    continue

                if msg_type == 'reset_knowledge_base':
                    oa.reset_knowledge_base()
                    ws.send(json.dumps({
                        "type": "knowledge_base_updated",
                        "info": oa.get_knowledge_base_info()
                    }))
                    continue

                if msg_type == 'get_knowledge_base_info':
                    ws.send(json.dumps({
                        "type": "knowledge_base_info",
                        "info": oa.get_knowledge_base_info()
                    }))
                    continue
            except json.JSONDecodeError:
                app.logger.error(f"Invalid message format: {usr_msg}")
                continue

            usr_txt = cl.parse_user(usr_msg)
            app.logger.info(f"{usr_txt=}")
            prompt_time = now_iso8601_ms()
            sys_txt, non_corrected_sys_txt, intent_info, timing_info = oa.react_user(usr_txt)
            sent_time_iso = now_iso8601_ms()
            duration_s = _duration_seconds(prompt_time, sent_time_iso)
            time_to_answer_stream_s = _duration_seconds(prompt_time, (timing_info or {}).get("stream_first_token_time"))
            app.logger.info(f"{intent_info=}")
            app.logger.info(f"{non_corrected_sys_txt=}")
            app.logger.info(f"{sys_txt=}")
            sys_msg = cl.sys_message(
                sys_txt,
                non_corrected_sys_txt,
                prompt_time,
                intent_info,
                (timing_info or {}).get("original_answer_ready"),
                duration_s=duration_s,
                time_to_answer_stream_s=time_to_answer_stream_s,
                sent_time_iso=sent_time_iso,
            )
            app.logger.debug(f"{sys_msg=}")
            try:
                ws.send(json.dumps(sys_msg))
            except WebSocketError:
                logging.warning("Skipping message send due to closed WebSocket.")
                break
    except (KeyboardInterrupt, EOFError, WebSocketError):
        if not ws.closed:
            ws.close()
        logging.warning(f"connection closed for {cl.client_id if cl is not None else 'unknown'} {oa.id if oa is not None else 'unknown'}")
    except Exception as e:
        logging.error(f"Error for for {cl.client_id if cl is not None else 'unknown'} {oa.id if oa is not None else 'unknown'}: {e}")
        traceback.print_exc()

    if not ws.closed:
        ws.close()
    logging.warning("Ended connection.")
    return ""


@app.route("/api/speak", methods=["POST"])
def speak():
    """Proxy text to the external TTS streaming server and forward audio chunks."""
    payload = request.get_json(silent=True) or {}

    text = str(payload.get("text", "")).strip()
    if not text:
        return jsonify({"error": "'text' is required"}), 400

    tts_payload = {
        "text": text,
        "language": payload.get("language") or TTS_DEFAULT_LANG,
    }

    speed = payload.get("speed", 1.0)
    tts_payload["speed"] = speed

    speaker = payload.get("speaker")
    if speaker:
        tts_payload["speaker"] = speaker

    try:
        upstream = requests.post(TTS_STREAM_URL, json=tts_payload, stream=True, timeout=(10, None))
    except requests.RequestException as exc:
        logging.error("TTS connection failed: %s (text=%r speaker=%s speed=%s)", exc, text, speaker, speed)
        return jsonify({"error": f"Failed to connect to TTS server: {exc}"}), 502

    if upstream.status_code != 200:
        body = upstream.text
        upstream.close()
        logging.error(
            "TTS upstream error: status=%d body=%s (text=%r speaker=%s speed=%s)",
            upstream.status_code, body, text, speaker, speed,
        )
        return (
            jsonify({
                "error": "TTS server returned an error",
                "upstream_status": upstream.status_code,
                "upstream_body": body,
            }),
            502,
        )

    content_type = upstream.headers.get("content-type", "application/octet-stream")

    # 4 null bytes prefix used by the TTS server to signal an in-stream error
    TTS_ERROR_MAGIC = b"\x00\x00\x00\x00"

    def generate():
        first_chunk = True
        try:
            for chunk in upstream.iter_content(chunk_size=4096):
                if chunk:
                    # Check the very first chunk for the error sentinel
                    if first_chunk and chunk[:4] == TTS_ERROR_MAGIC:
                        # The rest is a UTF-8 JSON error payload — yield it so the
                        # frontend can detect and display the error.
                        error_detail = chunk[4:].decode("utf-8", errors="replace")
                        try:
                            err_obj = json.loads(error_detail)
                            tb = err_obj.get("traceback", "")
                            msg = err_obj.get("message", error_detail)
                        except (json.JSONDecodeError, AttributeError):
                            tb = ""
                            msg = error_detail
                        log_msg = f"TTS synthesis error for text={text!r} speaker={speaker}: {msg}"
                        if tb:
                            log_msg += "\n" + tb
                        logging.error(log_msg)
                        yield chunk
                        return
                    first_chunk = False
                    yield chunk
        finally:
            upstream.close()

    headers = {
        "Cache-Control": "no-cache",
        "X-Accel-Buffering": "no",
    }
    return Response(stream_with_context(generate()), mimetype=content_type, headers=headers)


@app.route("/api/asr_audio", methods=["POST"])
def upload_asr_audio():
    """Store ASR audio fragments and return metadata reference for conversation logs."""
    if not ASR_AUDIO_ENABLED:
        return jsonify({"error": "ASR audio upload is disabled"}), 404

    token = (request.form.get("token") or "").strip()
    if token != CONFIG["access_token"]:
        return jsonify({"error": "Unauthorized"}), 401

    client_id = request.form.get("clientid")
    session_id = request.form.get("session_id")
    utterance_id = request.form.get("utterance_id")
    segment_id = request.form.get("segment_id")
    audio_file = request.files.get("audio")

    if not all([client_id, session_id, utterance_id, segment_id, audio_file]):
        return jsonify({"error": "Missing required fields: clientid, session_id, utterance_id, segment_id, audio"}), 400

    max_bytes = ASR_AUDIO_UPLOAD_MAX_MB * 1024 * 1024
    if request.content_length and request.content_length > max_bytes:
        return jsonify({"error": f"Upload too large (>{ASR_AUDIO_UPLOAD_MAX_MB} MB)"}), 413

    base_dir = ASR_AUDIO_DIR if ASR_AUDIO_DIR.is_absolute() else (GIT_ROOT_DIR / ASR_AUDIO_DIR)
    base_dir.mkdir(parents=True, exist_ok=True)

    safe_client = _safe_id(client_id)
    safe_session = _safe_id(session_id)
    safe_utt = _safe_id(utterance_id)
    safe_segment = _safe_id(segment_id)
    ext = _ext_from_mime(audio_file.mimetype)

    target_dir = base_dir / safe_client / safe_session / safe_utt
    target_dir.mkdir(parents=True, exist_ok=True)

    filename = f"{safe_segment}.{ext}"
    target_path = target_dir / filename
    if target_path.exists():
        filename = f"{safe_segment}_{uuid4().hex[:8]}.{ext}"
        target_path = target_dir / filename

    h = hashlib.sha256()
    total_bytes = 0
    with open(target_path, "wb") as out_f:
        while True:
            chunk = audio_file.stream.read(8192)
            if not chunk:
                break
            total_bytes += len(chunk)
            if total_bytes > max_bytes:
                out_f.close()
                target_path.unlink(missing_ok=True)
                return jsonify({"error": f"Upload too large (>{ASR_AUDIO_UPLOAD_MAX_MB} MB)"}), 413
            h.update(chunk)
            out_f.write(chunk)

    if total_bytes == 0:
        target_path.unlink(missing_ok=True)
        return jsonify({"error": "Empty audio payload"}), 400

    try:
        rel_path = str(target_path.relative_to(GIT_ROOT_DIR)).replace("\\", "/")
    except ValueError:
        rel_path = str(target_path).replace("\\", "/")

    return jsonify(
        {
            "ok": True,
            "audio_ref": rel_path,
            "mime": audio_file.mimetype or "application/octet-stream",
            "bytes": total_bytes,
            "sha256": h.hexdigest(),
            "segment_id": segment_id,
            "utterance_id": utterance_id,
            "session_id": session_id,
        }
    )


@app.route("/", methods=["GET"])
def main():
    # Put configured default model first in the dropdown.
    agent_names = list(CONFIG["agents"].keys())
    configured_default_agent = CONFIG["default_agent"]
    default_agent = configured_default_agent if configured_default_agent in CONFIG["agents"] else (
        agent_names[0] if agent_names else ""
    )
    if default_agent:
        agent_names = [default_agent] + [agent for agent in agent_names if agent != default_agent]
    return render_template(
        "index.html",
        agent_names=agent_names,
        default_agent=default_agent,
        ws_route=WS_ROUTE_CLIENT,
        host_prefix=HOST_PREFIX,
        ws_protocol=WS_PROTOCOL,
        tts_speakers=TTS_SPEAKERS,
        asr_audio_enabled=ASR_AUDIO_ENABLED,
    )
