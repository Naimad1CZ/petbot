# TTS Streaming Server

A standalone XTTS v2 streaming server that generates speech from text and streams PCM audio chunks back in real time.
This server runs **separately** from the main Petbot backend — typically on a GPU node — and Petbot's `/api/speak` endpoint proxies requests to it.

## Requirements

- Python >= 3.10, < 3.15 (tested on 3.10)
- PyTorch 2.2+
- A CUDA-capable GPU (runs on CPU too, but much slower)
- Tested on Ubuntu 24.04 WSL

## Installation

Create a **separate** virtual environment from the main Petbot one (this server has heavy GPU dependencies that the Petbot backend doesn't need):

```bash
python3 -m venv venv-tts
source venv-tts/bin/activate
uv pip install torch torchaudio torchcodec --torch-backend=auto
pip install -r requirements.txt
```

> **Note:** The first run will download the XTTS v2 model (~1.8 GB) automatically.

## Usage

```bash
python xtts_stream_server.py [OPTIONS]
```

### Options

| Flag | Default | Description |
|------|---------|-------------|
| `--host` | `0.0.0.0` | Bind address |
| `--port` | `8000` | Listen port |
| `--model` | `tts_models/multilingual/multi-dataset/xtts_v2` | Coqui TTS model name |
| `--language` | `en` | Default language (used when request omits `language`) |
| `--default-speaker` | *(none)* | Fallback speaker name if request omits `speaker` |
| `--preload-speakers` | *(none)* | Speaker(s) to warm into latent cache at startup (comma-separated or repeated) |
| `--workers` | `1` | Number of XTTS model replicas (for concurrent requests) |
| `--device` | `cuda` if available, else `cpu` | PyTorch device |
| `--czech-normalizer` / `--no-czech-normalizer` | `true` | Eagerly download and initialise the Czech text normalizer at startup. Use `--no-czech-normalizer` to skip; the normalizer will still be lazily loaded if a Czech (`cs`) request arrives. |
| `--debug` | `false` | Enable Flask debug mode |

### Example

```bash
python xtts_stream_server.py \
    --port 8000 \
    --language cs \
    --default-speaker "Damjan Chapman" \
    --preload-speakers "Aaron Dreschner,Damjan Chapman,Ilkin Urbano"
```

## API Endpoints

### `GET /health`

Returns server status, model info, and worker availability.

### `GET /api/speakers`

Returns the list of available built-in XTTS speaker names.

<details>
<summary>Available XTTS v2 speakers (59)</summary>

**Female voices:**
Claribel Dervla, Daisy Studious, Gracie Wise, Tammie Ema, Alison Dietlinde,
Ana Florence, Annmarie Nele, Asya Anara, Brenda Stern, Gitta Nikolina,
Henriette Usha, Sofia Hellen, Tammy Grit, Tanja Adelina, Vjollca Johnnie,
Nova Hogarth, Maja Ruoho, Uta Obando, Lidiya Szekeres, Chandra MacFarland,
Szofi Granger, Camilla Holmström, Lilya Stainthorpe, Zofija Kendrick,
Narelle Moon, Barbora MacLean, Alexandra Hisakawa, Alma María,
Rosemary Okafor, Ige Behringer

**Male voices:**
Andrew Chipper, Badr Odhiambo, Dionisio Schuyler, Royston Min, Viktor Eka,
Abrahan Mack, Adde Michal, Baldur Sanjin, Craig Gutsy, Damien Black,
Gilberto Mathias, Ilkin Urbano, Kazuhiko Atallah, Ludvig Milivoj,
Suad Qasim, Torcull Diarmuid, Viktor Menelaos, Zacharie Aimilios,
Filip Traverse, Damjan Chapman, Wulf Carlevaro, Aaron Dreschner,
Kumar Dahl, Eugenio Mataracı, Ferran Simen, Xavier Hayasaka,
Luis Moray, Marcos Rudaski

</details>

### `POST /api/tts/stream`

Streams synthesized audio as raw PCM16LE data.

The endpoint accepts either:

\- a JSON body, or  
\- form/query parameters if JSON is not provided.

**Request fields**

| Field | Required | Description |
|-------|----------|-------------|
| `text` | yes | Text to synthesize |
| `language` | no | Language code \(default: server's `--language`\) |
| `speaker` | no | Built\-in XTTS speaker name |
| `speaker_id` | no | Alias for `speaker` |
| `speaker-id` | no | Alias for `speaker` |
| `speaker_wav` | no | Path or list of paths to reference WAV file\(s\) for voice cloning |
| `speaker-wav` | no | Alias for `speaker_wav` |
| `stream_chunk_size` | no | XTTS stream chunk size \(default: `20`\) |
| `overlap_wav_len` | no | Overlap size between streamed chunks \(default: `1024`\) |
| `temperature` | no | Sampling temperature \(default: `0.75`\) |
| `speed` | no | Playback speed multiplier \(default: `1.0`\) |
| `enable_text_splitting` | no | Enable XTTS text splitting \(default: `true`\). Accepts booleans and boolean\-like strings such as `1`, `true`, `yes`, `on`. |

Either `speaker` \(or one of its aliases\) or `speaker_wav` \(or its alias\) must be provided, unless `--default-speaker` is set on the server.

**Response**

Raw PCM16LE audio stream with content type:

`audio/L16; rate=24000; channels=1`

If streaming synthesis fails before any audio chunk is sent, the server returns a UTF\-8 JSON error payload prefixed by4 null bytes \(`0x000x000x000x00`\) instead of PCM audio.

## Czech Text Normalization

When the server language is set to Czech (`cs`), input text is pre-processed by `CzechTextNormalizer` before it is passed to XTTS.
This is necessary because XTTS internally uses the **num2words** library to expand numbers into words, and num2words raises `NotImplementedError` for Czech ordinal numbers (e.g. `1.`, `2.`, `23.`).
The degree symbol (`°`, `°C`, `°F`) is similarly unsupported and must be expanded into the correct Czech word form (*stupeň / stupně / stupňů*).

The normalizer handles:

| Pattern | Example input | Example output |
|---------|--------------|----------------|
| Ordinal numbers (`\d+.`) | `Dnes je 8. března.` | `Dnes je osmého března.` |
| Degree symbols | `Venku je 23 °C.` | `Venku je 23 stupňů Celsia.` |

To produce grammatically correct Czech forms (proper case, gender, number), the normalizer needs **morphological analysis**.
It uses [MorphoDiTa](https://ufal.mff.cuni.cz/morphodita) — a fast morphological tagger from Charles University — to determine the surrounding grammatical context and inflect ordinals accordingly.
The required MorphoDiTa model ([czech-morfflex2.1-pdtc2.0](http://hdl.handle.net/11234/1-5985), ~18 MB, CC BY-NC-SA 4.0) is downloaded automatically on first startup into the `models/` directory.

Note: The normalization is only "good enough" for general TTS purposes.  
Known limitation: it doesn't process numbers >1000. In the end, they won't be treated as ordinals, which is acceptable. 

## Integration with Petbot

The Petbot backend proxies TTS requests through its own `/api/speak` endpoint.
Configure the TTS server URL in `petbot/config.yml`, e. g. from config template or example:

```yaml
tts:
  stream_url: "http://<tts-server-host>:8000/api/tts/stream"
  default_language: "cs"
  speakers:
    - id: "aaron"
      name: "Aaron Dreschner"
    - id: "damjan"
      name: "Damjan Chapman"
      default: true
    - id: "ilkin"
      name: "Ilkin Urbano"
```
