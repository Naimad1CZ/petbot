# Petbot

Is a LLM-based Czech conversational assistant for older adults, focused on people with Alzheimer's disease/dementia, 
which communicates over websockets with its clients.


It uses [Ollama](https://github.com/ollama/ollama?tab=readme-ov-file#ollama) for running the LLMs and 
[XTTS v2](https://github.com/idiap/coqui-ai-TTS) model for TTS generation.

## Main functionality
### `petbot` package
- `petbot/config.yml` contains general config, config for LLM used for _Ollama_ chat API and its parameters, and config 
for TTS server. It needs to be created by modifying content of `petbot/config_LOCAL_TEMPLATE.yml` for local development 
deploy, or `petbot/config_TEMPLATE.yml` for server deploy.
- `setup.py` defines entry point `petbot=petbot.bin.serve:run`.
- `petbot/server.py` handles routing of websocket connection, HTML page with a simple websocket client (found in
`petbot/templates/index.html`, processing and streaming TTS audio requests, and uploading ASR audio.
- `petbot/data.py` contains class `ConversationLogger` which handles logging and parsing messages.
- `petbot/llm_agent.py` interfaces _Ollama_ LLMs with complex answer generation flow.
- `petbot/api_calls.py` contains functions for fetching external data utilized during answer generation.
- `petbot/pacient.txt` contains default knowledge base that system can utilize during answer generation.
User can upload its own via frontend, handled by websocket connection in `petbot/server.py`.

### `tts_server` package
- `tts_server/xtts_stream_server.py` is a script for running TTS server. It can be run with options specified
in `main()` function, described in `tts_server/README.md`
- `tts_server/czech_text_normalizer.py` handles normalization of Czech text before feeding it to TTS generation itself
- `tts_server/morphodita_downloader.py` downloads and validates the MorphoDiTa tagger used by the Czech text normalizer. 
The XTTS server initializes this normalizer by default; start it with `--no-czech-normalizer` to skip eager startup 
initialization. Czech (`cs`) requests will still load the normalizer lazily when needed.

## Requirements

Main Petbot backend:
- Python 3.8+
- Ollama, or another server implementing Ollama's `/api/chat` API
- A model configured in `petbot/config.yml`
- A valid `ipgeolocation.io` API key; the current WebSocket connection path looks up client location when a client connects

Optional browser features:
- Chrome or another browser with Web Speech API support for ASR

Optional server-side TTS:
- Separate Python 3.10+ environment with PyTorch and dependencies from `tts_server/requirements.txt`
- CUDA-capable GPU recommended


## Deployment
## Install Petbot

Run the commands from the repository root:
```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -e ".[dev,deploy]"
```

On Windows PowerShell, activate the environment with:
```powershell
.\.venv\Scripts\Activate.ps1
```

### Configure Petbot

Create the active config file `petbot/config.yml`.

For a server or reverse-proxy deployment, use `petbot/config_TEMPLATE.yml` instead and adapt the WebSocket settings.

Edit at least:
- `access_token` - shared password entered in the browser.
- `ipgeolocation_io_api_key` - required by the current WebSocket connection flow.
- `default_agent`, `agents.<agent>.model` and `agents.<agent>.api_url` - must match the Ollama model and endpoint.
- `ws_route_client`, `ws_route_server`, `host_prefix` and `ssl_websocket` - keep these consistent with the public URL and reverse proxy.
- `log_dir` - must point to an existing writable directory, usually `log/`.

Before the first run:
```bash
mkdir -p log
```
The current conversation logger records Git metadata, so run Petbot from a valid Git checkout. If using an exported source archive without `.git`, adjust `petbot/data.py` or logging will fail when a WebSocket session starts.

### Set Up Ollama

Install [Ollama](https://github.com/ollama/ollama), pull a model and start the server:

```bash
ollama pull qwen2:0.5b
ollama serve
```

Then make sure the selected agent in `petbot/config.yml` uses the same model name and points to the running API, for example:
```yaml
default_agent: "qwen2_05b_simple"
agents:
  qwen2_05b_simple:
    model: "qwen2:0.5b"
    api_url: "http://127.0.0.1:11434/api/chat"
```
Note: the following uses `qwen2:0.5b` only as a lightweight local smoke-test model. For realistic conversation quality,
configure one of the larger models from `petbot/config_TEMPLATE.yml` or your deployment-specific `petbot/config.yml`.

### Run Locally

Start Petbot:

```bash
petbot run --port 8080 --reload
```

Open:

```text
http://127.0.0.1:8080/
```

In the browser, enter a client name, the configured `access_token`, choose a model/voice if needed, and click `Připojit`.

#### Local IDE WebSocket Workaround

The normal local command above uses the existing `gevent-websocket` path. If you run the Flask app directly from an IDE or another local development server and the WebSocket connection fails because `request.environ` does not contain `wsgi.websocket`, use `simple-websocket` locally instead.

In `petbot/server.py`, add:
```python
from simple_websocket import Server
```

and replace:
```python
ws = request.environ.get("wsgi.websocket")
```

with:
```python
ws = Server.accept(request.environ)
```
Then start `petbot.bin.serve:create_app()` from the IDE with a host address of your IPv4 address and a port such as `8080`. Use the original `wsgi.websocket` line for the Gunicorn/gevent deployment.


### Optional TTS Server

Server voices require the separate XTTS server. Use a separate Python environment because its dependencies are heavier than the main backend:

```bash
cd tts_server
python -m venv venv-tts
source venv-tts/bin/activate
python -m pip install --upgrade pip
python -m pip install torch torchaudio torchcodec
python -m pip install -r requirements.txt
python xtts_stream_server.py --port 8000 --language cs --default-speaker "Damjan Chapman"
```

Petbot talks to this server through `tts.stream_url` in `petbot/config.yml`, usually:
```yaml
tts:
  stream_url: "http://127.0.0.1:8000/api/tts/stream"
```
If the TTS server is not running, keep TTS disabled in the browser or use browser TTS.

### Production Notes
For a production-like deployment, use a WebSocket-capable worker:
```bash
gunicorn -w 1 \
  -k geventwebsocket.gunicorn.workers.GeventWebSocketWorker \
  --bind 0.0.0.0:8080 \
  "petbot.bin.serve:create_app()"
```

Behind a reverse proxy:

- forward WebSocket upgrade headers;
- set `ssl_websocket: true` when serving the page over HTTPS;
- set `host_prefix` if Petbot is hosted under a URL prefix;
- set `ws_route_client` to the public WebSocket route used by the browser;
- keep `ws_route_server` as the local Flask route;
- make sure Petbot can reach Ollama and the optional TTS server.

### Quick Troubleshooting
- `Missing config file`: copy one of the config templates to `petbot/config.yml`.
- Browser cannot connect: check `ws_route_client`, `ws_route_server`, port, protocol and reverse-proxy WebSocket forwarding.
- Connection closes after login: check the access token, Ollama URL/model, `ipgeolocation_io_api_key`, writable `log/`, and Git checkout metadata.
- No server voice: check that the XTTS server is running and `tts.stream_url` points to `/api/tts/stream`.

## Licensing
The code is licensed under [Apache 2.0](LICENSE).

Models downloaded at runtime are not part of this repository and have their own licenses:
- the XTTS v2 weights ([CPML](https://huggingface.co/coqui/XTTS-v2))
- the MorphoDiTa Czech model ([CC BY-NC-SA 4.0](http://hdl.handle.net/11234/1-5985))
- LLMs pulled via Ollama are subject to their own model terms.
