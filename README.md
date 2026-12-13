# Arabic Subtitle Pipeline

> Work in progress: phase 1 (MVP). The full README, with evaluation results, comes in phase 4.

Turns a video with English speech into a timed Arabic subtitle file (`.srt`) as **a first
draft that saves a professional translator time**, not a replacement for the translator.

```
video → FFmpeg (mono 16 kHz) → faster-whisper (VAD, timestamps, confidence)
      → context-aware LLM translation (strict 1:1, JSON schema, retries, cache) → output.ar.srt
```

## Quick start (local)

Requirements: Python 3.11+, FFmpeg on PATH.

```bash
uv venv && uv pip install -e ".[all,dev]"
cp .env.example .env        # add the API key for the provider you use
subpipe transcribe clip.mp4 -o out/                    # speech-to-text only, no API calls
subpipe run clip.mp4 -o out/ --provider anthropic      # full pipeline
subpipe run clip.mp4 -o out/ --source-srt out/source.en.srt   # reuse a transcript
```

Outputs in `out/`: `output.ar.srt`, `source.en.srt`, and `run_log.json` (timings,
real-time factor, tokens, estimated cost).

## Translation providers

| Provider | Flag | Notes |
|---|---|---|
| Anthropic Claude | `--provider anthropic` | Structured output parsed into a Pydantic schema |
| OpenAI | `--provider openai --model <name>` | Structured output parsed into the same schema |
| Ollama (local) | `--provider ollama` | JSON-schema constrained output; no cloud calls |

Every batch is sent with surrounding segments as read-only context. The response must
return exactly the requested ids in order; otherwise the batch is retried.

## Tests

```bash
pytest -q && ruff check src tests
```

## License

MIT
