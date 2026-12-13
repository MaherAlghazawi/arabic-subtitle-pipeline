# Arabic Subtitle Pipeline

> Work in progress: phases 1-2 done. The full README, with evaluation results, comes in phase 4.

Turns a video with English speech into a timed Arabic subtitle file (`.srt`) as **a first
draft that saves a professional translator time**, not a replacement for the translator.

```
video → FFmpeg (mono 16 kHz) → faster-whisper (VAD, word timestamps, confidence)
      → WhisperX word alignment (optional; per-segment fallback)
      → re-segmentation into sentence/clause units
      → context-aware LLM translation (strict 1:1, JSON schema, glossary, retries, cache)
      → subtitle rules (2 lines, 42 chars, 17 cps, 1-7 s, gap, natural line breaks, RTL)
      → output.ar.srt + review_report.md / .csv (riskiest lines first)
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

Outputs in `out/`:

| File | Content |
|---|---|
| `output.ar.srt` | Arabic subtitles |
| `source.en.srt` | Source transcript |
| `review_report.md` / `.csv` | Every subtitle with flags, riskiest first |
| `run_log.json` | Settings, timings, real-time factor, tokens, cost, flag counts |

Options: `--glossary glossary.csv`, `--no-align`, `--no-rlm`, `--local`.
Word-level alignment needs `pip install -e ".[align]"` (pulls PyTorch); without it the
pipeline uses faster-whisper word timestamps.

## Review flags

| Flag | Meaning |
|---|---|
| `low_asr_confidence` | Low `avg_logprob`, high `no_speech_prob`, or low-probability words |
| `llm_uncertain` | The model marked an idiom, wordplay, slang or ambiguous reference |
| `glossary_miss` | A glossary term appears in the source but its target is missing |
| `alignment_fallback` | WhisperX could not align the segment; ASR timings used |
| `timing_estimated` | A long translation was split; times shared by character count |
| `line_too_long`, `too_many_lines`, `reading_speed`, `too_short`, `too_long`, `gap_too_small` | Rule violations |

## Privacy mode

`--local` runs with no network access: Whisper and alignment models load from the
local cache only, translation goes to an Ollama server on this machine, and a socket
guard blocks every connection that is not to localhost. `tests/test_privacy.py` runs
the pipeline under that guard and checks that an internet request fails. Run once
without `--local` (or download the models) so they are cached first.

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
