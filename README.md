# Arabic Subtitle Pipeline

[![CI](https://github.com/MaherAlghazawi/arabic-subtitle-pipeline/actions/workflows/ci.yml/badge.svg)](https://github.com/MaherAlghazawi/arabic-subtitle-pipeline/actions/workflows/ci.yml)
![Python 3.11+](https://img.shields.io/badge/python-3.11%2B-blue)
[![License: MIT](https://img.shields.io/badge/license-MIT-green)](LICENSE)

Turns a video with English speech into a timed Arabic subtitle file (`.srt`) as **a first
draft that saves a professional translator time**, not a replacement for the translator.

Machine subtitles fail in two quiet ways: lines that are too long to read in the time
they are on screen, and lines where the speech recognition or the translation guessed.
This pipeline checks every line against professional subtitle rules and puts the lines it
is least sure of at the top of a review list, so the translator spends their time where it
matters.

![Upload a video, translate, then review and edit the flagged lines](docs/demo.gif)

**At a glance** (one 3-minute clip, one run each; details and caveats under
[Results](#results)):

- With Claude Opus 5.5, 78.3% of subtitles break no rule; most of the rest are dense
  narration flagged as too fast to read.
- About 3 US cents per minute of video with Opus, under 0.1 cent with Haiku.
- Runs on a CPU with no GPU; a fully local mode translates with Ollama and makes no
  network calls.

<div dir="rtl">

**بالعربية:** أداة تحوّل فيديو بكلام إنجليزي إلى ملف ترجمة عربية مضبوط التوقيت، كمسودة أولى
توفّر وقت المترجم المحترف. تفرّغ الكلام بـ Whisper، وتترجمه بنموذج لغوي يرى سياق الجمل
المحيطة، وتطبّق قواعد الترجمة المرئية (طول السطر وسرعة القراءة واتجاه الكتابة من اليمين).
ثم تعرض واجهة عربية فيها الفيديو بالترجمة، وبجانبه قائمة السطور التي تحتاج مراجعة مرتبة من
الأخطر، ويمكن تعديل كل سطر وتنزيل الملف المعدَّل.

</div>

## Try it

Requirements: Python 3.11+ and FFmpeg on PATH.

```bash
git clone https://github.com/MaherAlghazawi/arabic-subtitle-pipeline
cd arabic-subtitle-pipeline
pip install -e ".[all,ui]"
cp .env.example .env        # add the API key for the provider you use
subpipe ui                  # open http://127.0.0.1:7860
```

Or with Docker, see [Docker](#docker). For the command line, see [Command line](#command-line).

## How it works

```
video → FFmpeg (mono 16 kHz) → faster-whisper (VAD, word timestamps, confidence)
      → WhisperX word alignment (optional; per-segment fallback)
      → re-segmentation into sentence/clause units
      → context-aware LLM translation (strict 1:1, JSON schema, glossary, retries, cache)
      → subtitle rules (2 lines, 42 chars, 17 cps, 1-7 s, gap, natural line breaks, RTL)
      → output.ar.srt + review_report.md / .csv (riskiest lines first)
```

### Where subtitles are split

Before translation the transcript is regrouped into units that a subtitle can show
whole, so the model never has to translate half a sentence:

- A unit ends at a sentence end once it is at least 1 second long. A clause end
  (comma, semicolon, colon) ends it only when the rest of the sentence would not fit in
  the same unit (84 characters, 7 seconds).
- A pause of 0.7 s or more ends a unit only when the sentence cannot be kept whole; a
  pause of 1.5 s or more always does.
- Short parallel expressions are never divided, by a unit or a line break: "garbage in,
  garbage out", "no pain, no gain", "out of sight, out of mind". They are found by their
  shape (two halves of one to three words that start with the same word), not from a
  list.
- When a sentence is too long for one unit, the cut goes at a sentence end, then a
  clause end, then before a conjunction ("and", "because", "which", ...); never after a
  word like "the" or "of", never where it would leave a piece shorter than 1 second,
  and preferably where the rest of the sentence fits in the next unit.
- A transcript read from an `.srt` file (`--source-srt`) is regrouped the same way, with
  word times shared out by character count inside each cue. A unit whose start or end
  falls inside a cue is flagged `timing_estimated`. An `.srt` with no punctuation at all
  keeps its own cues.
- A clip cut out of a longer video often starts or ends mid-sentence. The first unit is
  marked when it starts with a lower-case letter or "…", the last when it has no
  sentence-final punctuation. The model is told the line is a fragment (so it does not
  invent the missing words), the subtitle gets a leading or trailing "…", and the review
  report flags it `partial_sentence`.

Measured on the 53-cue English transcript of the 3-minute test clip (see
[Results](#results)), 0.7.1 against 0.8.0:

| Input | Units carrying two sentences | Units under 1 s | Units ending with no punctuation | "garbage in, garbage out" divided |
|---|---|---|---|---|
| `.srt` transcript (`--source-srt`) | 8 → 4 | 10 → 0 | 11 → 3 | no → no |
| Word timings | 4 → 4 | 2 → 0 | 1 → 3 | no → no |
| Word timings, 0.8 s pause after "garbage in," | 5 → 4 | 2 → 0 | 1 → 3 | yes → no |

0.7.1 did not regroup `.srt` transcripts at all, so the first row is the cues as they
were. The word timings here are shared out by character count inside each cue, not
real speech-recognition times. The four units still carrying two sentences are short
pairs such as "And text? We'll get to text.", where the first sentence alone would be
under 1 second. The three units ending without punctuation end before "and" or "until",
or at a 1.3 s pause; 0.7.1 instead left two pieces under a second long ("For every
house," and "Learning, or training,"). The translation scores under [Results](#results)
were measured with 0.7.x and have not been re-run with this segmentation.

## Web UI

A hand-built Arabic (right-to-left) workspace served by a small FastAPI app, with no UI
framework and nothing loaded from the internet. Pick a video, choose a precision level
(fast, balanced or most accurate, which sets the Whisper model and word alignment) and
press translate. Provider, model, glossary and local-only mode sit under advanced settings.

The result opens like a subtitle editor: the video plays with the Arabic draft on it, and
beside it the lines that need review, riskiest first, each with its English source and
the reason it was flagged (the model's notes on uncertain lines are written in Arabic).
Click a line to play it in place, edit its text with a live character and reading-speed
meter, or mark it as checked. Each save rewrites `output.ar.srt` and the review reports,
so the download button always gives the edited file.

| New job | Review and edit |
|---|---|
| ![New job](docs/new-job.png) | ![Editor](docs/editor.png) |

Screenshots use a generated test video and sample lines.

The page uses IBM Plex Sans Arabic, bundled under the SIL Open Font License
(`src/subpipe/web/static/fonts/OFL.txt`).

API keys come from the environment or `.env` and never reach the page, which only learns
whether a key is present. Jobs run one at a time in a temporary folder. The server listens
on localhost only unless you pass `--host 0.0.0.0`; it has no login, so do not expose it
to a network you do not trust.

The same JSON endpoints work without the page:

| Method | Path | Does |
|---|---|---|
| GET | `/api/config` | Providers (with key present or not), Whisper models, subtitle rules |
| POST | `/api/jobs` | Multipart upload: `video`, `provider`, `model`, `whisper_model`, `align`, `local`, `glossary` |
| GET | `/api/jobs/{id}` | Status, current stage, summary, review rows, files |
| POST | `/api/jobs/{id}/preview` | `{"start": 0, "duration": 60}` burns a preview window |
| GET | `/api/jobs/{id}/media` | The uploaded video, with range requests for seeking |
| GET | `/api/jobs/{id}/subtitles.vtt` | The Arabic draft as WebVTT for the player |
| PATCH | `/api/jobs/{id}/subtitles/{index}` | `{"text": "..."}` edits a line, `{"reviewed": true}` marks it checked; rewrites the SRT and reports |
| GET | `/api/jobs/{id}/files/{name}` | Download `output.ar.srt`, `source.en.srt`, the reports, the log or the preview |

## Command line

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

Options: `--glossary glossary.csv`, `--no-align`, `--no-rlm`, `--local`, `--char-budget`.

Check the draft by eye with a burned-in preview (FFmpeg with libass renders Arabic
right to left with joined letters):

```bash
subpipe preview clip.mp4 out/output.ar.srt -o out/preview.mp4 --start 0 --duration 60
```

## Docker

```bash
docker build -t subpipe .
docker run --rm -p 127.0.0.1:7860:7860 --env-file .env -v subpipe-models:/home/app/.cache subpipe
```

The image has FFmpeg and Noto fonts, runs as a non-root user and starts the web UI.
Whisper models download into the `subpipe-models` volume on first use. Alignment is left
out to keep the image small; add it with `--build-arg WITH_ALIGN=1` (pulls PyTorch).
Word-level alignment needs `pip install -e ".[align]"` (pulls PyTorch); without it the
pipeline uses faster-whisper word timestamps.

## Review flags

| Flag | Meaning |
|---|---|
| `low_asr_confidence` | Low `avg_logprob`, high `no_speech_prob`, or low-probability words |
| `llm_uncertain` | The model marked an idiom, wordplay, slang or ambiguous reference |
| `glossary_miss` | A glossary term appears in the source but its target is missing |
| `alignment_fallback` | WhisperX could not align the segment; ASR timings used |
| `timing_estimated` | A long translation was split, or a unit boundary fell inside an `.srt` cue; times shared by character count |
| `partial_sentence` | The clip starts or ends in the middle of this sentence; the subtitle is marked with "…" |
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

## Evaluation

```bash
pip install -e ".[eval]"
subpipe evaluate out/output.ar.srt --ref ref.ar.srt \
    --ref-source ref.en.srt --offset 0 --label "my run"   # writes out/eval.json
subpipe results-table out1/eval.json out2/eval.json       # Markdown table for this README
```

| Metric | How it is computed |
|---|---|
| ASR WER | `jiwer`, transcript vs reference English, document level, lower-cased, punctuation removed |
| Arabic WER | `jiwer`, draft vs reference Arabic, document level, after Arabic normalization (diacritics, alef forms, ى/ي, ة/ه, punctuation). Crude: a correct paraphrase counts as errors |
| BLEU, chrF | `sacrebleu` 2.6.0 (signatures saved in `eval.json`), both sides normalized. Each draft subtitle is paired with the reference subtitle it overlaps most in time, so the two files need not share segmentation; reference lines with no draft count as empty |
| Rule compliance | Share of draft subtitles that break no rule (lines, chars per line, reading speed, duration, gap), with 1 ms of slack for `.srt` precision |
| Real-time factor, cost / media minute | From the run's `run_log.json`. Cost is tokens × the list price in `config.py`, not a billed amount |

Missing inputs give `n/a`, never an estimate.

### Results

Every number below was produced by `subpipe evaluate` / `results-table` on one run each.

**Test set:** a 3-minute excerpt (180 s, 53 transcript segments) from an English video
explaining machine-learning basics. Its license is unknown, so
neither the video nor any reference text is in this repository; only the scores are.
**Hardware:** Intel Core i5-8500T (6 cores), no GPU; Whisper `small` on CPU, WhisperX
alignment on. Glossary: `glossary.example.csv`.

| Run | Translation model | Alignment | Media (s) | ASR WER | Arabic WER | BLEU | chrF | Rule compliance % | Real-time factor | Cost / media min (USD) |
|---|---|---|---|---|---|---|---|---|---|---|
| Opus 5.5 | claude-opus-5-5 | whisperx (0 of 53 segments fell back) | 180 | n/a | 0.1652 | 66.66 | 79.29 | 78.3 | 0.667 | 0.0305 |
| Opus 5.5, char budget (0.7.0) | claude-opus-5-5 | whisperx (0 of 53 segments fell back) | 180 | n/a | 0.2783 | 48.99 | 70.94 | 91.7 | 1.138 | 0.0311 |
| Haiku 5.5 | claude-haiku-5-5 | whisperx (0 of 53 segments fell back) | 180 | n/a | 0.3597 | 43.55 | 68.77 | 72.1 | 0.656 | 0.0008 |

**Per-line character budget (`--char-budget`, off by default).** With this option the
prompt gives every line the most characters a viewer can read in its time on screen. On the same clip and transcript (the
`source.en.srt` was byte-identical), one Opus run raised rule compliance from 78.3% to
91.7%: reading-speed violations fell from 12 to 4 of 60 subtitles and the Arabic text got
10% shorter. BLEU fell from 66.66 to 48.99 and chrF from 79.29 to 70.94. Part of that is
expected, because a shorter line shares fewer words with a full-length reference, but some
shortening lost meaning (for example "one-hot encoding" lost the word for "hot"). The
real-time factor differs because speech recognition ran slower on the PC that day;
translation took 29.8 s in both runs. One run each, so run-to-run variation is not measured.
Because a too-fast line is flagged for the reviewer while lost meaning is not, the budget
is off by default; turn it on with `--char-budget` or the "shorter lines" switch in the UI.

**Read these with care:**

- **The Arabic reference was not made by a human translator.** It was drafted and then
  corrected by Claude (the same model family as both systems tested) and has not been
  reviewed by a person. Opus reuses some of the reference's exact phrasings, so the
  scores are indicative only and probably overstate Opus's lead over Haiku. A reference
  from an independent human translator is needed for a fair comparison.
- **ASR WER is not reported.** No independent human transcript exists for this video; the
  only English reference available was the Whisper transcript itself with four small
  corrections, and scoring Whisper against its own output would mean nothing.
- **One run per model on 180 s of one video.** No variance is measured.
- The violations left are mostly reading speed (Opus 12 of 60 subtitles, Haiku 17 of 61):
  dense narration that cannot be shown at 17 characters per second without cutting
  content. They are flagged for the reviewer rather than shortened automatically.
- Problems a reviewer would catch in the Haiku draft: the formula rendered in Arabic
  letters (ص = و × س + ب) while later lines keep W and B, "ChatGPT" transliterated,
  and English terms added in parentheses.

Speech-to-text alone on the same excerpt (`subpipe transcribe`, models cached): 106.2 s
with WhisperX alignment (real-time factor 0.59), 64.7 s without (0.36). In an earlier one-minute test,
alignment shifted segment starts by 20-140 ms and did not change the text, so `--no-align` is the faster choice on a
CPU when timing precision matters less.

## Tests

```bash
pip install -e ".[all,ui,eval,dev]"
pytest -q && ruff check . && ruff format --check .
```

The tests need FFmpeg but no network, no API key and no PyTorch: translation, speech
recognition and alignment are replaced by fakes where needed. GitHub Actions runs them,
plus a Docker build, on every push.

## License

MIT, see [LICENSE](LICENSE). The bundled IBM Plex Sans Arabic font is under the SIL Open
Font License.
