# Small Transcribe

**A GPU-accelerated speech transcription pipeline that compresses audio, transcribes it with Whisper, and cleans up the output with a local LLM — all on your own machine.**

Created by **[gojodennis](https://github.com/gojodennis)**

---

## What is this?

Small Transcribe takes long audio files (lectures, discourses, podcasts) and produces clean, readable transcripts — without sending your data to any cloud service.

**The problem it solves:** Raw speech-to-text output is messy. It's full of typos, hallucinated words, broken sentences, and formatting issues — especially for multilingual or code-switched audio like Hinglish (Hindi + English). Manually cleaning up hours of transcript is painful and slow.

**What this project does:**

1. **Compresses** your audio to a smaller format (Opus/OGG) so transcription runs faster and uses less memory.
2. **Transcribes** the compressed audio using [faster-whisper](https://github.com/SYSTRAN/faster-whisper) (a CTranslate2-based Whisper implementation) with GPU acceleration and Silero VAD.
3. **Post-processes** the raw transcript through a local LLM ([Ollama](https://ollama.com/)) to fix spelling, transliterate scripts, remove hallucinations, and format the text into clean Romanized Hinglish paragraphs.
4. **Evaluates** transcription quality by comparing compressed vs. original audio outputs using Word Error Rate (WER) and Character Error Rate (CER).

Everything runs locally. Your audio never leaves your machine.

---

## How it works

```
┌──────────────┐     ┌──────────────┐     ┌──────────────┐     ┌──────────────┐
│  Input Audio │────▶│  Compressor  │────▶│  Transcriber │────▶│    LLM       │
│  (.mp3, etc) │     │  (FFmpeg)    │     │  (Whisper)   │     │  Post-Proc   │
└──────────────┘     └──────────────┘     └──────────────┘     └──────┬───────┘
                                                                      │
                                                                      ▼
                                                               ┌──────────────┐
                                                               │   Output     │
                                                               │  (.md, .json │
                                                               │   .txt)      │
                                                               └──────────────┘
```

### Key Components

| File | What it does |
|---|---|
| `main.py` | CLI entry point. Accepts a file or folder of audio files, parses arguments, and kicks off the pipeline. Also supports re-processing raw `.txt` files through the LLM only. |
| `src/pipeline.py` | Orchestrates the full pipeline: compress → transcribe → unload Whisper → post-process with LLM → save outputs. Manages GPU VRAM by unloading Ollama before ASR and Whisper before LLM. |
| `src/compressor.py` | Compresses audio to mono 16kHz Opus/OGG using FFmpeg. Reports file size reduction ratio. |
| `src/transcriber.py` | Loads faster-whisper with automatic GPU/CPU fallback. Transcribes audio with Silero VAD filtering and a Hinglish-tuned initial prompt for better accuracy. |
| `src/post_processor.py` | Chunks the raw transcript into ~200-word blocks and sends each through Ollama for transliteration, cleanup, and formatting. Includes guardrails against Devanagari script drift, repetition loops, and LLM meta-commentary. |
| `src/evaluator.py` | Computes WER and CER between original and compressed audio transcriptions using [jiwer](https://github.com/jitsi/jiwer). Prints a formatted evaluation report. |
| `download_ffmpeg.py` | Downloads prebuilt FFmpeg and FFprobe binaries into `bin/` for Windows. |

### VRAM Management

The pipeline is designed for machines with limited GPU memory (e.g., 8GB VRAM). It actively manages memory by:

- **Unloading Ollama** before Whisper runs (frees VRAM for ASR)
- **Unloading Whisper** before Ollama runs (frees VRAM for LLM post-processing)
- Automatic **CPU fallback** if CUDA fails mid-transcription

---

## Setup

### Prerequisites

- **Python 3.10+**
- **FFmpeg** — either installed system-wide or downloaded into `bin/` (see step 3 below)
- **Ollama** — installed and running locally ([install guide](https://ollama.com/download))
- **NVIDIA GPU** (recommended) — CUDA-capable GPU with 6GB+ VRAM for fast transcription. CPU-only mode works but is significantly slower.

### 1. Clone the repository

```bash
git clone https://github.com/gojodennis/small-transcribe.git
cd small-transcribe
```

### 2. Create a virtual environment and install dependencies

```bash
python -m venv .venv

# Windows
.venv\Scripts\activate

# macOS/Linux
source .venv/bin/activate

pip install -r requirements.txt
```

### 3. Get FFmpeg

**Option A — Use the download script (Windows):**

```bash
python download_ffmpeg.py
```

This downloads FFmpeg and FFprobe into the `bin/` folder automatically.

**Option B — Install system-wide:**

- **Windows:** `winget install ffmpeg` or download from [ffmpeg.org](https://ffmpeg.org/download.html)
- **macOS:** `brew install ffmpeg`
- **Linux:** `sudo apt install ffmpeg`

### 4. Pull an Ollama model

```bash
ollama pull llama3.2:3b
```

You can use a different model — just pass `--llm-model <model_name>` when running.

### 5. Run

**Single file:**

```bash
python main.py "path/to/your/audio.mp3"
```

**Entire folder:**

```bash
python main.py "path/to/audio/folder/"
```

**With custom options:**

```bash
python main.py "audio.mp3" --whisper-model medium --llm-model llama3.2:3b --language hi --output-dir ./results
```

**Re-process a raw transcript through the LLM only:**

```bash
python main.py "output/example_raw_asr.txt" --llm-model llama3.2:3b
```

**Run with WER evaluation (compares original vs. compressed transcription):**

```bash
python main.py "audio.mp3" --eval
```

### CLI Arguments

| Argument | Default | Description |
|---|---|---|
| `input` | *(required)* | Path to an audio file or a folder of audio files |
| `--whisper-model`, `-w` | `medium` | Whisper model size: `tiny`, `base`, `small`, `medium`, `large-v3` |
| `--llm-model`, `-l` | `llama3.2:3b` | Ollama model for post-processing |
| `--language`, `-L` | `hi` | Whisper language hint (e.g., `hi` for Hindi/Hinglish, `en` for English) |
| `--output-dir`, `-o` | `./output` | Directory to save results |
| `--eval`, `-e` | `false` | Run WER evaluation comparing original vs. compressed transcription |

### Output Files

For each processed audio file, the pipeline generates:

| File | Contents |
|---|---|
| `<name>_compressed.ogg` | Compressed audio (mono, 16kHz, Opus) |
| `<name>_raw_asr.txt` | Raw Whisper transcript (before LLM cleanup) |
| `<name>_final.md` | Clean, formatted Markdown transcript (after LLM post-processing) |
| `<name>_meta.json` | Run metadata: timings, model info, compression stats, evaluation results |

See the `output/` folder for example files.

---

## Project Structure

```
small-transcribe/
├── main.py                  # CLI entry point
├── requirements.txt         # Python dependencies
├── download_ffmpeg.py       # FFmpeg installer script (Windows)
├── .gitignore               # Git ignore rules
├── README.md                # This file
│
├── src/
│   ├── pipeline.py          # Pipeline orchestrator
│   ├── compressor.py        # Audio compression (FFmpeg)
│   ├── transcriber.py       # ASR transcription (faster-whisper)
│   ├── post_processor.py    # LLM post-processing (Ollama)
│   └── evaluator.py         # WER/CER evaluation (jiwer)
│
├── bin/                     # FFmpeg/FFprobe binaries (git-ignored)
│
└── output/                  # Pipeline output files
    ├── example_final.md     # Example cleaned transcript
    ├── example_meta.json    # Example run metadata
    └── example_raw_asr.txt  # Example raw ASR output
```

---

## Contributing

Contributions are welcome! Whether you're fixing a typo, improving transcription accuracy, or adding support for new languages — we'd love your help.

### Getting Started

1. **Fork** the repository on GitHub.
2. **Clone** your fork locally.
3. **Create a branch** from `main` for your work:
   ```bash
   git checkout -b feature/your-feature-name
   ```
4. **Make your changes**, commit with clear messages, and push to your fork.
5. **Open a Pull Request** back to the `main` branch of this repo.

### Branching Conventions

- `main` — stable, working code. Never push directly to `main`.
- `feature/<name>` — for new features (e.g., `feature/add-english-support`)
- `fix/<name>` — for bug fixes (e.g., `fix/vram-leak-on-retry`)
- `docs/<name>` — for documentation changes

### Code Standards

- **Keep it simple.** This project values readable, straightforward code over clever abstractions. If a junior developer can't understand your code on first read, simplify it.
- **Write docstrings.** Every function should have a docstring explaining what it does, its parameters, and its return value.
- **Don't break existing behavior.** If your change affects the pipeline output, mention it in the PR description and explain why.
- **Test your changes.** Run the pipeline on at least one audio file before submitting. If you're adding evaluation logic, verify the numbers make sense.
- **Keep commits focused.** One logical change per commit. Don't mix unrelated fixes in a single commit.

### Pull Request Expectations

Every PR should include:

1. **A clear title** describing what the change does.
2. **A description** explaining *why* the change is needed and *how* it works.
3. **What you tested** — describe how you verified the change works.
4. **Screenshots or output samples** if relevant (e.g., before/after transcript quality).

---

## 🤖 AI-Assisted Code Policy

We embrace the use of AI tools (GitHub Copilot, ChatGPT, Claude, Gemini, etc.) as part of the development process — they're great for boilerplate, brainstorming, and getting unstuck. But we ask for **honesty and transparency**.

### The Rule

**If you used AI assistance while writing code for a PR, you must say so in the PR description.**

Specifically, include an **"AI Assistance"** section in your PR that answers:

1. **Did you use AI tools?** (Yes / No)
2. **Which parts were AI-assisted?** (e.g., "The regex in `normalize_text` was suggested by Copilot", "Claude helped me draft the retry logic in `post_processor.py`", "I used ChatGPT to generate the FFmpeg command flags")
3. **Did you review and understand the AI-generated code?** (This should always be "Yes" — if you don't understand it, don't submit it.)

### Why?

- **Learning.** If you're a young developer, the whole point is to *learn*. Submitting AI-generated code you don't understand teaches you nothing.
- **Trust.** Reviewers need to know which parts deserve extra scrutiny. AI-generated code can look correct but contain subtle bugs.
- **Honesty.** This is a small project built for learning and sharing. There's zero shame in using AI — just be upfront about it.

### Example PR Description

```markdown
## What this PR does
Adds automatic retry with exponential backoff when Ollama times out during post-processing.

## AI Assistance
- **Used AI?** Yes
- **What parts?** GitHub Copilot autocompleted the exponential backoff calculation.
  I used Claude to help structure the retry loop and understand the Ollama client error types.
- **Reviewed?** Yes — I tested it by manually killing Ollama mid-run and verified the retry kicks in correctly.
```

> **Bottom line:** Use AI all you want. Just don't pretend you didn't. 🤝

---

## License

This project is open source. Feel free to use, modify, and share it.

---

*Built with ❤️ by [gojodennis](https://github.com/gojodennis)*
