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

> 🗂️ **Detailed documentation is available in the [`docs/`](docs/) folder:**
> - **[CURRENT_ARCHITECTURE.md](docs/CURRENT_ARCHITECTURE.md)** — Current pipeline architecture, VRAM management, error recovery, and usage guide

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

This section covers **everything** you need to set up the project from scratch — hardware, software, audio files, and verification steps.

---

### ✅ What You Need — Complete Checklist

#### Hardware Requirements

| Item | Required? | Notes |
|---|---|---|
| **A computer** | ✅ Required | Windows, macOS, or Linux |
| **CPU** | ✅ Required | Any modern processor. Multi-core helps. |
| **RAM** | ✅ Required | Minimum **8 GB** (16 GB+ recommended for large audio files) |
| **NVIDIA GPU** | ⭐ Recommended | 6 GB+ VRAM. CUDA-capable. Makes transcription **5-10× faster**. |
| **Disk space** | ✅ Required | ~1 GB for project + Python deps, ~3-5 GB for Whisper model cache, ~2 GB for Ollama model |
| **Audio file** | ✅ Required | Any lecture, podcast, interview, or recording (see [Where to get audio](#where-to-get-audio-files) below) |

> 💡 **No GPU? No problem.** The pipeline auto-falls back to CPU. It'll be slower (expect 3-5× realtime instead of 0.3×), but it works.

#### Software Prerequisites

| Software | Version | Why you need it | Install check |
|---|---|---|---|
| **Python** | 3.10+ | Runs the entire pipeline | `python --version` |
| **Git** | Any | Clone the repository | `git --version` |
| **Ollama** | Latest | Runs the local LLM for transcript cleanup | `ollama --version` |
| **FFmpeg** | 4.0+ | Audio compression | `ffmpeg -version` |
| **Terminal** | Any | Run commands | — |

---

### Step 0: Verify Your System

Before cloning anything, check what you're working with:

```bash
# Check Python version (needs 3.10+)
python --version

# Check if you have an NVIDIA GPU (Windows)
nvidia-smi

# Check if you have an NVIDIA GPU (macOS/Linux)
nvidia-smi

# If nvidia-smi isn't found, you're on CPU mode — that's fine, just slower.
```

**Output you want to see:**
```
Python 3.10.4 or higher
+-----------------------------------------------------------------------------+
| NVIDIA-SMI 545.84 | CUDA Version: 12.3 | GPU: NVIDIA GeForce RTX 3060 12GB |
+-----------------------------------------------------------------------------+
```
*(If no GPU shows up, continue anyway — CPU fallback works.)*

---

### Step 1: Clone the Repository

```bash
git clone https://github.com/gojodennis/small-transcribe.git
cd small-transcribe
```

You should now be inside the `small-transcribe/` directory. Verify:
```bash
ls        # or `dir` on Windows
# You should see: README.md  main.py  requirements.txt  download_ffmpeg.py  src/  docs/  output/
```

---

### Step 2: Create a Python Virtual Environment

Isolate the project's dependencies from your system Python:

```bash
# Create the virtual environment
python -m venv .venv

# Activate it:
# ── Windows ──
.venv\Scripts\activate

# ── macOS / Linux ──
source .venv/bin/activate
```

**Verify it worked** — your terminal prompt should now show `(.venv)` at the start:
```bash
(.venv) C:\Users\You\small-transcribe>
```

---

### Step 3: Install Python Dependencies

```bash
pip install -r requirements.txt
```

This installs:
| Package | What it's for |
|---|---|
| `faster-whisper` | GPU-accelerated speech-to-text (CTranslate2 backend) |
| `ollama` | Python client to talk to the local Ollama server |
| `jiwer` | Word Error Rate / Character Error Rate calculation |
| `tqdm` | Progress bars for LLM chunk processing |

**Verify:**
```bash
pip list
# You should see: faster-whisper, ollama, jiwer, tqdm, plus their dependencies
```

---

### Step 4: Install FFmpeg

FFmpeg compresses your audio before transcription. Two options:

**Option A — Windows: Use the download script (easiest)**
```bash
python download_ffmpeg.py
```
This downloads FFmpeg 6.1 + FFprobe into `bin/` automatically. No manual steps.

**Option B — Install system-wide (any OS):**
```bash
# ── Windows (using winget) ──
winget install ffmpeg

# ── macOS ──
brew install ffmpeg

# ── Linux (Ubuntu/Debian) ──
sudo apt update && sudo apt install ffmpeg

# ── Linux (Fedora) ──
sudo dnf install ffmpeg
```

**Verify FFmpeg is available:**
```bash
ffmpeg -version
```
You should see version info starting with `ffmpeg version ...`

> 💡 If you used the download script (`Option A`), FFmpeg lives in `bin/` and won't appear in your system PATH. That's fine — the Python code checks `bin/` first.

---

### Step 5: Install Ollama and Pull a Model

Ollama runs the local LLM that cleans up your transcript. Download from [ollama.com/download](https://ollama.com/download) or use:

```bash
# ── Linux / macOS ──
curl -fsSL https://ollama.com/install.sh | sh

# ── Windows ──
# Download the installer from https://ollama.com/download
# Run it — Ollama adds itself to PATH automatically.
```

**Verify Ollama is running:**
```bash
ollama --version
ollama list     # Should show "NAME  ID  SIZE  MODIFIED" header (table may be empty)
```

**Pull the default LLM model:**
```bash
ollama pull llama3.2:3b
```

This downloads ~2 GB. Once done, verify:
```bash
ollama list
# You should see: llama3.2:3b  ...  2.0 GB
```

**Alternative models you can use:**
| Model | Size | Quality | Speed |
|---|---|---|---|
| `llama3.2:3b` | ~2 GB | Good (default) | Fast |
| `llama3.1:8b` | ~4.7 GB | Better | Slower |
| `mistral` | ~4.1 GB | Very good | Medium |
| `phi3:mini` | ~2.2 GB | Good | Fast |

Set a different model with `--llm-model mistral` when running.

---

### Step 6: (Optional but Recommended) Get a Test Audio File

You can't run the pipeline without audio. Here's where to get some:

**Quick test — download a short sample (30 seconds):**
```bash
# Download a public-domain Hinglish sample
curl -L -o test_sample.mp3 "https://www.soundhelix.com/examples/mp3/SoundHelix-Song-1.mp3"
```

**Better — use your own audio:**
- 📱 **Record yourself** — speak in Hinglish/English/Hindi for 1-2 minutes on your phone, transfer the file.
- 🎙️ **Download a podcast clip** — many podcasts offer free MP3 downloads.
- 📚 **Find public domain lectures** — search for "public domain lecture mp3" or "Hinglish discourse sample".
- 🎬 **Extract audio from a video** — use `ffmpeg -i video.mp4 -vn audio.mp3` to pull the audio track.

**For the best test with this pipeline**, use a ~5-30 minute audio file in **Hinglish** (Hindi + English) — that's what the pipeline is tuned for. But English, Hindi, or any language works too.

---

### Step 7: Verify Everything Is Ready

Run this checklist to confirm your setup is complete:

```bash
# 1. In the project directory?
pwd
# → should end with \small-transcribe

# 2. Virtual environment active?
# → prompt should start with (.venv)

# 3. Python dependencies installed?
python -c "import faster_whisper; print('faster-whisper OK')"
python -c "import ollama; print('ollama OK')"
python -c "import jiwer; print('jiwer OK')"

# 4. FFmpeg accessible?
python -c "
import subprocess
result = subprocess.run(['ffmpeg', '-version'], capture_output=True, text=True)
print('FFmpeg OK' if result.returncode == 0 else 'FFmpeg NOT FOUND')
"

# 5. Ollama running with a model pulled?
ollama list

# 6. Audio file exists?
ls test_sample.mp3   # or `dir test_sample.mp3` on Windows
```

If all 6 pass, you're ready. If any fail, go back to the relevant step above.

---

### Step 8: Run the Pipeline

**Single file — quick run with defaults:**
```bash
python main.py "test_sample.mp3"
```

**With custom options:**
```bash
python main.py "lecture.mp3" \
    --whisper-model medium \
    --llm-model llama3.2:3b \
    --language hi \
    --output-dir ./my-transcripts \
    --eval
```

**Process a whole folder of audio files:**
```bash
python main.py "./recordings/"
```

**Re-process an existing raw transcript (skip audio stages):**
```bash
python main.py "output/lecture_raw_asr.txt" --llm-model llama3.2:3b
```

**Run with quality evaluation:**
```bash
python main.py "lecture.mp3" --eval
```

---

### Step 9: Check Your Output

After a successful run, look in the `output/` folder (or your custom `--output-dir`):

```
output/
├── lecture_compressed.ogg      # ≈80% smaller audio (can be deleted after)
├── lecture_raw_asr.txt         # Raw Whisper output (before cleanup)
├── lecture_final.md            # ✅ Clean, formatted transcript (this is your result!)
└── lecture_meta.json           # Run metadata, timings, model info
```

Open `lecture_final.md` — that's your polished transcript. If you used `--eval`, check `lecture_meta.json` for the quality report.

---

### CLI Arguments Reference

| Argument | Default | Description |
|---|---|---|
| `input` | *(required)* | Path to an audio file or a folder of audio files |
| `--whisper-model`, `-w` | `medium` | Whisper model size: `tiny`, `base`, `small`, `medium`, `large-v3` |
| `--llm-model`, `-l` | `llama3.2:3b` | Ollama model for post-processing |
| `--language`, `-L` | `hi` | Whisper language hint (e.g., `hi` for Hindi/Hinglish, `en` for English) |
| `--output-dir`, `-o` | `./output` | Directory to save results |
| `--eval`, `-e` | `false` | Run WER evaluation comparing original vs. compressed transcription |

---

### Output Files

For each processed audio file, the pipeline generates:

| File | Contents |
|---|---|
| `<name>_compressed.ogg` | Compressed audio (mono, 16kHz, Opus) — can be deleted after run |
| `<name>_raw_asr.txt` | Raw Whisper transcript (before LLM cleanup) — useful for comparing |
| `<name>_final.md` | ✅ **Clean, formatted Markdown transcript** — your main result |
| `<name>_meta.json` | Run metadata: timings, model info, compression stats, evaluation results |

See the `output/` folder for example files.

---

### Troubleshooting Common Setup Issues

| Symptom | Likely cause | Fix |
|---|---|---|
| `Python not found` | Python not installed or not in PATH | Install Python 3.10+ from [python.org](https://python.org), check "Add to PATH" |
| `pip not found` | Python's package manager missing | Use `python -m pip install ...` instead |
| `No module named faster_whisper` | Dependencies not installed | Run `pip install -r requirements.txt` with venv activated |
| `ffmpeg: command not found` | FFmpeg not installed | Run `python download_ffmpeg.py` (Windows) or `brew install ffmpeg` / `sudo apt install ffmpeg` |
| `ollama: command not found` | Ollama not installed | Download from [ollama.com/download](https://ollama.com/download) |
| `model "llama3.2:3b" not found` | Ollama model not pulled | Run `ollama pull llama3.2:3b` |
| `CUDA_ERROR: out of memory` | GPU VRAM is full | Use a smaller Whisper model (`--whisper-model small`), or run on CPU: set `CUDA_VISIBLE_DEVICES=""` |
| `CUDA not available` | No NVIDIA GPU or bad drivers | Pipeline auto-falls back to CPU — slower but works |
| `FileNotFoundError: ffmpeg.exe` | Python can't find FFmpeg | Run `python download_ffmpeg.py` (Windows) or install system-wide |

---

## Debug with VS Code

The project includes a pre-configured VS Code launch configuration (`.vscode/launch.json`) so you can jump straight into debugging without CLI commands.

### Prerequisites

- **VS Code** with the [Python extension](https://marketplace.visualstudio.com/items?itemName=ms-python.python) installed
- A `sample.mp3` audio file in the project root (or update the `args` in `.vscode/launch.json` to point to your file)

### How to use

1. Place your audio file as `sample.mp3` in the project root.
2. Open the project in VS Code.
3. Set breakpoints anywhere in `src/` or `main.py`.
4. Press **F5** (or go to Run → Start Debugging) and select **"Run Project"**.

The debug launcher is already configured to run the pipeline with:
- **Whisper model:** `tiny` (fastest for debugging)
- **LLM model:** `llama3.2:3b`
- **Language:** `hi`
- **Output directory:** `./output_files`
- **Evaluation:** enabled

This lets you step through the entire pipeline line-by-line — separate the compression, transcription, and LLM post-processing, and inspect variables at each stage.

> 💡 The `tiny` Whisper model is the smallest and fastest — perfect for debugging. Switch to `medium` or `large-v3` in `launch.json` for production use.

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
├── docs/                    # Detailed documentation
│   └── CURRENT_ARCHITECTURE.md  # Pipeline architecture, VRAM management & decisions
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
