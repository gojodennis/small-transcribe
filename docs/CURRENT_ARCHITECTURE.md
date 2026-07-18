# Architecture — How the Pipeline Works

This document explains the end-to-end flow of Small Transcribe: what happens when you run `python main.py audio.mp3` from the moment you press Enter to the moment you get your clean transcript.

---

## High-Level Flow

```
YOUR COMMAND
    │
    ▼
┌─────────────────────────────────────────────────────────────────────────┐
│  main.py (CLI Entry Point)                                              │
│  • Parses arguments                                                     │
│  • Validates input path                                                 │
│  • Branches: folder, single audio, or raw .txt                          │
└──────────────────────────┬──────────────────────────────────────────────┘
                           │
              (audio file detected)
                           │
                           ▼
┌─────────────────────────────────────────────────────────────────────────┐
│  pipeline.py (Orchestrator)                                             │
│  Controls the 4-stage pipeline:                                        │
│                                                                         │
│  Stage 1 ──────────────────────────────────────────────────────────┐   │
│  │  compressor.py                           Audio Compression      │   │
│  │  FFmpeg subprocess:                      ┌──────────────────┐   │   │
│  │  input.mp3 ──► mono 16kHz Opus 24kbps ──► compressed.ogg    │   │   │
│  │                                          └────────┬─────────┘   │   │
│  └────────────────────────────────────────────────────┼─────────────┘   │
│                                                       │                 │
│  ┌── [VRAM: ollama stop <model>]  frees GPU memory ──┘                 │
│  │                                                                      │
│  │  Stage 2 ──────────────────────────────────────────────────────────┐ │
│  │  │  transcriber.py                          Speech-to-Text         │ │
│  │  │  faster-whisper:                        ┌──────────────────┐    │ │
│  │  │  compressed.ogg ──► Silero VAD ──► ASR ─► raw_asr.txt      │    │ │
│  │  │  GPU (CUDA) with CPU fallback           └────────┬─────────┘    │ │
│  │  └────────────────────────────────────────────────────┼────────────┘ │
│  │                                                       │               │
│  │  ┌── [Optional: Stage 2b — Evaluation ASR]           │               │
│  │  │  Transcribes original audio too (same Whisper     │               │
│  │  │  model, no extra VRAM cost)                       │               │
│  │  └────────────────────────────────────────────────────┘              │
│  │                                                                      │
│  ┌── [VRAM: unload Whisper + gc.collect()]  frees GPU memory ─────────┐│
│  │                                                                     ││
│  │  Stage 3 ───────────────────────────────────────────────────────────┘│
│  │  │  post_processor.py                         LLM Cleanup            │
│  │  │  Ollama (local server):                                           │
│  │  │                                                                   │
│  │  │  raw_asr.txt ──► chunk into ~200 word blocks ──┐                  │
│  │  │                     │                          │                  │
│  │  │                     ├── chunk 1 ──► Ollama ──► corrected chunk 1 │
│  │  │                     ├── chunk 2 ──► Ollama ──► corrected chunk 2 │
│  │  │                     └── chunk N ──► Ollama ──► corrected chunk N │
│  │  │                                                │                  │
│  │  │                          ◄── stitch together ──┘                  │
│  │  │                                                │                  │
│  │  │                                          ┌─────▼──────────────┐   │
│  │  │                                          │ final.md           │   │
│  │  │                                          └────────────────────┘   │
│  │                                                                      │
│  │  Stage 4 (optional) ──────────────────────────────────────────────── │
│  │  │  evaluator.py                              Quality Report         │
│  │  │  jiwer:                                                          │
│  │  │  original ASR vs compressed ASR ──► WER / CER report             │
│  │                                                                      │
│  └──────────────────────────────────────────────────────────────────────┘
│
└──► Output files:
     • example_final.md      — Clean, formatted transcript
     • example_raw_asr.txt   — Raw Whisper output (before LLM)
     • example_compressed.ogg— Compressed audio
     • example_meta.json     — Full run metadata + eval results
```

---

## Detailed Stage-by-Stage Walkthrough

### Stage 0: CLI Entry (`main.py`)

When you run `python main.py "lecture.mp3"`:

1. **Windows DLL setup** — On Windows, `main.py` scans `site-packages/nvidia/` directories for CUDA DLL folders and registers them via `os.add_dll_directory()` and `PATH`. This ensures CUDA libraries can be found at runtime.

2. **Argument parsing** — `argparse` reads your CLI flags:
   - `input` → path to audio file or folder (required)
   - `--whisper-model` → model size: `tiny`, `base`, `small`, `medium`, or `large-v3`
   - `--llm-model` → Ollama model name (e.g. `llama3.2:3b`, `mistral`, `llama2`)
   - `--language` → Whisper language hint (ISO code like `hi`, `en`)
   - `--output-dir` → where to save results
   - `--eval` → whether to run quality evaluation

3. **Input routing** — `main.py` checks what you passed:
   - **A folder** → scans for audio files (`.mp3`, `.wav`, `.m4a`, `.ogg`, `.flac`, `.wma`, `.aac`, `.webm`), processes each in sequence. Evaluation only runs on the first file.
   - **A `.txt` file** → skips compression + ASR entirely, runs LLM post-processing only. This lets you re-process a previously generated `_raw_asr.txt` with a different LLM model.
   - **An audio file** → runs the full pipeline.

---

### Stage 1: Audio Compression (`compressor.py`)

**Why compress?** Raw audio files (especially MP3/WAV at high bitrates) are large. Transcribing them is slower and uses more GPU memory. Compressing to mono 16kHz Opus at 24 kbps makes everything faster with negligible accuracy loss.

**What FFmpeg does:**
```
Input: lecture.mp3 (stereo, 44.1kHz, 128 kbps, ~30 MB for 30 min)
    │
    ▼
FFmpeg command:
  ffmpeg -y -i input.mp3 -ar 16000 -ac 1 -c:a libopus -b:a 24k output.ogg
    │
    ▼
Output: lecture_compressed.ogg (mono, 16kHz, Opus 24 kbps, ~5 MB for 30 min)
```

**Before/After Example:**
| Metric | Before (MP3) | After (Opus) |
|---|---|---|
| Sample rate | 44,100 Hz | 16,000 Hz |
| Channels | Stereo (2) | Mono (1) |
| Bitrate | 128 kbps | 24 kbps |
| Size (30 min) | ~28 MB | ~5.4 MB |
| Size (1 hour) | ~56 MB | ~10.8 MB |
| Compression ratio | — | ~80% smaller |

**How the code works:**
- `compressor.py` finds FFmpeg by checking `bin/ffmpeg.exe` first, then the system PATH.
- It runs FFmpeg as a subprocess and waits for completion.
- After compression, it reports file sizes, compression ratio, and elapsed time.
- It also extracts audio duration via FFprobe for later metadata.

---

### Interlude: VRAM Management

Before Stage 2, the pipeline **stops the Ollama LLM server's loaded model**:

```bash
ollama stop llama3.2:3b
```

This frees GPU VRAM that Ollama was using. Whisper needs it — the `medium` model alone takes ~5 GB of VRAM. On an 8 GB GPU, both models can't fit simultaneously.

> **Real-world analogy:** You have a small desk. You can only work on one big project at a time. Before switching tasks, you put away the current project to make space for the next one.

---

### Stage 2: Speech-to-Text Transcription (`transcriber.py`)

The compressed audio is fed to **[faster-whisper](https://github.com/SYSTRAN/faster-whisper)**, a highly optimized reimplementation of OpenAI's Whisper model using CTranslate2.

**Key details:**
- **Model loading:** `load_whisper_model()` tries CUDA (GPU, float16) first. If that fails, it tries CUDA again — and if that fails mid-transcription, it auto-retries on CPU (int8). This double-fallback makes the pipeline robust on machines with driver issues.
- **GPU verification:** After loading on GPU, it runs a 1-second dummy transcription (silence) to force lazy DLL loading. If the DLLs fail to load, it falls back early rather than failing mid-transcription.
- **Voice Activity Detection:** Silero VAD (built into faster-whisper) filters out silence and non-speech, reducing hallucinations and speeding things up.
- **Initial prompt:** A carefully crafted Hinglish prompt guides Whisper toward Romanized Hindi vocabulary and common spiritual terms (Ashtavakra, Brahman, Osho, etc.).
- **Beam search:** `beam_size=5` improves accuracy by considering multiple transcription hypotheses.

**Example — what raw ASR output looks like:**

```
न जणक वाज कथं ग्डानं मवाप्नोती कथं मोक्तिर भवीश्यती वैराग्यंज कथं प्राप्तं एत द्रूही मम प्रभु अस्टवक्र वाज मूप्तिम्मिच्यसीचे तात विषयान विषवत्यज क्षमार्जव दया तोष सत्यम् पीवशर्पज So the first question that is asked is how does this knowledge happen and how does one gets freedom
```

This is what Whisper produces: a mix of Devanagari, garbled Sanskrit, phonetic errors, and English — with no punctuation.

---

### Stage 3: LLM Post-Processing (`post_processor.py`)

This is where the magic happens. The raw ASR output gets cleaned up by a local LLM (Llama 3.2 3B via Ollama).

**Step 3a: Chunking**

The raw transcript is split into ~200-word chunks. Chunks respect segment boundaries so sentences aren't cut mid-way. Each chunk is processed independently, which:
- Stays within the LLM's context window.
- Allows parallelism (though currently sequential).
- Keeps individual LLM calls fast (~1-3 seconds per chunk).

**Step 3b: Correction (per chunk)**

Each chunk is sent to Ollama with a detailed system prompt that instructs the model to:

1. **Transliterate Devanagari → Romanized Hinglish** — `न जणक वाज` → `Janaka uvacha`
2. **Fix ASR phonetic errors** — `ग्डानं` → `gyanam`, `मवाप्नोती` → `avapnoti`
3. **Correct Sanskrit shlokas** to standard Roman transliteration using 13+ specific examples from the Ashtavakra Gita embedded in the prompt.
4. **Remove hallucinations** — filter out nonsense words, foreign scripts (Chinese, Hebrew, Cyrillic), and weird English phrases ("kilograms" in a spiritual discourse context).
5. **Format properly** — add punctuation, capitalization, and paragraph breaks.
6. **Output ONLY cleaned text** — no meta-commentary, no "Sure! Here is your transcript" preambles.

The model runs at `temperature=0.2` for strict, consistent output.

**Step 3c: Context passing**

The last 40 words of each corrected chunk are passed as context to the next chunk. This ensures continuity — the LLM knows what was discussed previously and produces coherent flowing text.

**Step 3d: Guardrails & Retry**

If a chunk's output contains **Devanagari script** or is **repetitive** (low unique-word ratio), the pipeline retries with stricter settings:
- Devanagari issue → retry with `temperature=0.0` and a strict "ONLY Latin characters" prompt.
- Repetition loop → retry with `temperature=0.5` to break out of the loop.

If retry still fails, **hard guardrails** kick in:
- Programmatic stripping of any remaining Devanagari words.
- Sentence-level deduplication for repetition loops.

**Example — corrected output:**

```
Janaka uvacha:
"Katham gyanam avapnoti, katham muktir bhavishyati?
Vairagyam cha katham praptam, etat bruhi mama prabho."

Ashtavakra uvacha:
"Muktimmichhasi chet tata, vishayan vishavat tyaja.
Kshamarjava daya tosha, satyam piyushavad bhaja."
So the first question that is asked is: how does this knowledge happen, and how does one get freedom?

The seeker is asking about the path to liberation. He wants to understand the nature of knowledge and how vairagya (dispassion) is achieved. Ashtavakra's response is immediate and profound — he says if you want liberation, renounce worldly pleasures like poison.
```

---

### Stage 4: Quality Evaluation (optional, `evaluator.py`)

When you pass `--eval`, the pipeline transcribes **both** the original uncompressed audio and the compressed audio using the same Whisper model. It then computes:

- **Word Error Rate (WER):** What fraction of words differ between the two transcripts. Lower is better.
- **Character Error Rate (CER):** Same at the character level.

Both metrics use the `jiwer` library with normalization (lowercase, remove diacritics, strip punctuation).

**Why this matters:** It proves that compression doesn't hurt transcription quality. The target is < 1% WER difference — and typical results show 0.2–0.8%, meaning compression saves 80% disk space for less than 1% accuracy loss.

**Example report:**
```
======================================================================
               TRANSCRIPTION PIPELINE EVALUATION REPORT
======================================================================
FILE SIZE METRICS:
  - Original Audio Size     : 28.50 MB (lecture.mp3)
  - Compressed Audio Size   : 5.20 MB (lecture_compressed.ogg)
  - File Size Reduction     : 81.8% (Target: >= 50%)
  - Status                  : PASS

ACCURACY METRICS:
  - Word Error Rate (WER)   : 0.43% (Target delta: <= 1.0%)
  - Character Error Rate(CER): 0.21%
  - Status                  : PASS

LATENCY BREAKDOWN:
  - Compression Time        : 3.21s
  - ASR Transcription Time  : 45.67s
  - LLM Post-Processing Time: 120.45s
  - Total End-to-End Time   : 169.33s
  - Target Met (< 30 mins)  : YES
```

---

## Output Files

After a successful run, you get four files:

| File | Size | Contains |
|---|---|---|
| `lecture_compressed.ogg` | Small (~5 MB/hr) | Mono 16kHz Opus audio |
| `lecture_raw_asr.txt` | Medium | Raw Whisper output — messy but complete |
| `lecture_final.md` | Medium | Clean, formatted Markdown — ready to read |
| `lecture_meta.json` | Tiny (~1 KB) | Run metadata & evaluation results |

---

## Error Recovery Scenarios

| Failure | What happens |
|---|---|
| FFmpeg not found | Error message tells you to run `python download_ffmpeg.py` |
| CUDA fails at load | Falls back to CPU automatically |
| CUDA fails mid-transcription | Retries from scratch on CPU |
| Ollama not running | Error message — start Ollama first |
| LLM fails on one chunk | That chunk uses raw ASR text as fallback; rest continue |
| Devanagari in LLM output | Retries, then programmatically strips it |
| Repetition loop in LLM output | Retries, then deduplicates sentences |
| One file fails in batch | Error logged, next file continues |
