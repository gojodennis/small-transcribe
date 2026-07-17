import argparse
import os
import sys
import glob

# Windows DLL loading helper for CUDA packages
if sys.platform == "win32":
    added = False
    for path in sys.path:
        if "site-packages" in path:
            nvidia_dir = os.path.join(path, "nvidia")
            if os.path.isdir(nvidia_dir):
                # Search for directories that contain DLLs in the nvidia package
                for root, dirs, files in os.walk(nvidia_dir):
                    if (root.endswith("bin") or root.endswith("lib")) and any(f.endswith(".dll") for f in files):
                        try:
                            os.add_dll_directory(root)
                            # Also prepend to environment PATH just in case
                            os.environ["PATH"] = root + os.pathsep + os.environ["PATH"]
                            added = True
                        except Exception:
                            pass
    if added:
        print("Successfully registered CUDA library paths in Windows DLL search path.")

from src.pipeline import run_transcription_pipeline

# Supported audio extensions
AUDIO_EXTENSIONS = (".mp3", ".wav", ".m4a", ".ogg", ".flac", ".wma", ".aac", ".webm")

def main():
    parser = argparse.ArgumentParser(
        description="High-Efficiency Speech Transcription Pipeline with Audio Compression & LLM Post-Processing."
    )
    parser.add_argument(
        "input",
        help="Path to an audio file OR a folder containing audio files."
    )
    parser.add_argument(
        "--whisper-model", "-w",
        default="medium",
        choices=["tiny", "base", "small", "medium", "large-v3"],
        help="Size of the faster-whisper ASR model (default: medium)."
    )
    parser.add_argument(
        "--llm-model", "-l",
        default="llama3.2:3b",
        help="Name of the Ollama model to use for post-processing (default: llama3.2:3b)."
    )
    parser.add_argument(
        "--language", "-L",
        default="hi",
        help="Whisper language hint (default: hi). Use hi for Hindi/Hinglish."
    )
    parser.add_argument(
        "--output-dir", "-o",
        default=None,
        help="Directory to save output files (default: project_root/output)."
    )
    parser.add_argument(
        "--eval", "-e",
        action="store_true",
        help="Run WER evaluation on the first file (compares uncompressed vs compressed transcription)."
    )
    
    args = parser.parse_args()
    
    # Locate input path
    input_path = os.path.abspath(args.input)
    if not os.path.exists(input_path):
        print(f"Error: Input path does not exist: {args.input}")
        sys.exit(1)
        
    # Check if input is a directory
    if os.path.isdir(input_path):
        print(f"Scanning folder for audio files: {input_path}")
        audio_files = []
        for ext in AUDIO_EXTENSIONS:
            audio_files.extend(glob.glob(os.path.join(input_path, f"*{ext}")))
            audio_files.extend(glob.glob(os.path.join(input_path, f"*{ext.upper()}")))
            
        audio_files = list(set(audio_files)) # deduplicate
        
        if not audio_files:
            print(f"No audio files found in directory with extensions: {', '.join(AUDIO_EXTENSIONS)}")
            sys.exit(0)
            
        print(f"Found {len(audio_files)} audio file(s) to process.")
        
        for idx, file_path in enumerate(audio_files):
            print(f"\n[{idx + 1}/{len(audio_files)}] Processing: {os.path.basename(file_path)}")
            # Only run evaluation on the first file if --eval is set, to save time on subsequent files
            run_eval_this_file = args.eval if idx == 0 else False
            
            try:
                run_transcription_pipeline(
                    input_path=file_path,
                    output_dir=args.output_dir,
                    whisper_model=args.whisper_model,
                    llm_model=args.llm_model,
                    language=args.language,
                    run_eval=run_eval_this_file
                )
            except Exception as e:
                print(f"Error processing {os.path.basename(file_path)}: {e}")
                
    else:
        # Input is a single file
        base_name = os.path.basename(input_path)
        print(f"Processing single file: {base_name}")
        
        # Check if input is a raw text file to be post-processed
        if input_path.lower().endswith(".txt"):
            print(f"Detected plain text file. Running LLM post-processing only...")
            try:
                from src.post_processor import post_process_raw_text
                
                # Determine output directory
                out_dir = args.output_dir
                if out_dir is None:
                    project_root = os.path.dirname(os.path.abspath(__file__))
                    out_dir = os.path.join(project_root, "output")
                os.makedirs(out_dir, exist_ok=True)
                
                # Determine clean output file name
                file_base = os.path.splitext(base_name)[0]
                if file_base.endswith("_raw_asr"):
                    file_base = file_base[:-8]
                elif file_base.endswith("_original_raw_asr"):
                    file_base = file_base[:-17]
                    
                final_output_path = os.path.join(out_dir, f"{file_base}_final.md")
                
                with open(input_path, "r", encoding="utf-8") as f:
                    raw_text = f.read()
                    
                print(f"Loaded {len(raw_text.split())} words from raw text file. Correcting with LLM ({args.llm_model})...")
                result = post_process_raw_text(raw_text, model_name=args.llm_model)
                
                # Write final Markdown output
                markdown_output = (
                    f"# Transcript: {file_base}\n\n"
                    f"**File Info**:\n"
                    f"- Source File: `{base_name}`\n"
                    f"- LLM Model: `{args.llm_model}`\n\n"
                    f"## Corrected Transcript\n\n"
                    f"{result['text']}\n"
                )
                
                with open(final_output_path, "w", encoding="utf-8") as f:
                    f.write(markdown_output)
                print(f"Saved final polished transcript to: {os.path.basename(final_output_path)}")
                print("Post-processing finished successfully.")
                sys.exit(0)
            except Exception as e:
                print(f"Error post-processing file: {e}")
                sys.exit(1)
        else:
            try:
                run_transcription_pipeline(
                    input_path=input_path,
                    output_dir=args.output_dir,
                    whisper_model=args.whisper_model,
                    llm_model=args.llm_model,
                    language=args.language,
                    run_eval=args.eval
                )
            except Exception as e:
                print(f"Error processing file: {e}")
                sys.exit(1)

if __name__ == "__main__":
    main()
