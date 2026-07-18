import os
import time
import json
from src.compressor import compress_audio
from src.transcriber import transcribe_audio, load_whisper_model
from src.post_processor import post_process_transcript
from src.evaluator import print_evaluation_report

def run_transcription_pipeline(
    input_path, 
    output_dir=None, 
    whisper_model="small", 
    llm_model="llama3.2:3b", 
    language="hi",
    run_eval=False
):
    """
    Runs the complete transcription pipeline.
    
    Parameters:
        input_path (str): Path to the input audio file.
        output_dir (str): Folder where results will be stored.
        whisper_model (str): Whisper model size (default: "small").
        llm_model (str): Ollama LLM model name (default: "llama3.2:3b").
        language (str): Whisper language hint (default: "hi").
        run_eval (bool): If True, also transcribes the original file to compute WER.
    """
    if not os.path.exists(input_path):
        raise FileNotFoundError(f"Input audio file not found: {input_path}")
        
    start_time = time.time()
    
    # Setup output directory
    if output_dir is None:
        project_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
        output_dir = os.path.join(project_root, "output")
    os.makedirs(output_dir, exist_ok=True)
    
    base_name = os.path.splitext(os.path.basename(input_path))[0]
    
    # Define file paths for output
    compressed_path = os.path.join(output_dir, f"{base_name}_compressed.ogg")
    raw_output_path = os.path.join(output_dir, f"{base_name}_raw_asr.txt")
    final_output_path = os.path.join(output_dir, f"{base_name}_final.md")
    meta_output_path = os.path.join(output_dir, f"{base_name}_meta.json")
    
    print("\n" + "="*50)
    print(f"STARTING PIPELINE FOR: {os.path.basename(input_path)}")
    print("="*50)
    
    # Step 1: Compress Audio
    comp_start = time.time()
    comp_stats = compress_audio(input_path, output_path=compressed_path)
    comp_time = time.time() - comp_start
    
    # Unload LLM model from Ollama to free GPU VRAM for Whisper ASR
    try:
        import subprocess
        print(f"Unloading LLM model '{llm_model}' from Ollama to free VRAM for Whisper...")
        subprocess.run(["ollama", "stop", llm_model], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, check=False)
    except Exception as e:
        print(f"Warning: Could not unload Ollama model: {e}")
        
    # Load Whisper Model once
    whisper_model_instance,device = load_whisper_model(model_size=whisper_model, device="auto")

    # Step 2: Transcribe Compressed Audio (ASR)
    asr_start = time.time()
    asr_comp_results = transcribe_audio(
        compressed_path, 
        model_size=whisper_model, 
        model=whisper_model_instance,
        language=language,
        device = device
    )
    asr_time = time.time() - asr_start
    
    # Write raw ASR output
    with open(raw_output_path, "w", encoding="utf-8") as f:
        f.write(asr_comp_results["text"])
    print(f"Saved raw ASR output to: {os.path.basename(raw_output_path)}")
    
    # Step 3: Optional Evaluation ASR Run (done immediately to reuse the loaded Whisper model)
    asr_orig_results = None
    if run_eval:
        print("\nRunning baseline ASR on original uncompressed file...")
        asr_orig_start = time.time()
        asr_orig_results = transcribe_audio(
            input_path,
            model_size=whisper_model,
            model=whisper_model_instance,
            language=language,
            device=device
        )
        print("Baseline ASR complete.")
        
        # Save baseline raw ASR output
        orig_raw_output_path = os.path.join(output_dir, f"{base_name}_original_raw_asr.txt")
        with open(orig_raw_output_path, "w", encoding="utf-8") as f:
            f.write(asr_orig_results["text"])
        print(f"Saved original raw ASR output to: {os.path.basename(orig_raw_output_path)}")
        
    # Unload Whisper model and free VRAM/RAM immediately before running Ollama
    print("Unloading Whisper model to free memory resources...")
    whisper_model_instance = None
    import gc
    gc.collect()
    
    # Step 4: LLM Post-processing (Llama 3.2 3B via Ollama)
    llm_start = time.time()
    llm_results = post_process_transcript(asr_comp_results["segments"], model_name=llm_model)
    llm_time = time.time() - llm_start
    
    # Write final Markdown output
    markdown_output = (
        f"# Transcript: {base_name}\n\n"
        f"**File Info**:\n"
        f"- Original File: `{os.path.basename(input_path)}` ({comp_stats['original_size_mb']:.2f} MB)\n"
        f"- Compressed File: `{os.path.basename(compressed_path)}` ({comp_stats['compressed_size_mb']:.2f} MB)\n"
        f"- Audio Duration: {asr_comp_results['duration']:.1f} seconds (~{asr_comp_results['duration']/60:.1f} mins)\n"
        f"- Whisper Model: `{whisper_model}`\n"
        f"- Whisper Language: `{language}`\n"
        f"- LLM Model: `{llm_model}`\n\n"
        f"## Corrected Transcript\n\n"
        f"{llm_results['text']}\n"
    )
    with open(final_output_path, "w", encoding="utf-8") as f:
        f.write(markdown_output)
    print(f"Saved final polished transcript to: {os.path.basename(final_output_path)}")
    
    total_time = time.time() - start_time
    
    pipeline_stats = {
        "whisper_model": whisper_model,
        "llm_model": llm_model,
        "compression_time": comp_time,
        "asr_time": asr_time,
        "llm_time": llm_time,
        "total_time": total_time
    }
    
    # Print evaluation report
    eval_results = None
    if run_eval and asr_orig_results is not None:
        eval_results = print_evaluation_report(
            orig_file=input_path,
            comp_file=compressed_path,
            orig_stats=asr_orig_results,
            comp_stats=asr_comp_results,
            pipeline_stats=pipeline_stats
        )
        
    # Compile metadata
    meta = {
        "file_name": os.path.basename(input_path),
        "duration_seconds": asr_comp_results["duration"],
        "original_size_mb": comp_stats["original_size_mb"],
        "compressed_size_mb": comp_stats["compressed_size_mb"],
        "size_reduction_ratio": comp_stats["compression_ratio"],
        "whisper_model": whisper_model,
        "whisper_language": language,
        "whisper_device": asr_comp_results["device_used"],
        "llm_model": llm_model,
        "timings": {
            "compression_seconds": comp_time,
            "asr_seconds": asr_time,
            "llm_seconds": llm_time,
            "total_seconds": total_time
        },
        "evaluation": eval_results
    }
    
    with open(meta_output_path, "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=4)
        
    print(f"Saved run metadata to: {os.path.basename(meta_output_path)}")
    print(f"Pipeline finished successfully in {total_time:.2f} seconds.")
    print("="*50 + "\n")
    
    return meta
