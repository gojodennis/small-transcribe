import re
import unicodedata
import os
import jiwer

def normalize_text(text):
    """
    Standard text normalization for speech evaluation.
    Lowercases, strips diacritics, removes punctuation, and normalizes whitespaces.
    """
    if not text:
        return ""
    # Decompose unicode characters (e.g. 'ā' -> 'a' + combining macron)
    text = unicodedata.normalize('NFKD', text)
    # Remove combining diacritic marks
    text = "".join([c for c in text if not unicodedata.combining(c)])
    
    text = text.lower()
    text = re.sub(r"[^\w\s]", "", text)  # Remove punctuation
    text = re.sub(r"\s+", " ", text)     # Normalize spaces
    return text.strip()

def calculate_wer_cer(reference, hypothesis):
    """
    Calculates Word Error Rate (WER) and Character Error Rate (CER)
    between a reference transcript and a hypothesis transcript.
    """
    ref_norm = normalize_text(reference)
    hyp_norm = normalize_text(hypothesis)
    
    # Handle edge cases
    if not ref_norm and not hyp_norm:
        return {"wer": 0.0, "cer": 0.0}
    if not ref_norm:
        return {"wer": 1.0, "cer": 1.0}
        
    wer_val = jiwer.wer(ref_norm, hyp_norm)
    cer_val = jiwer.cer(ref_norm, hyp_norm)
    
    return {
        "wer": wer_val,
        "cer": cer_val,
        "wer_percent": wer_val * 100,
        "cer_percent": cer_val * 100
    }

def print_evaluation_report(orig_file, comp_file, orig_stats, comp_stats, pipeline_stats):
    """
    Prints a formatted evaluation report summarizing compression ratio, 
    latency breakdown, and transcription accuracy.
    """
    orig_size = os.path.getsize(orig_file) / (1024 * 1024)
    comp_size = os.path.getsize(comp_file) / (1024 * 1024)
    reduction = 1 - (comp_size / orig_size)
    
    # Calculate ASR accuracy
    accuracy_metrics = calculate_wer_cer(orig_stats["text"], comp_stats["text"])
    
    report = f"""
======================================================================
                    TRANSCRIPTION PIPELINE EVALUATION REPORT
======================================================================
FILE SIZE METRICS:
  - Original Audio Size     : {orig_size:.2f} MB ({os.path.basename(orig_file)})
  - Compressed Audio Size   : {comp_size:.2f} MB ({os.path.basename(comp_file)})
  - File Size Reduction     : {reduction:.1%} (Target: >= 50%)
  - Status                  : {"PASS" if reduction >= 0.50 else "FAIL"}

ACCURACY METRICS (Original vs. Compressed Audio ASR):
  - Word Error Rate (WER)   : {accuracy_metrics['wer_percent']:.2f}% (Target delta: <= 1.0%)
  - Character Error Rate(CER): {accuracy_metrics['cer_percent']:.2f}%
  - Status                  : {"PASS" if accuracy_metrics['wer_percent'] <= 1.0 else "WARNING (Quality Delta > 1%)"}

LATENCY BREAKDOWN:
  - Compression Time        : {pipeline_stats.get('compression_time', 0.0):.2f}s
  - ASR Transcription Time  : {pipeline_stats.get('asr_time', 0.0):.2f}s
  - LLM Post-Processing Time: {pipeline_stats.get('llm_time', 0.0):.2f}s
  - Total End-to-End Time   : {pipeline_stats.get('total_time', 0.0):.2f}s
  - Target Met (< 30 mins)  : {"YES" if pipeline_stats.get('total_time', 0.0) < 1800 else "NO"}

SYSTEM INFO:
  - Whisper Model Used      : {pipeline_stats.get('whisper_model', 'N/A')}
  - Whisper Device Used     : {comp_stats.get('device_used', 'N/A')}
  - LLM Model Used          : {pipeline_stats.get('llm_model', 'N/A')}
======================================================================
"""
    print(report)
    return {
        "size_reduction": reduction,
        "wer": accuracy_metrics["wer"],
        "cer": accuracy_metrics["cer"],
        "total_time": pipeline_stats.get("total_time", 0.0)
    }
