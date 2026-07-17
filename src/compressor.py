import os
import subprocess
import shutil
import time

def get_ffmpeg_path():
    """
    Locates the ffmpeg executable. Checks local bin/ directory first, 
    then falls back to system PATH.
    """
    # Check project bin folder
    current_dir = os.path.dirname(os.path.abspath(__file__))
    project_root = os.path.dirname(current_dir)
    local_ffmpeg = os.path.join(project_root, "bin", "ffmpeg.exe")
    if os.path.isfile(local_ffmpeg):
        return local_ffmpeg
    
    # Fallback to system PATH
    system_ffmpeg = shutil.which("ffmpeg")
    if system_ffmpeg:
        return system_ffmpeg
    
    raise FileNotFoundError("ffmpeg executable not found locally in bin/ or in system PATH. Run download_ffmpeg.py first.")

def get_ffprobe_path():
    """
    Locates the ffprobe executable. Checks local bin/ directory first, 
    then falls back to system PATH.
    """
    # Check project bin folder
    current_dir = os.path.dirname(os.path.abspath(__file__))
    project_root = os.path.dirname(current_dir)
    local_ffprobe = os.path.join(project_root, "bin", "ffprobe.exe")
    if os.path.isfile(local_ffprobe):
        return local_ffprobe
    
    # Fallback to system PATH
    system_ffprobe = shutil.which("ffprobe")
    if system_ffprobe:
        return system_ffprobe
    
    raise FileNotFoundError("ffprobe executable not found locally in bin/ or in system PATH. Run download_ffmpeg.py first.")

def get_audio_duration(file_path):
    """
    Gets the duration of the audio file in seconds using ffprobe.
    """
    ffprobe_bin = get_ffprobe_path()
    cmd = [
        ffprobe_bin,
        "-v", "error",
        "-show_entries", "format=duration",
        "-of", "default=noprint_wrappers=1:nokey=1",
        file_path
    ]
    try:
        result = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, check=True)
        return float(result.stdout.strip())
    except Exception as e:
        print(f"Warning: Could not determine duration using ffprobe: {e}")
        return None

def compress_audio(input_path, output_path=None, sample_rate=16000, bitrate="24k"):
    """
    Compresses an audio file to Mono Opus (.ogg) at a target sample rate and bitrate.
    
    Parameters:
        input_path (str): Path to input audio file.
        output_path (str): Optional path to output compressed file. If None, it will save
                          in the same folder with .ogg extension.
        sample_rate (int): Resampling frequency in Hz (default: 16000).
        bitrate (str): Bitrate for Opus codec (default: "24k").
        
    Returns:
        dict: Dict containing metrics (original size, compressed size, duration, compression ratio, elapsed time).
    """
    if not os.path.exists(input_path):
        raise FileNotFoundError(f"Input file not found: {input_path}")
        
    if output_path is None:
        base, _ = os.path.splitext(input_path)
        output_path = base + "_compressed.ogg"
        
    ffmpeg_bin = get_ffmpeg_path()
    
    # FFmpeg command: downsample to 16kHz, 1 channel (mono), encode to libopus at 24kbps
    cmd = [
        ffmpeg_bin,
        "-y",               # Overwrite output file if exists
        "-i", input_path,   # Input file
        "-ar", str(sample_rate),
        "-ac", "1",         # Mono channel
        "-c:a", "libopus",  # Opus audio codec
        "-b:a", bitrate,    # Bitrate
        output_path
    ]
    
    print(f"Compressing: {os.path.basename(input_path)} -> {os.path.basename(output_path)}")
    start_time = time.time()
    
    # Run the compression command
    process = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
    
    if process.returncode != 0:
        raise RuntimeError(f"FFmpeg compression failed. Error:\n{process.stderr}")
        
    elapsed = time.time() - start_time
    
    # Calculate sizes
    orig_size = os.path.getsize(input_path)
    comp_size = os.path.getsize(output_path)
    ratio = 1 - (comp_size / orig_size)
    duration = get_audio_duration(input_path)
    
    stats = {
        "input_path": input_path,
        "output_path": output_path,
        "original_size_mb": orig_size / (1024 * 1024),
        "compressed_size_mb": comp_size / (1024 * 1024),
        "compression_ratio": ratio,
        "duration_seconds": duration,
        "compression_time_seconds": elapsed
    }
    
    print(f"Done. Compressed size: {stats['compressed_size_mb']:.2f} MB "
          f"(Orig: {stats['original_size_mb']:.2f} MB, Ratio: {ratio:.1%}, Time: {elapsed:.2f}s)")
          
    return stats
