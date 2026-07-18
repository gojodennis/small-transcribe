import time
import os
from faster_whisper import WhisperModel

def load_whisper_model(model_size="small", device="auto"):
    """
    Initializes and verifies the WhisperModel on GPU or fallback CPU.
    
    Returns:
        WhisperModel: Loaded Whisper model.
        device_name : device on which model would be used 
    """
    if device == "auto":
        try:
            print("Attempting to load Whisper model on CUDA (GPU)...")
            model = WhisperModel(model_size, device="cuda", compute_type="float16")
            
            # Test transcription with 1 second of dummy silence to force lazy-loading of cuBLAS/cuDNN DLLs
            import numpy as np
            dummy_audio = np.zeros(16000, dtype=np.float32)
            # Force consumption of the generator to trigger any DLL loading issues
            list(model.transcribe(dummy_audio)[0])
            
            print(f"Whisper model '{model_size}' initialized and verified on GPU (CUDA).")
            return model , "cuda"
        except Exception as e:
            print(f"CUDA verification failed ({e}). Falling back to CPU...")
            model = WhisperModel(model_size, device="cpu", compute_type="int8")
            print(f"Whisper model '{model_size}' loaded successfully on CPU (int8).")
            return model , "cpu"
    else:
        compute_type = "float16" if device == "cuda" else "int8"
        model = WhisperModel(model_size, device=device, compute_type=compute_type)
        print(f"Whisper model '{model_size}' loaded on {device} ({compute_type}).")
        return model, device

HINGLISH_INITIAL_PROMPT = (
    "Yeh ek Hinglish spiritual discourse hai jismein Hindi aur English dono "
    "bhashaaon ka istemal hota hai. Speaker Sanskrit shlokas ka paath karta hai "
    "aur phir Hindi mein unka vyakhyan karta hai, beech mein English words bhi "
    "use karta hai. Transcription Romanized Hindi mein honi chahiye.\n\n"
    "Common terms: Ashtavakra, Janaka, Brahman, Atma, Paramatma, Moksha, "
    "Mukti, Samsara, Vairagya, Gyan, Dhyan, Samadhi, Sutra, Geeta, Sahita, "
    "Veda, Upanishad, Sloka, Dharma, Karma, Bhakti, Yoga, Sannyas, "
    "Ashram, Varna, Pandit, Shastra, Krishna, Buddha, Mahavir, Ramakrishna, "
    "Vivekananda, Patanjali, Lao Tzu, Zarathustra, Jesus, "
    "Osho, Rajneesh, Jabalpur.\n\n"
    "Romanized Hindi: hai, hain, mein, ka, ki, ke, ko, se, par, aur, "
    "yeh, woh, kya, kaise, kyunki, lekin, phir, toh, bhi, nahi, "
    "hota, hoti, karta, karti, karna, sunna, samajhna, dekhna."
)

def transcribe_audio(
    audio_path, 
    model_size="small", 
    device="auto", 
    model=None, 
    language="hi", 
    initial_prompt=HINGLISH_INITIAL_PROMPT, 
    condition_on_previous_text=True
):
    """
    Transcribes a compressed audio file using faster-whisper with Silero VAD filtering.
    
    Parameters:
        audio_path (str): Path to the audio file.
        model_size (str): Whisper model size ("tiny", "base", "small", "medium", "large-v3").
        device (str): "cuda", "cpu", or "auto".
        model (WhisperModel): Optional pre-loaded WhisperModel instance.
        language (str): Whisper language hint (default: "hi").
        initial_prompt (str): Whisper style and vocabulary prompt.
        condition_on_previous_text (bool): Coherence setting.
        
    Returns:
        dict: Transcription results containing full text, raw segments, info, and elapsed time.
    """
    if not os.path.exists(audio_path):
        raise FileNotFoundError(f"Audio file not found: {audio_path}")
        
    start_time = time.time()
    
    if model is None:
        loaded_model, actual_device = load_whisper_model(model_size, device)
    else:
        loaded_model = model
        actual_device = device if device != "auto" else getattr(loaded_model, "device", "cpu")

    assert loaded_model is not None, "Whisper model failed to load"

    print(f"Transcribing {os.path.basename(audio_path)} using Whisper on {actual_device} (lang={language})...")
    
    try:
        segments, info = loaded_model.transcribe(
            audio_path,
            beam_size=5,
            language=language,
            initial_prompt=initial_prompt,
            condition_on_previous_text=condition_on_previous_text,
            vad_filter=True, # Uses Silero VAD under the hood
            vad_parameters=dict(min_speech_duration_ms=250)
        )

        # Consume segments generator
        raw_segments = []
        text_pieces = []
        for segment in segments:
            segment_dict = {
                "start": segment.start,
                "end": segment.end,
                "text": segment.text.strip()
            }
            raw_segments.append(segment_dict)
            text_pieces.append(segment.text.strip())
    except Exception as e:
        if actual_device == "cuda" and device == "auto":
            print(f"\nCUDA transcription failed mid-run ({e}). Retrying on CPU...")
            loaded_model = WhisperModel(model_size, device="cpu", compute_type="int8")
            actual_device = "cpu"
            print(f"Whisper model '{model_size}' loaded successfully on CPU (int8).")

            segments, info = loaded_model.transcribe(
                audio_path,
                beam_size=5,
                language=language,
                initial_prompt=initial_prompt,
                condition_on_previous_text=condition_on_previous_text,
                vad_filter=True,
                vad_parameters=dict(min_speech_duration_ms=250)
            )
            raw_segments = []
            text_pieces = []
            for segment in segments:
                segment_dict = {
                    "start": segment.start,
                    "end": segment.end,
                    "text": segment.text.strip()
                }
                raw_segments.append(segment_dict)
                text_pieces.append(segment.text.strip())
        else:
            raise e
        
    full_text = " ".join(text_pieces)
    elapsed = time.time() - start_time
    
    print(f"ASR Transcription complete in {elapsed:.2f}s on {actual_device}.")
    
    return {
        "text": full_text,
        "segments": raw_segments,
        "language": info.language,
        "language_probability": info.language_probability,
        "duration": info.duration,
        "transcription_time_seconds": elapsed,
        "device_used": actual_device
    }

