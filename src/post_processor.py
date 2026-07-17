import time
import ollama
from tqdm import tqdm

def contains_devanagari(text):
    """Checks if a string contains any Devanagari characters."""
    return any(0x0900 <= ord(char) <= 0x097F for char in text)

def strip_devanagari_words(text):
    """Strips out any words from the text that contain Devanagari characters."""
    words = text.split()
    clean_words = [w for w in words if not contains_devanagari(w)]
    return " ".join(clean_words)

def is_repetitive(text, threshold=0.45):
    """Checks if a string has a very low unique word ratio, indicating a repetition loop."""
    words = text.lower().split()
    if len(words) < 30:
        return False
    unique_ratio = len(set(words)) / len(words)
    return unique_ratio < threshold

def remove_llm_meta_commentary(text):
    """Filters out lines containing typical LLM introduction, meta-commentary, or note prefixes."""
    lines = text.split("\n")
    cleaned_lines = []
    commentary_prefixes = [
        "note:", "here is the", "here is a", "sure, here", "sure!",
        "transliterated text:", "corrected text:", "romanized hinglish:",
        "here's the", "main transliterator", "aapke liye maine",
        "please transliterate", "this is the", "here is the transliterated"
    ]
    for line in lines:
        l_strip = line.strip().lower()
        # Check if line starts with any commentary prefix
        is_commentary = False
        for prefix in commentary_prefixes:
            if l_strip.startswith(prefix):
                is_commentary = True
                break
        if is_commentary:
            continue
        cleaned_lines.append(line)
    return "\n".join(cleaned_lines).strip()

def chunk_segments_by_words(segments, max_words=200):
    """
    Groups whisper segments into chunks of text, ensuring we don't cut off 
    sentences mid-way.
    
    Parameters:
        segments (list): List of dicts with keys 'text', 'start', 'end'.
        max_words (int): Target word count per chunk.
        
    Returns:
        list: List of dicts containing the chunk index, text, and start/end times.
    """
    chunks = []
    current_chunk_segments = []
    current_word_count = 0
    chunk_index = 0
    
    for seg in segments:
        text = seg["text"]
        words = text.split()
        current_chunk_segments.append(seg)
        current_word_count += len(words)
        
        if current_word_count >= max_words:
            # Create a chunk
            chunk_text = " ".join([s["text"] for s in current_chunk_segments])
            chunks.append({
                "index": chunk_index,
                "text": chunk_text,
                "start": current_chunk_segments[0]["start"],
                "end": current_chunk_segments[-1]["end"]
            })
            chunk_index += 1
            current_chunk_segments = []
            current_word_count = 0
            
    # Add any remaining segments as the final chunk
    if current_chunk_segments:
        chunk_text = " ".join([s["text"] for s in current_chunk_segments])
        chunks.append({
            "index": chunk_index,
            "text": chunk_text,
            "start": current_chunk_segments[0]["start"],
            "end": current_chunk_segments[-1]["end"]
        })
        
    return chunks

def correct_transcript_chunk(chunk_text, previous_context="", model_name="llama3.2:3b", host=None):
    """
    Sends a single chunk of transcription text to local Llama 3.2 3B for correction.
    
    Parameters:
        chunk_text (str): Raw transcription text of the chunk.
        previous_context (str): The last few sentences of the previous chunk for context.
        model_name (str): Local model name in Ollama (default: "llama3.2:3b").
        host (str): Optional custom Ollama host.
        
    Returns:
        str: Corrected and formatted text.
    """
    client = ollama.Client(host=host)
    
    # Sanitise previous context to avoid passing any Devanagari script drift forward
    if previous_context and contains_devanagari(previous_context):
        previous_context = strip_devanagari_words(previous_context)
    
    system_prompt = (
        "You are an expert transcription editor and transliterator specializing in Hinglish (Hindi-English code-switched) spiritual discourses.\n"
        "The input transcript is a mix of Devanagari script (Hindi/Sanskrit) and occasional English words, containing ASR typos, phonetic errors, and weird hallucinations.\n\n"
        "CONTEXT:\n"
        "- This transcript is a commentary on the ASHTAVAKRA GITA by OSHO.\n"
        "- The speaker quotes Sanskrit shlokas from the Ashtavakra Gita and comments on them in Hindi and English.\n\n"
        "YOUR TASKS:\n"
        "1. Transliterate all Devanagari script (Hindi and Sanskrit words) into Romanized Hinglish (Latin/Roman characters).\n"
        "2. Correct obvious ASR phonetic errors and spellings using spiritual and Sanskrit context. For example, correct the Sanskrit shlokas of Ashtavakra Gita to their standard Roman transliteration:\n"
        "   - 'जणक वाज' -> 'Janaka uvacha'\n"
        "   - 'कथं ग्डानं मवाप्नोती कथं मोक्तिर भवीश्यती' -> 'katham gyanam avapnoti, katham muktir bhavishyati'\n"
        "   - 'वैराग्यंज कथं प्राप्तं एत द्रूही मम प्रभु' -> 'vairagyam cha katham praptam, etat bruhi mama prabho'\n"
        "   - 'अस्टवक्र वाज' -> 'Ashtavakra uvacha'\n"
        "   - 'मूप्तिम्मिच्यसीचे तात विषयान विषवत्यज' -> 'muktimmichhasi chet tata, vishayan vishavat tyaja'\n"
        "   - 'क्षमार्जव दया तोष सत्यम् पीवशर्पज' -> 'kshamarjava daya tosha, satyam piyushavad bhaja'\n"
        "   - 'न प्रूत्मि न जलं न अग्नि वायू द्योन' -> 'na prithvi na jalam nagni na vayur dyaur na'\n"
        "   - 'एशाम् शाक्षिनं अत्मानं चीद्रूपं वीती मूक्ते' -> 'esham sakshinam atmanam, chidrupam viddhi muktaye'\n"
        "   - 'यदी देहं प्रूत्त कूत्य चीत्ति वीश्यां यतिष्टसी' -> 'yadi deham prithak kritya, chiti vishramya tishthasi'\n"
        "   - 'अधू नइव सुक्षान्तो बंद मूक्तो भवीश्यसी' -> 'adhunaiva sukhi shanto, bandhamukto bhavishyasi'\n"
        "   - 'न तुम वीत्रादिको वर्णो न श्रमी नाक्षगोचर' -> 'na tvam vipradiko varno, na ashrami nakshagocharah'\n"
        "   - 'असंगोसी लिराकारो वीश्वसाक्षी सुकिवव' -> 'asango\'si nirakaro, vishvasakshi sukhi bhava'\n"
        "   - 'दर्मा दर्मवु सुक्षम् दुख्षम् मान सानी न तेवी भो' -> 'dharmadharmau sukham duhkham, manasani na te vibho'\n"
        "   - 'न कर्तासी न भोक्तासी मुक्ते एवासी सर्वदा' -> 'na kartasi na bhoktasi, mukta evasi sarvada'\n"
        "3. Transliterate commentary parts accurately to conversational Romanized Hindi (Hinglish), e.g., 'हम निकलते' -> 'hum nikalte', 'मनुस जाति' -> 'manushya jaati', 'सास्थरे' -> 'shastra', 'वेद फीके हैं' -> 'Veda pheeke hain', 'उपनिशित' -> 'Upanishad', 'कश्नी' -> 'Krishna', 'सहिनता' -> 'samhita'.\n"
        "4. Clean up and remove weird Whisper hallucinations, foreign scripts (like Chinese, Hebrew, Cyrillic), and nonsense English words/phrases (e.g., 'kilograms' in 'सहिनता का kilograms प्रभाव' -> 'samhita ka koi prabhav').\n"
        "5. Format the output with proper punctuation, sentence capitalization, and paragraph breaks. Do NOT translate Hindi/Sanskrit to English.\n"
        "6. Output ONLY the clean transliterated Romanized Hinglish text. Do not include any notes, introductions, or explanations."
    )
    
    user_content = ""
    if previous_context:
        user_content += f"Context from previous section (for continuity, DO NOT repeat this in output):\n---{previous_context}---\n\n"
        
    user_content += f"Please transliterate and correct the following raw transcript chunk into Romanized Hinglish (Latin script):\n{chunk_text}"
    
    response = client.chat(
        model=model_name,
        messages=[
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_content}
        ],
        options={
            "temperature": 0.2  # Low temperature for strict adherence and accuracy
        }
    )
    
    corrected_text = remove_llm_meta_commentary(response["message"]["content"].strip())
    
    # Validation and Retry logic (for Devanagari script drift or repetitive loops)
    needs_retry = contains_devanagari(corrected_text) or is_repetitive(corrected_text)
    
    if needs_retry:
        if contains_devanagari(corrected_text):
            reason = "Devanagari detected in chunk output"
        else:
            reason = "Repetition loop detected in chunk output"
            
        print(f"\n[Warning] {reason}. Retrying with strict rules...")
        
        # For retrying a repetitive loop, higher temperature helps break it.
        # For Devanagari, strict 0.0 temperature and clear transliteration commands are best.
        temp = 0.5 if is_repetitive(corrected_text) else 0.0
        
        retry_prompt = (
            "You are a strict transliterator converting mixed ASR text to Hinglish.\n"
            "CRITICAL RULES:\n"
            "1. Output ONLY the transliterated Romanized Hinglish text using ONLY Latin/Roman characters (A-Z, a-z).\n"
            "2. Do NOT output any Devanagari script/characters under any circumstances.\n"
            "3. Avoid any repetitive sentences, loops, or notes. Speak naturally.\n"
            "Here is the text to transliterate:\n"
            f"{chunk_text}"
        )
        try:
            response = client.chat(
                model=model_name,
                messages=[
                    {"role": "user", "content": retry_prompt}
                ],
                options={
                    "temperature": temp
                }
            )
            retry_text = remove_llm_meta_commentary(response["message"]["content"].strip())
            # If the retry is better, adopt it
            if not contains_devanagari(retry_text) and not is_repetitive(retry_text):
                corrected_text = retry_text
            elif len(retry_text.split()) > 5:
                # If retry is at least not empty, use it as fallback
                corrected_text = retry_text
        except Exception as e:
            print(f"[Warning] Retry request failed: {e}")
            
        # Hard guardrail: programmatically strip out remaining Devanagari words to guarantee Latin script
        if contains_devanagari(corrected_text):
            print(f"[Warning] Devanagari still present after retry. Programmatically sanitizing output.")
            corrected_text = strip_devanagari_words(corrected_text)
            
        # Hard guardrail for repetition: if still repetitive, keep unique sentences in order
        if is_repetitive(corrected_text):
            print(f"[Warning] Repetition loop still present after retry. Deduping text.")
            sentences = corrected_text.split(". ")
            seen = set()
            deduped = []
            for s in sentences:
                s_clean = s.strip().lower()
                if s_clean not in seen:
                    seen.add(s_clean)
                    deduped.append(s.strip())
            corrected_text = ". ".join(deduped)
            if not corrected_text.endswith("."):
                corrected_text += "."
            
    return remove_llm_meta_commentary(corrected_text)

def post_process_transcript(segments, model_name="llama3.2:3b", host=None):
    """
    Iterates through all segments, chunks them, corrects each chunk using Ollama, 
    and stitches them together.
    
    Returns:
        dict: Corrected text, list of corrected chunks, and elapsed processing time.
    """
    start_time = time.time()
    
    # Chunk raw transcript segments
    chunks = chunk_segments_by_words(segments, max_words=200)
    print(f"Split transcript into {len(chunks)} chunks for LLM post-processing.")
    
    corrected_chunks = []
    previous_context = ""
    
    for i, chunk in enumerate(tqdm(chunks, desc="LLM Post-Processing Chunks")):
        raw_text = chunk["text"]
        
        try:
            corrected_text = correct_transcript_chunk(
                raw_text, 
                previous_context=previous_context, 
                model_name=model_name, 
                host=host
            )
        except Exception as e:
            print(f"\nWarning: Ollama LLM correction failed on chunk {i} due to: {e}. Using raw ASR text.")
            corrected_text = raw_text
            
        corrected_chunks.append({
            "index": i,
            "raw_text": raw_text,
            "corrected_text": corrected_text,
            "start": chunk["start"],
            "end": chunk["end"]
        })
        
        # Save last 40 words of this corrected chunk as context for the next chunk
        words = corrected_text.split()
        previous_context = " ".join(words[-40:]) if len(words) > 40 else corrected_text
        
    full_corrected_text = "\n\n".join([c["corrected_text"] for c in corrected_chunks])
    elapsed = time.time() - start_time
    
    print(f"LLM post-processing completed in {elapsed:.2f}s.")
    
    return {
        "text": full_corrected_text,
        "chunks": corrected_chunks,
        "llm_time_seconds": elapsed
    }

def post_process_raw_text(raw_text, model_name="llama3.2:3b", host=None, max_words=200):
    """
    Convenience function to post-process a raw string of text (e.g., from a file)
    by breaking it into chunks and passing it through the LLM corrector.
    """
    words = raw_text.split()
    segments = []
    
    # Break words into chunks and make mock segments
    for i in range(0, len(words), max_words):
        chunk_words = words[i:i + max_words]
        chunk_text = " ".join(chunk_words)
        segments.append({
            "text": chunk_text,
            "start": 0.0,
            "end": 0.0
        })
        
    return post_process_transcript(segments, model_name=model_name, host=host)

