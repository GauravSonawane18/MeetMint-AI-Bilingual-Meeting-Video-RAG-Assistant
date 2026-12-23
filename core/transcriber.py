import re
import requests
import torch
import whisper
import os
from groq import Groq
from langchain_groq import ChatGroq
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from pydub import AudioSegment

# Sarvam's sync STT-translate API rejects audio longer than 30s.
# We slice each chunk into 25s pieces (with a 5s safety margin) before sending.
SARVAM_PIECE_SECONDS = 25

WHISPER_MODEL = os.getenv("WHISPER_MODEL", "small")


SARVAM_API_KEY = os.getenv("SARVAM_API_KEY")
SARVAM_STT_TRANSLATE_URL = os.getenv("SARVAM_STT_URL", "https://api.sarvam.ai/speech-to-text")
SARVAM_MODEL = os.getenv("SARVAM_STT_MODEL", "saaras:v4")

_model = None  # Global variable to hold the Whisper model instance

def load_model():
    global _model
    if _model is None:
        print(f"Loading Whisper model: {WHISPER_MODEL}...")
        _model = whisper.load_model(WHISPER_MODEL)
        print("Whisper model loaded successfully.")

    return _model


def transcribe_chunk_whisper(chunk_path: str) -> str:
    model = load_model() 
    result = model.transcribe(chunk_path, task="translate", fp16=torch.cuda.is_available())
    
    return result["text"]



def _send_to_sarvam(piece_path: str) -> str:
    """Send one ≤30s WAV file to Sarvam and return the English transcript."""
    headers = {"api-subscription-key": SARVAM_API_KEY}

    with open(piece_path, "rb") as f:
        files = {"file": (os.path.basename(piece_path), f, "audio/wav")}
        data = {"model": SARVAM_MODEL, "mode": "translate", "with_diarization": "false"}
        response = requests.post(
            SARVAM_STT_TRANSLATE_URL,
            headers=headers,
            files=files,
            data=data,
            timeout=120,
        )

    if not response.ok:
        print(f"\n❌ Sarvam returned {response.status_code}")
        print(f"Response body: {response.text}\n")
        response.raise_for_status()

    return response.json().get("transcript", "")


def transcribe_chunk_sarvam(chunk_path: str) -> str:
    if not SARVAM_API_KEY:
        raise RuntimeError("SARVAM_API_KEY is not set in environment / .env file. Please set it in your environment variables.")

    audio = AudioSegment.from_wav(chunk_path)
    piece_ms = SARVAM_PIECE_SECONDS * 1000

    full_text = ""
    total_pieces = (len(audio) + piece_ms - 1) // piece_ms

    for i, start in enumerate(range(0, len(audio), piece_ms)):
        piece = audio[start: start + piece_ms]
        piece_path = f"{chunk_path}_sv_{i}.wav"
        piece.export(piece_path, format="wav")

        try:
            print(f"  → Sarvam piece {i + 1}/{total_pieces} ...")
            full_text += _send_to_sarvam(piece_path) + " "
        finally:
            if os.path.exists(piece_path):
                os.remove(piece_path)

    return full_text.strip()




def _to_roman_hinglish(text: str, api_key: str) -> str:
    """Transliterate any Devanagari script in text into Romanized Hinglish without translating."""
    if not re.search(r"[\u0900-\u097F]", text):
        return text

    llm = ChatGroq(
        model=os.getenv("GROQ_MODEL", "openai/gpt-oss-120b"),
        api_key=api_key,
        temperature=0.1,
        max_retries=6,
        reasoning_effort="low",
    )
    prompt = ChatPromptTemplate.from_messages([
        (
            "system",
            "Transliterate the following transcript into natural Romanized Hinglish using only the English/Latin alphabet. "
            "Keep all English words as-is and write all Hindi words phonetically in Roman script (e.g., 'वो कौनसी किताब है' -> 'wo kaunsi kitaab hai'). "
            "Do NOT translate Hindi into English, and do NOT add or omit any content. Return only the transliterated text.",
        ),
        ("human", "{text}"),
    ])
    chain = prompt | llm | StrOutputParser()

    # Process in ~1500-char segments so reasoning models don't exhaust output tokens on long chunks
    words = text.split()
    segments, current = [], []
    current_len = 0
    for w in words:
        if current_len + len(w) + 1 > 1500 and current:
            segments.append(" ".join(current))
            current, current_len = [w], len(w)
        else:
            current.append(w)
            current_len += len(w) + 1
    if current:
        segments.append(" ".join(current))

    out_segments = []
    for seg in segments:
        res = chain.invoke({"text": seg}).strip()
        out_segments.append(res if res else seg)

    return " ".join(out_segments).strip()


def transcribe_chunk_groq(chunk_path: str) -> str:
    """Transcribe a Hinglish/Hindi audio chunk in Romanized Hinglish using Groq Whisper."""
    api_key = os.getenv("GROQ_API_KEY")
    if not api_key:
        raise RuntimeError("GROQ_API_KEY is not set in environment / .env file.")

    # Convert to 16kHz mono MP3 so any 10-min chunk stays well under Groq's 25 MB limit
    audio = AudioSegment.from_wav(chunk_path).set_channels(1).set_frame_rate(16000)
    tmp_mp3 = f"{chunk_path}_groq.mp3"
    audio.export(tmp_mp3, format="mp3", bitrate="64k")

    try:
        client = Groq(api_key=api_key)
        with open(tmp_mp3, "rb") as f:
            transcript = client.audio.transcriptions.create(
                model=os.getenv("GROQ_WHISPER_MODEL", "whisper-large-v3"),
                file=(os.path.basename(tmp_mp3), f.read()),
                response_format="text",
            )
        return _to_roman_hinglish(str(transcript).strip(), api_key)
    finally:
        if os.path.exists(tmp_mp3):
            os.remove(tmp_mp3)


def transcribe_chunk(chunk_path: str, language: str = "english") -> str:
    """
    Route one chunk to local whisper or Groq whisper depending on the language choice.
    - english -> whisper (local model).
    - hinglish -> Groq whisper-large-v3 (translate to english while transcribing).
    """
    if language.lower() == "hinglish":
        return transcribe_chunk_groq(chunk_path)
    return transcribe_chunk_whisper(chunk_path)



def transcribe_all(chunks: list, language: str = "english", progress_callback=None) -> str:

    full_transcript = ""

    engine = "Groq Whisper" if language.lower() == "hinglish" else "Whisper"
    print(f"Using {engine} for transcription.")

    total = len(chunks)
    if progress_callback:
        progress_callback(0, total)

    for i, chunk in enumerate(chunks):
        print(f"Transcribing chunk {i + 1} / {total}...")
        text = transcribe_chunk(chunk, language=language)
        full_transcript += text + " "
        if progress_callback:
            progress_callback(i + 1, total)

    print("Transcription completed.")

    return full_transcript.strip()