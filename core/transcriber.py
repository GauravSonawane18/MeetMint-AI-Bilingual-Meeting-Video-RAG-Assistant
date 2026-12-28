import re
import torch
import whisper
import os
from groq import Groq
from langchain_groq import ChatGroq
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from pydub import AudioSegment

WHISPER_MODEL = os.getenv("WHISPER_MODEL", "small")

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