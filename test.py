from dotenv import load_dotenv
load_dotenv()
from utils.audio_processor import process_input
from core.transcriber import transcribe_all
# import os


source = "https://youtu.be/vFP1mgZ_LEY"
language = "hinglish"

chunks = process_input(source)
transcript = transcribe_all(chunks, language=language)

print("\n=== Transcript ===\n")
print(transcript)