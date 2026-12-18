from utils.audio_processor import process_input
from core.transcriber import transcribe_all

source = "https://youtu.be/HdafI0t3sEY"

chunks = process_input(source)

print(transcribe_all(chunks))