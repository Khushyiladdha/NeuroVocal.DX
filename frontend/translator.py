import pyttsx3
import soundfile as sf
import numpy as np
from transformers import pipeline

# Load once at module level
_asr = pipeline("automatic-speech-recognition", model="openai/whisper-tiny")
_tts = pyttsx3.init()
_tts.setProperty("rate", 150)

def speech_to_text(audio_path: str) -> str:
    result = _asr(audio_path)
    return result["text"].strip()

def text_to_speech(text: str):
    _tts.say(text)
    _tts.runAndWait()

def translate_audio(audio_path: str) -> str:
    """STT → TTS. Returns the transcribed text."""
    text = speech_to_text(audio_path)
    if text:
        text_to_speech(text)
    return text