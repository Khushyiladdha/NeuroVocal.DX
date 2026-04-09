"""
speech_clarifier.py
Place in: neurovocal/backend/speech_clarifier.py

Two fixes applied:
1. Pre-resamples audio to 16kHz mono before Whisper (fixes hallucinations)
2. EdgeTTS runs in a thread pool (fixes Windows asyncio event loop conflict)
"""

import os
import math
import tempfile
import numpy as np
import soundfile as sf
import torch

TTS_BACKEND        = os.getenv("TTS_BACKEND", "edge")
WHISPER_MODEL_SIZE = os.getenv("WHISPER_MODEL_SIZE", "base")
EDGE_TTS_VOICE     = "en-US-GuyNeural"

KNOWN_HALLUCINATIONS = {
    "i want a glass of water please",
    "i want a glass of water",
    "thank you for watching",
    "thank you for watching.",
    "thank you.",
    "thank you",
    "please subscribe",
    "please subscribe.",
    "subtitles by the amara.org community",
    "amara.org",
    "you",
    "the",
    "a",
    ".",
    "..",
    "...",
    "",
}


def _is_hallucination(text: str) -> bool:
    return text.strip().lower().rstrip(".,!?") in KNOWN_HALLUCINATIONS


def _audio_quality_check(audio_path: str) -> dict:
    try:
        data, sr = sf.read(audio_path)
        if data.ndim > 1:
            data = data[:, 0]
        duration = len(data) / sr
        rms      = float(np.sqrt(np.mean(data ** 2)))
        rms_db   = float(20 * np.log10(rms + 1e-9))

        if duration < 0.3:
            return {"ok": False, "reason": f"Recording too short ({duration:.1f}s). Need at least 1 second.", "duration": duration}
        if rms_db < -60:
            return {"ok": False, "reason": "Audio is silent or near-silent. Check your microphone.", "duration": duration}

        return {"ok": True, "reason": None, "duration": duration, "rms_db": rms_db}
    except Exception as e:
        return {"ok": False, "reason": f"Cannot read audio file: {e}", "duration": 0}


def _load_and_resample(audio_path: str, target_sr: int = 16000) -> np.ndarray:
    """
    Load audio and resample to 16kHz mono.
    Passing a numpy array to Whisper bypasses its internal resampler
    which causes hallucinations on 44.1kHz/stereo files.
    """
    from scipy.signal import resample_poly

    data, sr = sf.read(audio_path)

    if data.ndim > 1:
        data = data.mean(axis=1)

    if sr != target_sr:
        gcd  = math.gcd(int(sr), target_sr)
        up   = target_sr // gcd
        down = int(sr)   // gcd
        data = resample_poly(data, up, down)

    max_amp = np.abs(data).max()
    if max_amp > 0:
        data = data / max_amp * 0.95

    return data.astype(np.float32)


# ── ASR ──────────────────────────────────────────────────────────────────────

class DysarthricASR:
    def __init__(self, model_size: str = WHISPER_MODEL_SIZE):
        import whisper
        print(f"[ASR] Loading Whisper {model_size}...")
        self.model      = whisper.load_model(model_size)
        self.model_size = model_size
        print(f"[ASR] Whisper {model_size} ready.")

    def transcribe(self, audio_path: str) -> dict:
        check = _audio_quality_check(audio_path)
        if not check["ok"]:
            return {
                "text": "", "segments": [], "language": "en",
                "low_confidence": True, "avg_logprob": -2.0,
                "hallucinated": False, "error": check["reason"],
            }

        try:
            audio_array = _load_and_resample(audio_path, target_sr=16000)
        except Exception as e:
            return {
                "text": "", "segments": [], "language": "en",
                "low_confidence": True, "avg_logprob": -2.0,
                "hallucinated": False,
                "error": f"Audio preprocessing failed: {e}",
            }

        result = self.model.transcribe(
            audio_array,
            language="en",
            task="transcribe",
            fp16=torch.cuda.is_available(),
            condition_on_previous_text=False,
            temperature=0.0,
            best_of=1,
            beam_size=5,
            no_speech_threshold=0.3,
            logprob_threshold=-1.5,
            compression_ratio_threshold=1.8,
            word_timestamps=True,
        )

        text     = result.get("text", "").strip()
        segments = result.get("segments", [])
        avg_logprob = (
            float(np.mean([s.get("avg_logprob", -2.0) for s in segments]))
            if segments else -2.0
        )

        hallucinated = _is_hallucination(text)

        return {
            "text":           "" if hallucinated else text,
            "segments":       segments,
            "language":       result.get("language", "en"),
            "low_confidence": avg_logprob < -0.7 or hallucinated,
            "avg_logprob":    round(avg_logprob, 3),
            "hallucinated":   hallucinated,
            "error": (
                "Whisper could not transcribe this recording clearly. "
                "Please type your message manually in the correction box below."
            ) if hallucinated else None,
        }


# ── TTS ──────────────────────────────────────────────────────────────────────

class EdgeTTSClarifier:
    def __init__(self, voice: str = EDGE_TTS_VOICE):
        self.voice = voice

    def synthesize(self, text: str, output_path: str) -> str:
        """
        Windows-safe TTS synthesis.
        Runs in a separate thread with its own event loop to avoid
        conflicting with FastAPI's uvicorn event loop.
        """
        import asyncio
        import edge_tts
        import concurrent.futures

        async def _run():
            communicate = edge_tts.Communicate(text, self.voice)
            await communicate.save(output_path)

        def _run_in_thread():
            loop = asyncio.new_event_loop()
            asyncio.set_event_loop(loop)
            try:
                loop.run_until_complete(_run())
            finally:
                loop.close()

        with concurrent.futures.ThreadPoolExecutor(max_workers=1) as executor:
            future = executor.submit(_run_in_thread)
            future.result(timeout=60)

        return output_path


class XTTSClarifier:
    def __init__(self):
        from TTS.api import TTS
        print("[TTS] Loading XTTS-v2...")
        self.tts = TTS("tts_models/multilingual/multi-dataset/xtts_v2")
        print("[TTS] XTTS-v2 ready.")

    def synthesize(self, text: str, output_path: str, reference_wav: str = None, language: str = "en") -> str:
        if reference_wav and os.path.exists(reference_wav):
            self.tts.tts_to_file(text=text, speaker_wav=reference_wav, language=language, file_path=output_path)
        else:
            self.tts.tts_to_file(text=text, speaker="Ana Florence", language=language, file_path=output_path)
        return output_path


# ── ORCHESTRATOR ─────────────────────────────────────────────────────────────

class SpeechClarifier:
    def __init__(self):
        self.asr = DysarthricASR()
        if TTS_BACKEND == "xtts":
            self.tts      = XTTSClarifier()
            self.tts_mode = "xtts"
        else:
            self.tts      = EdgeTTSClarifier()
            self.tts_mode = "edge"
        print(f"[Clarifier] Ready. ASR=Whisper-{WHISPER_MODEL_SIZE}, TTS={self.tts_mode}")

    def synthesize_only(self, text: str, reference_wav_path: str = None) -> dict:
        if not text or not text.strip():
            raise ValueError("Text cannot be empty.")

        with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as tmp:
            output_path = tmp.name

        if self.tts_mode == "xtts":
            self.tts.synthesize(text, output_path, reference_wav_path)
        else:
            self.tts.synthesize(text, output_path)

        data, sr = sf.read(output_path)
        duration = round(len(data) / sr, 2)

        return {
            "output_wav_path":  output_path,
            "duration_seconds": duration,
            "tts_mode":         self.tts_mode,
        }

    def clarify(self, input_wav_path: str, reference_wav_path: str = None, corrected_text: str = None) -> dict:
        asr_result = self.asr.transcribe(input_wav_path)
        transcript = asr_result["text"]

        synthesis_text = (
            corrected_text.strip()
            if corrected_text and corrected_text.strip()
            else transcript
        )

        if not synthesis_text:
            return {
                "transcript":       "",
                "corrected_text":   "",
                "output_wav_path":  None,
                "low_confidence":   True,
                "avg_logprob":      asr_result.get("avg_logprob", -2.0),
                "hallucinated":     asr_result.get("hallucinated", False),
                "tts_mode":         self.tts_mode,
                "duration_seconds": 0,
                "error":            asr_result.get("error") or "No speech detected.",
            }

        tts_result = self.synthesize_only(synthesis_text, reference_wav_path)

        return {
            "transcript":       transcript,
            "corrected_text":   synthesis_text,
            "output_wav_path":  tts_result["output_wav_path"],
            "low_confidence":   asr_result["low_confidence"],
            "avg_logprob":      asr_result["avg_logprob"],
            "hallucinated":     asr_result.get("hallucinated", False),
            "tts_mode":         self.tts_mode,
            "duration_seconds": tts_result["duration_seconds"],
            "error":            None,
        }