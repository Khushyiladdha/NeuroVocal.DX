"""
clarifier_api.py
Place in: neurovocal/backend/clarifier_api.py

run_in_threadpool used for all blocking calls so they don't
block FastAPI's async event loop (fixes Windows 500 error).
"""

import os
import shutil
import tempfile
from fastapi import APIRouter, File, Form, UploadFile, HTTPException
from fastapi.responses import FileResponse, JSONResponse
from fastapi.concurrency import run_in_threadpool
from speech_clarifier import SpeechClarifier

router    = APIRouter()
clarifier = SpeechClarifier()
print("[API] SpeechClarifier ready.")


@router.post("/clarify")
async def clarify_speech(
    audio: UploadFile = File(...),
    reference_voice: UploadFile = File(None),
    corrected_text: str = Form(None),
):
    if not audio.filename.lower().endswith(".wav"):
        raise HTTPException(status_code=400, detail="Only .wav files are accepted.")

    with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as tmp:
        shutil.copyfileobj(audio.file, tmp)
        input_path = tmp.name

    reference_path = None
    if reference_voice and reference_voice.filename.lower().endswith(".wav"):
        with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as tmp_ref:
            shutil.copyfileobj(reference_voice.file, tmp_ref)
            reference_path = tmp_ref.name

    try:
        # run_in_threadpool moves blocking Whisper+TTS calls out of the
        # async event loop — this fixes the Windows "coroutine never awaited" error
        result = await run_in_threadpool(
            clarifier.clarify,
            input_path,
            reference_path,
            corrected_text,
        )
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Pipeline error: {str(e)}")
    finally:
        for p in [input_path, reference_path]:
            if p and os.path.exists(p):
                try:
                    os.remove(p)
                except Exception:
                    pass

    if not result.get("corrected_text"):
        return JSONResponse({
            "status":             "no_speech",
            "transcript":         "",
            "corrected_text":     "",
            "hallucinated":       result.get("hallucinated", False),
            "low_confidence":     True,
            "avg_logprob":        result.get("avg_logprob", -2.0),
            "tts_mode":           result.get("tts_mode", "edge"),
            "duration_seconds":   0,
            "audio_download_url": None,
            "error":              result.get("error", "No speech detected."),
            "warning":            None,
        })

    out_name = f"clarified_{os.path.basename(result['output_wav_path'])}"
    out_path = os.path.join(tempfile.gettempdir(), out_name)
    shutil.move(result["output_wav_path"], out_path)

    return JSONResponse({
        "status":             "success",
        "transcript":         result["transcript"],
        "corrected_text":     result["corrected_text"],
        "hallucinated":       result.get("hallucinated", False),
        "low_confidence":     result["low_confidence"],
        "avg_logprob":        result["avg_logprob"],
        "tts_mode":           result["tts_mode"],
        "duration_seconds":   result["duration_seconds"],
        "audio_download_url": f"/clarify/audio/{out_name}",
        "error":              None,
        "warning": (
            "Transcription confidence is low — please review before synthesizing."
            if result["low_confidence"] else None
        ),
    })


@router.post("/clarify/synthesize")
async def synthesize_text(
    text: str = Form(...),
    reference_voice: UploadFile = File(None),
):
    if not text or not text.strip():
        raise HTTPException(status_code=400, detail="Text cannot be empty.")

    reference_path = None
    if reference_voice and reference_voice.filename.lower().endswith(".wav"):
        with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as tmp_ref:
            shutil.copyfileobj(reference_voice.file, tmp_ref)
            reference_path = tmp_ref.name

    try:
        result = await run_in_threadpool(
            clarifier.synthesize_only,
            text.strip(),
            reference_path,
        )
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Synthesis error: {str(e)}")
    finally:
        if reference_path and os.path.exists(reference_path):
            try:
                os.remove(reference_path)
            except Exception:
                pass

    out_name = f"clarified_{os.path.basename(result['output_wav_path'])}"
    out_path = os.path.join(tempfile.gettempdir(), out_name)
    shutil.move(result["output_wav_path"], out_path)

    return JSONResponse({
        "status":             "success",
        "transcript":         text.strip(),
        "corrected_text":     text.strip(),
        "hallucinated":       False,
        "low_confidence":     False,
        "avg_logprob":        0.0,
        "tts_mode":           result["tts_mode"],
        "duration_seconds":   result["duration_seconds"],
        "audio_download_url": f"/clarify/audio/{out_name}",
        "error":              None,
        "warning":            None,
    })


@router.get("/clarify/audio/{filename}")
async def get_audio(filename: str):
    filename  = os.path.basename(filename)
    file_path = os.path.join(tempfile.gettempdir(), filename)
    if not os.path.exists(file_path):
        raise HTTPException(status_code=404, detail="Audio expired. Please re-submit.")
    return FileResponse(path=file_path, media_type="audio/wav", filename="neurovocal_clarified.wav")


@router.get("/clarify/health")
async def health():
    return {
        "status":      "ok",
        "asr_model":   f"whisper-{clarifier.asr.model_size}",
        "tts_backend": clarifier.tts_mode,
    }