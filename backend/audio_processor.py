"""
backend/audio_processor.py
Extracts exactly 16 features matching the retrained model.
Key fix: NO *100 multiplication. parselmouth returns raw ratios
that already match the training data scale exactly.
"""
import numpy as np

FEATURE_NAMES = [
    'MDVP:Fo(Hz)', 'MDVP:Fhi(Hz)', 'MDVP:Flo(Hz)',
    'MDVP:Jitter(%)', 'MDVP:Jitter(Abs)', 'MDVP:RAP', 'MDVP:PPQ', 'Jitter:DDP',
    'MDVP:Shimmer', 'MDVP:Shimmer(dB)', 'Shimmer:APQ3', 'Shimmer:APQ5',
    'MDVP:APQ', 'Shimmer:DDA', 'NHR', 'HNR'
]

# Healthy-class medians from UCI parkinsons.data — used only when extraction fails
HEALTHY_MEDIANS = np.array([
    198.996, 231.162, 113.939,
    0.003355, 0.000025, 0.001625, 0.001775, 0.004875,
    0.016705, 0.154, 0.008775, 0.010225, 0.013015, 0.026330,
    0.004825, 24.997
], dtype=np.float64)


def extract_features(audio_path: str) -> dict:
    try:
        import parselmouth
        from parselmouth.praat import call

        snd = parselmouth.Sound(audio_path)
        if snd.duration < 1.0:
            return _fallback("Recording too short. Need at least 3 seconds of sustained 'aaah'.")

        # ── Pitch ────────────────────────────────────────────────────
        pitch = call(snd, "To Pitch", 0.0, 75, 500)
        fo  = float(call(pitch, "Get mean",    0, 0, "Hertz") or HEALTHY_MEDIANS[0])
        fhi = float(call(pitch, "Get maximum", 0, 0, "Hertz", "Parabolic") or HEALTHY_MEDIANS[1])
        flo = float(call(pitch, "Get minimum", 0, 0, "Hertz", "Parabolic") or HEALTHY_MEDIANS[2])

        # ── Point process ────────────────────────────────────────────
        pp = call(snd, "To PointProcess (periodic, cc)", 75, 500)
        n_periods = call(pp, "Get number of periods", 0, 0, 0.0001, 0.02, 1.3)
        if not n_periods or n_periods < 3:
            return _fallback("Could not detect voiced periods. Record a clear sustained vowel.")

        # ── Jitter — RAW VALUES, do NOT multiply by 100 ──────────────
        j_loc = float(call(pp, "Get jitter (local)",           0,0,0.0001,0.02,1.3) or 0)
        j_abs = float(call(pp, "Get jitter (local, absolute)", 0,0,0.0001,0.02,1.3) or 0)
        j_rap = float(call(pp, "Get jitter (rap)",             0,0,0.0001,0.02,1.3) or 0)
        j_ppq = float(call(pp, "Get jitter (ppq5)",            0,0,0.0001,0.02,1.3) or 0)
        j_ddp = j_rap * 3.0

        # ── Shimmer — RAW VALUES, do NOT multiply by 100 ─────────────
        s_loc  = float(call([snd,pp], "Get shimmer (local)",    0,0,0.0001,0.02,1.3,1.6) or 0)
        s_db   = float(call([snd,pp], "Get shimmer (local_dB)", 0,0,0.0001,0.02,1.3,1.6) or 0)
        s_apq3 = float(call([snd,pp], "Get shimmer (apq3)",     0,0,0.0001,0.02,1.3,1.6) or 0)
        s_apq5 = float(call([snd,pp], "Get shimmer (apq5)",     0,0,0.0001,0.02,1.3,1.6) or 0)
        s_apq  = float(call([snd,pp], "Get shimmer (apq11)",    0,0,0.0001,0.02,1.3,1.6) or 0)
        s_dda  = s_apq3 * 3.0

        # ── HNR / NHR ────────────────────────────────────────────────
        harmonicity = call(snd, "To Harmonicity (cc)", 0.01, 75, 0.1, 1.0)
        hnr = float(call(harmonicity, "Get mean", 0, 0) or HEALTHY_MEDIANS[15])
        nhr = 1.0 / (10.0 ** (hnr / 10.0)) if hnr > 0 else 0.1

        features = np.array([
            fo, fhi, flo,
            j_loc, j_abs, j_rap, j_ppq, j_ddp,
            s_loc, s_db, s_apq3, s_apq5, s_apq, s_dda,
            nhr, hnr
        ], dtype=np.float64)

        return {
            "features":        features.reshape(1, -1),
            "fo":              round(fo, 2),
            "jitter":          j_loc,
            "shimmer":         s_loc,
            "hnr":             round(hnr, 2),
            "nhr":             round(nhr, 5),
            "n_real_features": 16,
            "method":          "parselmouth",
            "warning":         None,
        }

    except ImportError:
        return _fallback("praat-parselmouth not installed. Run: pip install praat-parselmouth")
    except Exception as e:
        return _fallback(f"Extraction error: {str(e)}")


def _fallback(reason: str) -> dict:
    return {
        "features":        HEALTHY_MEDIANS.copy().reshape(1, -1),
        "fo":              float(HEALTHY_MEDIANS[0]),
        "jitter":          float(HEALTHY_MEDIANS[3]),
        "shimmer":         float(HEALTHY_MEDIANS[8]),
        "hnr":             float(HEALTHY_MEDIANS[15]),
        "nhr":             float(HEALTHY_MEDIANS[14]),
        "n_real_features": 0,
        "method":          "fallback",
        "warning":         reason,
    }