"""
frontend/app.py
NeuroVocal.DX — Complete Dashboard
Phase 1: Parkinson's Detection
Phase 2: Speech Clarifier (toggle panel)
"""

import streamlit as st
import httpx
import requests
import time
import math
import io
import numpy as np

API_BASE = "http://localhost:8001"

st.set_page_config(
    page_title="NeuroVocal.DX",
    page_icon="🧠",
    layout="wide",
    initial_sidebar_state="collapsed",
)

# ── GLOBAL CSS ────────────────────────────────────────────────────────────────
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Syne:wght@400;500;600;700;800&family=DM+Serif+Display:ital@0;1&family=JetBrains+Mono:wght@400;500&display=swap');

*, *::before, *::after { box-sizing: border-box; margin: 0; padding: 0; }

:root {
    --cream:   #FAF7F2;
    --white:   #FFFFFF;
    --ink:     #0F0D0A;
    --ink2:    #3D3830;
    --muted:   #9B9488;
    --border:  #E8E1D6;
    --blue:    #1A5CFF;
    --blue2:   #0A3FCC;
    --teal:    #00C9A7;
    --coral:   #FF4D6D;
    --amber:   #FF8C00;
    --green:   #00B87A;
}

html, body, [class*="css"] {
    font-family: 'Syne', sans-serif;
    background-color: var(--cream) !important;
    color: var(--ink);
}
.stApp { background-color: var(--cream); }
#MainMenu, footer, header { visibility: hidden; }
.block-container {
    padding: 0 60px !important;
    max-width: 100% !important;
}
[data-testid="stHorizontalBlock"] {
    padding: 0 !important;
    gap: 0 !important;
    align-items: flex-start !important;
    flex-wrap: nowrap !important;
    width: 100% !important;
}
[data-testid="column"] {
    min-width: 0 !important;
    flex-shrink: 1 !important;
    overflow: hidden !important;
}
section[data-testid="stSidebar"] { display: none; }

::-webkit-scrollbar { width: 5px; }
::-webkit-scrollbar-track { background: var(--cream); }
::-webkit-scrollbar-thumb { background: var(--border); border-radius: 3px; }

[data-testid="stFileUploader"] {
    background: var(--white);
    border: 1.5px dashed var(--border);
    border-radius: 14px;
    transition: all 0.2s;
}
[data-testid="stFileUploader"]:hover {
    border-color: var(--blue);
    box-shadow: 0 0 0 3px rgba(26,92,255,0.08);
}
[data-testid="stFileUploader"] label { display: none; }

.stButton > button {
    background: var(--blue) !important;
    color: white !important;
    border: none !important;
    border-radius: 10px !important;
    font-size: 15px !important;
    font-weight: 700 !important;
    font-family: 'Syne', sans-serif !important;
    padding: 14px 32px !important;
    width: 100% !important;
    letter-spacing: 0.04em !important;
    text-transform: uppercase !important;
    transition: all 0.2s !important;
    box-shadow: 0 6px 24px rgba(26,92,255,0.30) !important;
}
.stButton > button:hover {
    background: var(--blue2) !important;
    transform: translateY(-2px) !important;
    box-shadow: 0 10px 32px rgba(26,92,255,0.38) !important;
}
.stButton > button:active { transform: translateY(0) !important; }
.stButton > button:disabled {
    background: #E0DDD8 !important;
    box-shadow: none !important;
    color: #A8A29E !important;
    transform: none !important;
}

/* Text area */
.stTextArea textarea {
    font-family: 'JetBrains Mono', monospace !important;
    font-size: 13px !important;
    background: var(--cream) !important;
    border: 1px solid var(--border) !important;
    border-radius: 10px !important;
    color: var(--ink) !important;
}

@keyframes pulse-ring {
    0%   { transform: scale(0.92); opacity: 0.6; }
    50%  { transform: scale(1.04); opacity: 0.2; }
    100% { transform: scale(0.92); opacity: 0.6; }
}
@keyframes float-in {
    from { opacity: 0; transform: translateY(18px); }
    to   { opacity: 1; transform: translateY(0); }
}
@keyframes terminal-in {
    from { opacity:0; transform:translateX(-8px); }
    to   { opacity:1; transform:translateX(0); }
}
@keyframes blink {
    0%,100% { opacity: 1; }
    50%      { opacity: 0.3; }
}
@keyframes ring-draw {
    from { stroke-dashoffset: 565; }
    to   { stroke-dashoffset: 0; }
}
</style>
""", unsafe_allow_html=True)

# ── SESSION STATE ─────────────────────────────────────────────────────────────
if "show_clarifier" not in st.session_state:
    st.session_state.show_clarifier = False

# ── NAVBAR ────────────────────────────────────────────────────────────────────
st.markdown("""
<style>
.navbar {
    display: flex;
    align-items: center;
    justify-content: space-between;
    padding: 18px 80px;
    background: rgba(250,247,242,0.92);
    backdrop-filter: blur(12px);
    border-bottom: 1px solid var(--border);
    position: sticky;
    top: 0;
    z-index: 100;
    margin-left: -60px;
    margin-right: -60px;
}
.nav-brand {
    font-family: 'DM Serif Display', serif;
    font-size: 22px;
    color: var(--ink);
    letter-spacing: -0.3px;
}
.nav-brand span { color: var(--blue); font-style: italic; }
.nav-links {
    display: flex;
    gap: 28px;
    font-size: 13px;
    font-weight: 600;
    color: var(--muted);
    letter-spacing: 0.04em;
    text-transform: uppercase;
}
.nav-pill {
    display: inline-flex;
    align-items: center;
    gap: 6px;
    background: var(--blue);
    color: white;
    border-radius: 20px;
    padding: 5px 14px;
    font-size: 11.5px;
    font-weight: 700;
    letter-spacing: 0.06em;
    text-transform: uppercase;
}
.nav-dot {
    width: 7px; height: 7px;
    background: var(--teal);
    border-radius: 50%;
    animation: blink 1.8s ease-in-out infinite;
}
</style>
<div class="navbar">
  <div class="nav-brand">NeuroVocal<span>.DX</span></div>
  <div class="nav-links">
    <span>Detection</span>
    <span>Biomarkers</span>
    <span>Report</span>
  </div>
  <div style="display:flex;align-items:center;gap:12px;">
    <a href="http://localhost:8502" target="_blank" style="
        display:inline-flex;align-items:center;gap:7px;
        background:#FFF4E0;border:1px solid #FED7AA;color:#92400E;
        border-radius:20px;padding:5px 14px;font-size:11px;font-weight:700;
        letter-spacing:0.06em;text-transform:uppercase;text-decoration:none;
        transition:all 0.2s;
    ">🎙️ Speech Clarifier</a>
    <div class="nav-pill">
      <div class="nav-dot"></div>
      System Online
    </div>
  </div>
</div>
""", unsafe_allow_html=True)

# ── HERO ──────────────────────────────────────────────────────────────────────
st.markdown("""
<style>
.hero {
    padding: 0 80px;
    height: calc(100vh - 61px);
    min-height: 560px;
    max-height: 780px;
    position: relative;
    overflow: hidden;
    display: flex;
    align-items: center;
    margin-left: -60px;
    margin-right: -60px;
}
.hero::before {
    content: '';
    position: absolute;
    inset: 0;
    background:
        radial-gradient(ellipse 700px 400px at 80% 30%, rgba(26,92,255,0.08) 0%, transparent 70%),
        radial-gradient(ellipse 500px 300px at 10% 80%, rgba(0,201,167,0.07) 0%, transparent 70%),
        radial-gradient(ellipse 400px 400px at 60% 90%, rgba(255,77,109,0.04) 0%, transparent 70%);
    pointer-events: none;
}
.hero::after {
    content: '';
    position: absolute;
    inset: 0;
    background-image:
        linear-gradient(rgba(26,92,255,0.04) 1px, transparent 1px),
        linear-gradient(90deg, rgba(26,92,255,0.04) 1px, transparent 1px);
    background-size: 48px 48px;
    pointer-events: none;
    mask-image: radial-gradient(ellipse 80% 80% at 50% 50%, black 0%, transparent 100%);
}
.hero-layout {
    display: flex;
    align-items: center;
    justify-content: space-between;
    width: 100%;
    position: relative;
    z-index: 1;
    gap: 40px;
}
.hero-inner { flex: 1; max-width: 600px; }
.hero-tag {
    display: inline-flex;
    align-items: center;
    gap: 8px;
    background: white;
    border: 1px solid var(--border);
    border-radius: 6px;
    padding: 6px 14px;
    font-size: 11px;
    font-weight: 700;
    color: var(--muted);
    letter-spacing: 0.1em;
    text-transform: uppercase;
    margin-bottom: 28px;
    box-shadow: 0 2px 8px rgba(0,0,0,0.04);
}
.hero-tag-dot { width: 6px; height: 6px; background: var(--teal); border-radius: 50%; }
.hero-h1 {
    font-family: 'DM Serif Display', serif;
    font-size: 84px;
    font-weight: 400;
    line-height: 0.95;
    letter-spacing: -2px;
    color: var(--ink);
    margin-bottom: 28px;
}
.hero-h1 .accent { color: var(--blue); font-style: italic; }
.hero-h1 .teal   { color: var(--teal); }
.hero-desc {
    font-size: 19px;
    color: var(--ink2);
    line-height: 1.65;
    font-weight: 400;
    max-width: 520px;
    margin-bottom: 36px;
}
.hero-chips { display: flex; gap: 10px; flex-wrap: wrap; }
.hero-chip {
    background: white;
    border: 1.5px solid var(--border);
    border-radius: 8px;
    padding: 9px 18px;
    font-size: 13.5px;
    font-weight: 600;
    color: var(--ink2);
    display: inline-flex;
    align-items: center;
    gap: 6px;
    box-shadow: 0 2px 6px rgba(0,0,0,0.04);
}
.hero-orb-wrap {
    flex-shrink: 0;
    width: 420px; height: 420px;
    position: relative;
    display: flex;
    align-items: center;
    justify-content: center;
}
.orb-ring {
    position: absolute;
    border-radius: 50%;
    border: 1.5px solid rgba(26,92,255,0.14);
    animation: pulse-ring 3s ease-in-out infinite;
}
.orb-core {
    position: relative;
    z-index: 2;
    width: 200px; height: 200px;
    background: linear-gradient(135deg, var(--blue) 0%, var(--teal) 100%);
    border-radius: 50%;
    display: flex;
    align-items: center;
    justify-content: center;
    font-size: 82px;
    box-shadow:
        0 0 0 28px rgba(26,92,255,0.07),
        0 0 80px rgba(26,92,255,0.22),
        0 24px 80px rgba(0,0,0,0.14);
}
</style>
<div class="hero">
  <div class="hero-layout">
    <div class="hero-inner">
      <div class="hero-tag">
        <div class="hero-tag-dot"></div>
        Parkinson's Early Detection · Voice AI
      </div>
      <div class="hero-h1">
        Detect<br>
        <span class="accent">Parkinson's</span><br>
        from <span class="teal">Voice.</span>
      </div>
      <div class="hero-desc">
        Upload a voice recording. Our XGBoost model analyzes 16 acoustic
        biomarkers — jitter, shimmer, pitch variance, HNR — extracted using
        clinical-grade Praat analysis to assess neurological risk.
      </div>
      <div class="hero-chips">
        <div class="hero-chip">🎙️ Praat Acoustic Engine</div>
        <div class="hero-chip">🤖 XGBoost Classifier</div>
        <div class="hero-chip">🏥 Oxford UCI Dataset</div>
        <div class="hero-chip">⚡ Real-time Analysis</div>
      </div>
    </div>
    <div class="hero-orb-wrap">
      <div class="orb-ring" style="width:420px;height:420px;top:0;left:0;animation-delay:0s;"></div>
      <div class="orb-ring" style="width:340px;height:340px;top:40px;left:40px;animation-delay:0.7s;"></div>
      <div class="orb-ring" style="width:260px;height:260px;top:80px;left:80px;animation-delay:1.4s;"></div>
      <div class="orb-core">🧠</div>
    </div>
  </div>
</div>
""", unsafe_allow_html=True)

# ── DIVIDER ───────────────────────────────────────────────────────────────────
st.markdown("""
<div style="height:1px;background:linear-gradient(90deg,transparent,var(--border) 20%,var(--border) 80%,transparent);margin:0 -60px;"></div>
""", unsafe_allow_html=True)

# ── DETECTION SECTION ─────────────────────────────────────────────────────────
st.markdown('<div style="height:40px;"></div>', unsafe_allow_html=True)

left_col, gap_col, right_col = st.columns([9, 1, 16])

# ── LEFT PANEL ────────────────────────────────────────────────────────────────
with left_col:
    st.markdown("""
    <style>
    .upload-panel {
        background: var(--white);
        border: 1px solid var(--border);
        border-radius: 16px;
        padding: 24px 24px 20px;
        box-shadow: 0 4px 24px rgba(0,0,0,0.05);
        margin-bottom: 20px;
        position: relative;
        overflow: hidden;
    }
    .upload-panel::before {
        content: '';
        position: absolute;
        top: 0; left: 0; right: 0;
        height: 3px;
        background: linear-gradient(90deg, var(--blue), var(--teal));
    }
    .up-title {
        font-size: 11px;
        font-weight: 700;
        text-transform: uppercase;
        letter-spacing: 0.12em;
        color: var(--muted);
        margin-bottom: 16px;
        display: flex;
        align-items: center;
        gap: 8px;
    }
    .up-title::after { content: ''; flex: 1; height: 1px; background: var(--border); }
    .up-hint {
        font-size: 12.5px;
        color: var(--muted);
        margin-top: 12px;
        line-height: 1.5;
        text-align: center;
    }
    .guide-panel {
        background: var(--white);
        border: 1px solid var(--border);
        border-radius: 16px;
        padding: 24px 28px;
        box-shadow: 0 4px 24px rgba(0,0,0,0.05);
    }
    .guide-step {
        display: flex;
        align-items: flex-start;
        gap: 14px;
        padding: 11px 0;
        border-bottom: 1px solid #F5F2EE;
    }
    .guide-step:last-child { border-bottom: none; }
    .gs-num {
        width: 26px; height: 26px;
        background: linear-gradient(135deg, var(--blue), #4D7FFF);
        color: white;
        border-radius: 8px;
        font-size: 11px;
        font-weight: 700;
        display: flex;
        align-items: center;
        justify-content: center;
        flex-shrink: 0;
        box-shadow: 0 2px 8px rgba(26,92,255,0.25);
    }
    .gs-text { font-size: 13.5px; color: var(--ink2); line-height: 1.45; padding-top: 3px; }
    </style>
    <div class="upload-panel">
      <div class="up-title">Upload Recording</div>
    """, unsafe_allow_html=True)

    uploaded_file = st.file_uploader(
        label="voice",
        type=["wav", "mp3", "ogg", "m4a"],
        label_visibility="collapsed",
    )

    st.markdown("""
      <div class="up-hint">WAV · MP3 · OGG &nbsp;·&nbsp; Minimum 3 seconds<br>Say "aaah" steadily in a quiet room</div>
    </div>
    """, unsafe_allow_html=True)

    st.markdown('<div style="height:14px;"></div>', unsafe_allow_html=True)
    run_btn = st.button("⚡  Analyze Voice", disabled=(uploaded_file is None))

    st.markdown("""
    <div style="height:20px;"></div>
    <div class="guide-panel">
      <div class="up-title">How to Record</div>
      <div class="guide-step">
        <div class="gs-num">1</div>
        <div class="gs-text">Find a quiet room, minimal background noise</div>
      </div>
      <div class="guide-step">
        <div class="gs-num">2</div>
        <div class="gs-text">Hold mic 15–20 cm from your mouth</div>
      </div>
      <div class="guide-step">
        <div class="gs-num">3</div>
        <div class="gs-text">Take a deep breath, say <strong>"aaah"</strong> steadily</div>
      </div>
      <div class="guide-step">
        <div class="gs-num">4</div>
        <div class="gs-text">Hold for 3–5 seconds at consistent pitch</div>
      </div>
      <div class="guide-step">
        <div class="gs-num">5</div>
        <div class="gs-text">Save as WAV or MP3 and upload above</div>
      </div>
    </div>
    """, unsafe_allow_html=True)

# ── RIGHT PANEL ───────────────────────────────────────────────────────────────
with right_col:

    if not run_btn and uploaded_file is None:
        st.markdown("""
        <style>
        .empty-wrap {
            background: var(--white);
            border: 1px solid var(--border);
            border-radius: 16px;
            padding: 56px 40px;
            text-align: center;
            box-shadow: 0 4px 24px rgba(0,0,0,0.05);
            position: relative;
            overflow: hidden;
        }
        .empty-wrap::before {
            content: '';
            position: absolute;
            inset: 0;
            background: radial-gradient(ellipse 400px 300px at 50% 0%, rgba(26,92,255,0.05) 0%, transparent 70%);
        }
        .empty-icon-wrap {
            position: relative;
            width: 100px; height: 100px;
            margin: 0 auto 28px;
        }
        .empty-icon-bg {
            position: absolute; inset: 0;
            border-radius: 50%;
            background: linear-gradient(135deg, rgba(26,92,255,0.1), rgba(0,201,167,0.1));
            animation: pulse-ring 2.5s ease-in-out infinite;
        }
        .empty-icon { position: relative; font-size: 44px; line-height: 100px; }
        .empty-title { font-family: 'DM Serif Display', serif; font-size: 30px; color: var(--ink); margin-bottom: 10px; }
        .empty-sub { font-size: 15px; color: var(--muted); line-height: 1.6; max-width: 380px; margin: 0 auto 36px; }
        .bio-pills { display: grid; grid-template-columns: 1fr 1fr 1fr; gap: 10px; margin-top: 8px; }
        .bio-pill {
            background: var(--cream);
            border: 1px solid var(--border);
            border-radius: 10px;
            padding: 14px 10px;
            font-size: 12.5px;
            font-weight: 600;
            color: var(--ink2);
            text-align: center;
        }
        .bio-pill-icon { font-size: 20px; margin-bottom: 6px; }
        </style>
        <div class="empty-wrap">
          <div style="position:relative;z-index:1;">
            <div class="empty-icon-wrap">
              <div class="empty-icon-bg"></div>
              <div class="empty-icon">🧬</div>
            </div>
            <div class="empty-title">Ready to Analyze</div>
            <div class="empty-sub">
              Upload a voice recording on the left to receive a full
              clinical biomarker assessment powered by Praat + XGBoost.
            </div>
            <div class="bio-pills">
              <div class="bio-pill"><div class="bio-pill-icon">〰️</div>Jitter Analysis</div>
              <div class="bio-pill"><div class="bio-pill-icon">📊</div>Shimmer Score</div>
              <div class="bio-pill"><div class="bio-pill-icon">🎵</div>Pitch Mapping</div>
              <div class="bio-pill"><div class="bio-pill-icon">🔊</div>HNR Ratio</div>
              <div class="bio-pill"><div class="bio-pill-icon">🧬</div>Risk Scoring</div>
              <div class="bio-pill"><div class="bio-pill-icon">🏥</div>UPDRS Grade</div>
            </div>
          </div>
        </div>
        """, unsafe_allow_html=True)

    elif run_btn and uploaded_file is not None:

        proc = st.empty()
        steps = [
            ("📁", "Reading audio file"),
            ("🔬", "Extracting acoustic biomarkers via Praat"),
            ("🤖", "Running XGBoost classifier"),
            ("📋", "Generating clinical report"),
        ]

        def draw_proc(done):
            h = """
            <style>
            .proc-box {
                background:var(--white);border:1px solid var(--border);
                border-radius:16px;padding:28px 32px;
                box-shadow:0 4px 24px rgba(0,0,0,0.05);
            }
            .proc-hdr {
                font-size:11px;font-weight:700;text-transform:uppercase;
                letter-spacing:0.12em;color:var(--muted);margin-bottom:20px;
                display:flex;align-items:center;gap:8px;
            }
            .proc-hdr::after{content:'';flex:1;height:1px;background:var(--border);}
            .ps { display:flex;align-items:center;gap:14px;padding:11px 0;border-bottom:1px solid #F5F2EE; }
            .ps:last-child{border-bottom:none;}
            .ps-ico{font-size:18px;width:32px;text-align:center;}
            .ps-lbl{font-size:14px;flex:1;}
            .ps-done{color:var(--green);font-weight:600;}
            .ps-active{color:var(--blue);font-weight:600;}
            .ps-wait{color:#C4BEB8;}
            .ps-badge-done{background:var(--green);color:white;font-size:10px;font-weight:700;padding:3px 10px;border-radius:20px;letter-spacing:0.06em;}
            .ps-badge-active{background:var(--blue);color:white;font-size:10px;font-weight:700;padding:3px 10px;border-radius:20px;letter-spacing:0.06em;animation:blink 0.9s ease-in-out infinite;}
            .ps-badge-wait{background:#F0EDE8;color:#C4BEB8;font-size:10px;font-weight:700;padding:3px 10px;border-radius:20px;letter-spacing:0.06em;}
            </style>
            <div class="proc-box"><div class="proc-hdr">Processing Audio</div>"""
            for i, (icon, lbl) in enumerate(steps):
                if i < done:
                    h += f'<div class="ps"><span class="ps-ico">{icon}</span><span class="ps-lbl ps-done">{lbl}</span><span class="ps-badge-done">DONE</span></div>'
                elif i == done:
                    h += f'<div class="ps"><span class="ps-ico">{icon}</span><span class="ps-lbl ps-active">{lbl}…</span><span class="ps-badge-active">RUNNING</span></div>'
                else:
                    h += f'<div class="ps"><span class="ps-ico" style="opacity:0.3">{icon}</span><span class="ps-lbl ps-wait">{lbl}</span><span class="ps-badge-wait">PENDING</span></div>'
            h += "</div>"
            return h

        result = None
        error  = None

        for step in range(len(steps)):
            proc.markdown(draw_proc(step), unsafe_allow_html=True)
            if step == 1:
                try:
                    files = {"file": (uploaded_file.name, uploaded_file.getvalue(), uploaded_file.type or "audio/wav")}
                    resp  = httpx.post(f"{API_BASE}/predict", files=files, timeout=60)
                    resp.raise_for_status()
                    result = resp.json()
                except httpx.ConnectError:
                    error = f"Cannot connect to backend at {API_BASE}.<br>Run: <code>cd backend && uvicorn main:app --reload</code>"
                    break
                except Exception as e:
                    error = str(e)
                    break
            time.sleep(0.55)

        proc.markdown(draw_proc(len(steps)), unsafe_allow_html=True)

        if error:
            st.markdown(f"""
            <div style="background:#FEF2F2;border:1px solid #FECACA;border-radius:14px;
                        padding:24px 28px;margin-top:16px;">
              <div style="font-size:16px;font-weight:700;color:#DC2626;margin-bottom:8px;">⚠ Connection Error</div>
              <div style="font-size:14px;color:#78716C;line-height:1.6;">{error}</div>
            </div>
            """, unsafe_allow_html=True)

        elif result:
            pct        = result["risk_score_percentage"]
            level      = result["risk_level"]
            color_key  = result.get("color_key", "low")
            confidence = result.get("confidence", 80.0)
            rec        = result["recommendation"]
            features   = result.get("features", [])
            importances= result.get("feature_importances", [])
            updrs      = result.get("updrs_display")
            disclaimer = result["disclaimer"]

            THEME = {
                "low":      {"hex": "#00B87A", "bg": "#E8FFF6", "border": "#A7F3D0", "glow": "rgba(0,184,122,0.18)"},
                "elevated": {"hex": "#FF8C00", "bg": "#FFF4E0", "border": "#FED7AA", "glow": "rgba(255,140,0,0.18)"},
                "high":     {"hex": "#FF4D6D", "bg": "#FFF0F3", "border": "#FFC0CB", "glow": "rgba(255,77,109,0.18)"},
            }.get(color_key, {"hex": "#1A5CFF", "bg": "#EEF2FF", "border": "#C7D2FE", "glow": "rgba(26,92,255,0.18)"})

            HEX  = THEME["hex"]
            BG   = THEME["bg"]
            BD   = THEME["border"]
            GLOW = THEME["glow"]

            time.sleep(0.25)

            radius  = 90
            cx = cy = 110
            circumf = 2 * math.pi * radius
            dash_len = circumf * (pct / 100)
            dash_gap = circumf - dash_len

            st.markdown(f"""
            <style>
            @keyframes ring-draw {{
                from {{ stroke-dashoffset: {circumf:.1f}; }}
                to   {{ stroke-dashoffset: {circumf - dash_len:.1f}; }}
            }}
            @keyframes num-pop {{
                0%   {{ transform: scale(0.7); opacity: 0; }}
                60%  {{ transform: scale(1.08); }}
                100% {{ transform: scale(1); opacity: 1; }}
            }}
            .risk-hero {{
                background: {BG};
                border: 1.5px solid {BD};
                border-radius: 20px;
                padding: 36px 32px 28px;
                margin-top: 18px;
                box-shadow: 0 8px 40px {GLOW}, 0 2px 8px rgba(0,0,0,0.04);
                position: relative;
                overflow: hidden;
                animation: float-in 0.5s ease forwards;
            }}
            .risk-hero::before {{
                content: '';
                position: absolute;
                top: 0; left: 0; right: 0;
                height: 4px;
                background: linear-gradient(90deg, {HEX}, {HEX}88);
            }}
            .risk-layout {{ display: flex; align-items: center; gap: 36px; }}
            .ring-wrap {{ flex-shrink: 0; position: relative; width: 220px; height: 220px; }}
            .ring-svg {{ transform: rotate(-90deg); }}
            .ring-track {{ fill: none; stroke: {BD}; stroke-width: 14; }}
            .ring-fill {{
                fill: none; stroke: {HEX}; stroke-width: 14; stroke-linecap: round;
                stroke-dasharray: {dash_len:.1f} {dash_gap:.1f};
                stroke-dashoffset: {circumf:.1f};
                animation: ring-draw 1.2s cubic-bezier(0.4,0,0.2,1) 0.3s forwards;
                filter: drop-shadow(0 0 8px {HEX}88);
            }}
            .ring-center {{
                position: absolute; inset: 0;
                display: flex; flex-direction: column;
                align-items: center; justify-content: center;
                animation: num-pop 0.6s ease 0.8s both;
            }}
            .ring-pct {{
                font-family: 'DM Serif Display', serif;
                font-size: 52px; color: {HEX}; line-height: 1; letter-spacing: -1px;
            }}
            .ring-label {{
                font-size: 11px; font-weight: 700; text-transform: uppercase;
                letter-spacing: 0.1em; color: {HEX}; margin-top: 4px;
            }}
            .risk-meta {{ flex: 1; }}
            .risk-level-badge {{
                display: inline-flex; align-items: center; gap: 8px;
                background: {HEX}; color: white; border-radius: 8px;
                padding: 8px 18px; font-size: 14px; font-weight: 700;
                letter-spacing: 0.06em; text-transform: uppercase;
                margin-bottom: 16px; box-shadow: 0 4px 16px {GLOW};
            }}
            .risk-desc {{ font-size: 15px; color: var(--ink2); line-height: 1.6; margin-bottom: 16px; }}
            .conf-bar-wrap {{ background: {BD}; border-radius: 4px; height: 8px; margin-bottom: 6px; overflow: hidden; }}
            .conf-bar {{
                height: 8px; background: linear-gradient(90deg, {HEX}, {HEX}BB);
                border-radius: 4px; width: {confidence:.0f}%;
                animation: float-in 0.8s ease 1s both;
            }}
            .conf-lbl {{
                font-size: 11.5px; color: var(--muted); font-weight: 600;
                display: flex; justify-content: space-between;
            }}
            </style>
            <div class="risk-hero">
              <div style="font-size:11px;font-weight:700;text-transform:uppercase;
                          letter-spacing:0.12em;color:var(--muted);margin-bottom:16px;">
                Analysis Result
              </div>
              <div class="risk-layout">
                <div class="ring-wrap">
                  <svg class="ring-svg" width="220" height="220" viewBox="0 0 220 220">
                    <circle class="ring-track" cx="{cx}" cy="{cy}" r="{radius}"/>
                    <circle class="ring-fill"  cx="{cx}" cy="{cy}" r="{radius}"/>
                  </svg>
                  <div class="ring-center">
                    <div class="ring-pct">{pct}%</div>
                    <div class="ring-label">Risk</div>
                  </div>
                </div>
                <div class="risk-meta">
                  <div class="risk-level-badge">⬤ &nbsp;{level}</div>
                  <div class="risk-desc">{rec[:120]}{'...' if len(rec)>120 else ''}</div>
                  <div class="conf-bar-wrap"><div class="conf-bar"></div></div>
                  <div class="conf-lbl">
                    <span>Model Confidence</span>
                    <span style="color:var(--ink2);font-weight:700;">{confidence:.0f}%</span>
                  </div>
                </div>
              </div>
            </div>
            """, unsafe_allow_html=True)

            # Biomarker terminal
            if features:
                REF = {
                    "Avg Pitch (F0)": {"lo": 150, "hi": 260, "better": "higher"},
                    "Jitter (%)":     {"lo": 0.1, "hi": 0.5,  "better": "lower"},
                    "Shimmer (%)":    {"lo": 0.8, "hi": 2.8,  "better": "lower"},
                    "HNR":            {"lo": 20,  "hi": 33,   "better": "higher"},
                }

                st.markdown("""
                <style>
                @keyframes terminal-in {
                    from { opacity:0; transform:translateX(-8px); }
                    to   { opacity:1; transform:translateX(0); }
                }
                .bio-terminal {
                    background: #F0EEE8;
                    border: 1px solid var(--border);
                    border-radius: 16px;
                    padding: 20px 24px;
                    margin-top: 16px;
                    font-family: 'JetBrains Mono', monospace;
                    box-shadow: 0 2px 12px rgba(0,0,0,0.06);
                    animation: float-in 0.5s ease 0.4s both;
                    width: 100%;
                }
                .term-header {
                    display: flex; align-items: center; gap: 8px;
                    margin-bottom: 16px; padding-bottom: 12px;
                    border-bottom: 1px solid #DDD8CF;
                }
                .term-dot { width: 10px; height: 10px; border-radius: 50%; }
                .term-title {
                    font-size: 11px; color: #8B8479; letter-spacing: 0.12em;
                    text-transform: uppercase; margin-left: 6px; flex: 1;
                }
                .term-live {
                    font-size: 10px; color: #00B87A; font-weight: 700;
                    letter-spacing: 0.1em; animation: blink 1.5s ease-in-out infinite;
                }
                .bio-row {
                    display: grid;
                    grid-template-columns: 140px 1fr 90px 90px;
                    align-items: center; gap: 16px; padding: 11px 0;
                    border-bottom: 1px solid #DDD8CF;
                    animation: terminal-in 0.4s ease both;
                }
                .bio-row:last-child { border-bottom: none; }
                .br-name { font-size: 12.5px; color: #5C5650; font-weight: 600; letter-spacing: 0.04em; }
                .br-bar-wrap { background: #DDD8CF; border-radius: 4px; height: 7px; position: relative; overflow: hidden; }
                .br-bar { height: 7px; border-radius: 4px; }
                .br-val { font-size: 13px; font-weight: 700; text-align: right; white-space: nowrap; color: #1A1714; }
                .br-status {
                    font-size: 10px; font-weight: 700; padding: 4px 10px;
                    border-radius: 6px; text-align: center; letter-spacing: 0.06em;
                }
                </style>
                <div class="bio-terminal">
                  <div class="term-header">
                    <div class="term-dot" style="background:#FF5F57;"></div>
                    <div class="term-dot" style="background:#FEBC2E;"></div>
                    <div class="term-dot" style="background:#28C840;"></div>
                    <div class="term-title">neurovocal.dx — acoustic_biomarker_analysis.log</div>
                    <div class="term-live">● LIVE</div>
                  </div>
                """, unsafe_allow_html=True)

                for idx, f in enumerate(features):
                    lbl  = f["label"]
                    val  = f["value"]
                    unit = f.get("unit", "")
                    ref  = REF.get(lbl, {"lo": 0, "hi": 100, "better": "higher"})
                    lo, hi = ref["lo"], ref["hi"]

                    if ref["better"] == "higher":
                        fill_pct = min(100, max(0, (val - lo * 0.5) / (hi * 1.4 - lo * 0.5) * 100))
                        in_range = val >= lo
                        bar_col  = "#00B87A" if in_range else "#FF4D6D"
                        st_txt   = "NORMAL" if in_range else "LOW"
                        st_bg    = "#E8FFF6" if in_range else "#FFF0F3"
                        st_col   = "#00B87A" if in_range else "#FF4D6D"
                    else:
                        fill_pct = min(100, max(0, val / (hi * 2.5) * 100))
                        in_range = val <= hi
                        bar_col  = "#00B87A" if in_range else "#FF4D6D"
                        st_txt   = "NORMAL" if in_range else "HIGH"
                        st_bg    = "#E8FFF6" if in_range else "#FFF0F3"
                        st_col   = "#00B87A" if in_range else "#FF4D6D"

                    delay = 0.1 + idx * 0.12
                    st.markdown(f"""
                    <div class="bio-row" style="animation-delay:{delay}s;">
                      <div class="br-name">{lbl}</div>
                      <div class="br-bar-wrap">
                        <div class="br-bar" style="width:{fill_pct:.0f}%;background:{bar_col};"></div>
                      </div>
                      <div class="br-val" style="color:{bar_col};">{val} {unit}</div>
                      <div class="br-status" style="background:{st_bg};color:{st_col};">{st_txt}</div>
                    </div>
                    """, unsafe_allow_html=True)

                st.markdown("</div>", unsafe_allow_html=True)

            # Recommendation
            if updrs:
                st.markdown(f"""
                <div style="background:{BG};border:1.5px solid {BD};border-radius:12px;
                            padding:16px 20px;margin-top:14px;
                            display:flex;align-items:center;gap:14px;
                            animation:float-in 0.5s ease 0.6s both;">
                  <div style="font-size:28px;">📊</div>
                  <div>
                    <div style="font-size:11px;font-weight:700;text-transform:uppercase;
                                letter-spacing:0.1em;color:{HEX};margin-bottom:4px;">UPDRS Severity</div>
                    <div style="font-size:15px;font-weight:600;color:var(--ink);">{updrs}</div>
                  </div>
                </div>
                """, unsafe_allow_html=True)

            st.markdown(f"""
            <div style="background:var(--white);border:1px solid var(--border);
                        border-left:4px solid {HEX};border-radius:0 12px 12px 0;
                        padding:20px 22px;margin-top:14px;
                        box-shadow:0 2px 12px rgba(0,0,0,0.04);
                        animation:float-in 0.5s ease 0.7s both;">
              <div style="font-size:10.5px;font-weight:700;text-transform:uppercase;
                          letter-spacing:0.12em;color:{HEX};margin-bottom:8px;">
                Clinical Recommendation
              </div>
              <div style="font-size:14.5px;color:var(--ink2);line-height:1.65;">{rec}</div>
              <div style="font-size:11px;color:var(--muted);margin-top:12px;
                          padding-top:10px;border-top:1px solid var(--border);">
                {disclaimer}
              </div>
            </div>
            """, unsafe_allow_html=True)

            # Charts
            if importances or features:
                import matplotlib
                matplotlib.use("Agg")
                import matplotlib.pyplot as plt
                from matplotlib import rcParams
                rcParams['font.family'] = 'DejaVu Sans'

                st.markdown("""
                <div style="margin-top:22px;font-size:11px;font-weight:700;
                            text-transform:uppercase;letter-spacing:0.12em;
                            color:var(--muted);margin-bottom:14px;
                            display:flex;align-items:center;gap:10px;">
                  <span>Analytics</span>
                  <div style="flex:1;height:1px;background:var(--border);"></div>
                </div>
                """, unsafe_allow_html=True)

                c1, c2 = st.columns(2, gap="medium")

                with c1:
                    if importances:
                        fig, ax = plt.subplots(figsize=(4.6, 3.8))
                        fig.patch.set_facecolor('#F0EEE8')
                        ax.set_facecolor('#F0EEE8')
                        names = [d["feature"].replace("MDVP:", "").replace("Shimmer:", "Sh:") for d in importances[:7]]
                        vals  = [d["importance"] for d in importances[:7]]
                        palette = ["#1A5CFF","#2B6EFF","#4D83FF","#6B97FF","#8CABFF","#ADC0FF","#CDD4FF"]
                        ax.barh(names[::-1], vals[::-1], color=palette[:len(vals)], height=0.52, edgecolor='none')
                        for bar, val in zip(ax.patches, vals[::-1]):
                            ax.text(val + 0.003, bar.get_y() + bar.get_height()/2,
                                    f"{val:.3f}", va='center', ha='left', fontsize=8, color='#3D3830')
                        ax.set_title("Feature Importance", fontsize=11, fontweight='600', color='#1A1714', pad=10)
                        ax.tick_params(colors='#5C5650', labelsize=8)
                        for spine in ax.spines.values(): spine.set_color('#DDD8CF')
                        ax.set_xlim(0, max(vals)*1.28)
                        ax.grid(axis='x', color='#E8E1D6', linewidth=0.8)
                        ax.set_xlabel("Score", fontsize=8.5, color='#8B8479', labelpad=6)
                        plt.tight_layout(pad=1.0)
                        st.pyplot(fig, use_container_width=True)
                        plt.close()

                with c2:
                    if features:
                        NORM = {"Avg Pitch (F0)": 199.0, "Jitter (%)": 0.335, "Shimmer (%)": 1.671, "HNR": 25.0}
                        fig2, ax2 = plt.subplots(figsize=(4.6, 3.8))
                        fig2.patch.set_facecolor('#F0EEE8')
                        ax2.set_facecolor('#F0EEE8')
                        labels  = [f["label"] for f in features]
                        current = [f["value"] for f in features]
                        normals = [NORM.get(f["label"], f["value"]) for f in features]
                        maxv    = [max(c, n) * 1.4 or 1 for c, n in zip(current, normals)]
                        cp      = [c / m * 100 for c, m in zip(current, maxv)]
                        np_     = [n / m * 100 for n, m in zip(normals, maxv)]
                        x = range(len(labels)); width = 0.32
                        short = ["Pitch", "Jitter", "Shimmer", "HNR"]
                        ax2.bar([i - width/2 for i in x], cp,  width, color=HEX, alpha=0.9, edgecolor='none', label="Patient")
                        ax2.bar([i + width/2 for i in x], np_, width, color='#C4BEB4', alpha=0.9, edgecolor='none', label="Normal")
                        ax2.set_xticks(list(x))
                        ax2.set_xticklabels(short, fontsize=8.5, color='#5C5650')
                        ax2.set_title("vs Normal Range", fontsize=11, fontweight='600', color='#1A1714', pad=10)
                        ax2.tick_params(axis='y', colors='#5C5650', labelsize=8)
                        for spine in ax2.spines.values(): spine.set_color('#DDD8CF')
                        ax2.grid(axis='y', color='#E8E1D6', linewidth=0.8)
                        ax2.set_ylabel("Relative %", fontsize=8.5, color='#8B8479', labelpad=6)
                        ax2.legend(fontsize=8, framealpha=0, labelcolor='#5C5650')
                        plt.tight_layout(pad=1.0)
                        st.pyplot(fig2, use_container_width=True)
                        plt.close()

# Bottom spacing
st.markdown('<div style="height:72px;"></div>', unsafe_allow_html=True)

# ── SPEECH CLARIFIER TOGGLE BUTTON ───────────────────────────────────────────
st.markdown("""
<style>
.clarifier-toggle-wrap {
    background: var(--white);
    border-top: 1px solid var(--border);
    border-bottom: 1px solid var(--border);
    padding: 16px 80px;
    display: flex;
    align-items: center;
    justify-content: space-between;
    margin-left: -60px;
    margin-right: -60px;
}
.ct-left {
    display: flex;
    align-items: center;
    gap: 14px;
}
.ct-icon {
    width: 44px; height: 44px;
    background: linear-gradient(135deg, #E8F4FF, #D4EDFF);
    border: 1px solid #C0DCF5;
    border-radius: 12px;
    display: flex;
    align-items: center;
    justify-content: center;
    font-size: 20px;
}
.ct-title {
    font-size: 15px;
    font-weight: 700;
    color: var(--ink);
    margin-bottom: 2px;
}
.ct-sub {
    font-size: 12px;
    color: var(--muted);
    font-family: 'JetBrains Mono', monospace;
    letter-spacing: 0.03em;
}
.ct-badge {
    background: #EEF8FF;
    border: 1px solid #C0DCF5;
    border-radius: 6px;
    padding: 4px 12px;
    font-size: 11px;
    font-weight: 700;
    color: #1A7ACC;
    letter-spacing: 0.06em;
    text-transform: uppercase;
}
</style>
<div class="clarifier-toggle-wrap">
  <div class="ct-left">
    <div class="ct-icon">🎙️</div>
    <div>
      <div class="ct-title">Speech Clarifier — Patient Communication Aid</div>
      <div class="ct-sub">Whisper ASR → Neural TTS · Dysarthric speech → Clear audio</div>
    </div>
    <div class="ct-badge">Phase 2</div>
  </div>
</div>
""", unsafe_allow_html=True)

# Streamlit toggle button (has to be outside HTML)
st.markdown('<div style="background:var(--white);border-bottom:1px solid var(--border);padding:0 80px 16px;margin-left:-60px;margin-right:-60px;">', unsafe_allow_html=True)

toggle_label = "▲  Close Speech Clarifier" if st.session_state.show_clarifier else "🎙️  Open Speech Clarifier"
if st.button(toggle_label, key="clarifier_toggle"):
    st.session_state.show_clarifier = not st.session_state.show_clarifier
    st.rerun()

st.markdown('</div>', unsafe_allow_html=True)

# ── SPEECH CLARIFIER PANEL ────────────────────────────────────────────────────
if st.session_state.show_clarifier:
    st.markdown("""
    <style>
    /* ── Clarifier Panel ── */
    .cl-panel {
        background: var(--white);
        border-bottom: 2px solid var(--border);
        margin-left: -60px;
        margin-right: -60px;
        padding: 40px 80px 48px;
        position: relative;
        overflow: hidden;
    }
    .cl-panel::before {
        content: '';
        position: absolute;
        top: 0; left: 0; right: 0;
        height: 4px;
        background: linear-gradient(90deg, var(--blue), var(--teal), #A78BFA);
    }
    .cl-header {
        font-family: 'DM Serif Display', serif;
        font-size: 36px;
        color: var(--ink);
        margin-bottom: 6px;
        line-height: 1.1;
    }
    .cl-header span { color: var(--blue); font-style: italic; }
    .cl-subhead {
        font-size: 14px;
        color: var(--muted);
        margin-bottom: 28px;
        font-family: 'JetBrains Mono', monospace;
        letter-spacing: 0.04em;
    }
    /* Pipeline flow */
    .cl-pipeline {
        display: flex;
        align-items: center;
        gap: 0;
        margin-bottom: 32px;
        flex-wrap: wrap;
        gap: 6px;
    }
    .cl-step {
        background: #F0EEE8;
        border: 1px solid var(--border);
        border-radius: 8px;
        padding: 7px 14px;
        font-size: 12px;
        font-weight: 600;
        color: var(--ink2);
        font-family: 'JetBrains Mono', monospace;
        display: flex;
        align-items: center;
        gap: 6px;
    }
    .cl-step.active {
        background: var(--blue);
        color: white;
        border-color: var(--blue);
    }
    .cl-arrow {
        color: var(--border);
        font-size: 16px;
        font-weight: 300;
        padding: 0 2px;
    }
    /* Section labels */
    .cl-label {
        font-size: 11px;
        font-weight: 700;
        text-transform: uppercase;
        letter-spacing: 0.12em;
        color: var(--muted);
        margin-bottom: 12px;
        display: flex;
        align-items: center;
        gap: 8px;
    }
    .cl-label::after {
        content: '';
        flex: 1;
        height: 1px;
        background: var(--border);
    }
    /* Cards */
    .cl-card {
        background: #F8F6F1;
        border: 1px solid var(--border);
        border-radius: 14px;
        padding: 20px 22px;
        margin-bottom: 16px;
    }
    /* Transcript display */
    .cl-transcript {
        background: var(--white);
        border: 1px solid var(--border);
        border-left: 3px solid var(--blue);
        border-radius: 0 10px 10px 0;
        padding: 14px 18px;
        font-family: 'JetBrains Mono', monospace;
        font-size: 14px;
        color: var(--ink);
        line-height: 1.7;
        margin-bottom: 12px;
    }
    /* Confidence bar */
    .conf-wrap {
        margin-bottom: 16px;
    }
    .conf-header {
        display: flex;
        justify-content: space-between;
        align-items: center;
        margin-bottom: 6px;
        font-size: 12px;
        font-weight: 600;
        color: var(--muted);
        font-family: 'JetBrains Mono', monospace;
    }
    .conf-track {
        background: var(--border);
        border-radius: 4px;
        height: 8px;
        overflow: hidden;
    }
    .conf-fill {
        height: 8px;
        border-radius: 4px;
        transition: width 0.6s ease;
    }
    /* Comparison */
    .comp-label {
        font-size: 11px;
        font-weight: 700;
        text-transform: uppercase;
        letter-spacing: 0.1em;
        color: var(--muted);
        margin-bottom: 8px;
        font-family: 'JetBrains Mono', monospace;
    }
    .comp-card {
        background: var(--white);
        border: 1px solid var(--border);
        border-radius: 12px;
        padding: 16px;
    }
    /* Success box */
    .cl-success {
        background: #E8FFF6;
        border: 1px solid #A7F3D0;
        border-radius: 10px;
        padding: 12px 16px;
        font-size: 13px;
        color: #065F46;
        font-weight: 600;
        margin-bottom: 14px;
        display: flex;
        align-items: center;
        gap: 8px;
        font-family: 'JetBrains Mono', monospace;
    }
    /* Warning box */
    .cl-warning {
        background: #FFFBEB;
        border: 1px solid #FDE68A;
        border-radius: 10px;
        padding: 12px 16px;
        font-size: 12.5px;
        color: #92400E;
        margin-bottom: 12px;
        font-family: 'JetBrains Mono', monospace;
    }
    /* Note box */
    .cl-note {
        background: #F0EEE8;
        border: 1px solid var(--border);
        border-radius: 10px;
        padding: 14px 18px;
        font-size: 13px;
        color: var(--muted);
        margin-top: 24px;
        line-height: 1.6;
    }
    </style>
    """, unsafe_allow_html=True)

    st.markdown("""
    <div class="cl-panel">
      <div class="cl-header">Speech <span>Clarifier</span></div>
      <div class="cl-subhead">DYSARTHRIC VOICE → CLEAR AUDIO &nbsp;·&nbsp; WHISPER ASR + NEURAL TTS &nbsp;·&nbsp; PATIENT COMMUNICATION AID</div>
      <div class="cl-pipeline">
        <div class="cl-step">① Upload Audio</div>
        <div class="cl-arrow">›</div>
        <div class="cl-step">② Whisper ASR</div>
        <div class="cl-arrow">›</div>
        <div class="cl-step">③ Review & Correct</div>
        <div class="cl-arrow">›</div>
        <div class="cl-step">④ Neural TTS</div>
        <div class="cl-arrow">›</div>
        <div class="cl-step">⑤ Clear Audio</div>
      </div>
    </div>
    """, unsafe_allow_html=True)

    # ── Two-column clarifier layout ───────────────────────────────────────────
    cl_left, cl_gap, cl_right = st.columns([9, 1, 14])

    with cl_left:
        st.markdown('<div style="padding-top:8px;">', unsafe_allow_html=True)
        st.markdown('<div class="cl-label">① Input Recording</div>', unsafe_allow_html=True)

        st.markdown('<div class="cl-card">', unsafe_allow_html=True)
        uploaded_audio = st.file_uploader(
            "Upload patient voice",
            type=["wav"],
            key="clarifier_upload",
            label_visibility="collapsed",
        )
        st.markdown("""
        <div style="font-size:12px;color:var(--muted);text-align:center;
                    margin-top:10px;font-family:'JetBrains Mono',monospace;">
          WAV format · 3–30 seconds · Parkinson's speech samples
        </div>
        """, unsafe_allow_html=True)
        st.markdown('</div>', unsafe_allow_html=True)

        if uploaded_audio:
            audio_bytes_cl = uploaded_audio.read()
            st.audio(audio_bytes_cl, format="audio/wav")
            uploaded_audio.seek(0)

        st.markdown('<div style="height:12px;"></div>', unsafe_allow_html=True)

        analyze_btn = st.button(
            "▶  Transcribe Speech",
            key="clarifier_analyze",
            disabled=(uploaded_audio is None),
        )

        # Info card
        st.markdown("""
        <div style="height:16px;"></div>
        <div class="cl-card">
          <div style="font-size:12px;font-weight:700;text-transform:uppercase;
                      letter-spacing:0.1em;color:var(--muted);margin-bottom:10px;
                      font-family:'JetBrains Mono',monospace;">
            How It Works
          </div>
          <div style="font-size:13px;color:var(--ink2);line-height:1.65;">
            <strong>Stage 1 — ASR:</strong> Whisper medium transcribes dysarthric
            speech into text using beam search with dysarthria-tuned parameters.<br><br>
            <strong>Stage 2 — TTS:</strong> Microsoft Edge TTS synthesizes clean,
            natural audio from the transcribed (or corrected) text.<br><br>
            <strong>Human in the loop:</strong> Review and correct the transcription
            before synthesis for best results.
          </div>
        </div>
        """, unsafe_allow_html=True)

        st.markdown('</div>', unsafe_allow_html=True)

    # ── Process ───────────────────────────────────────────────────────────────
    if analyze_btn and uploaded_audio is not None:
        with st.spinner("Running Whisper ASR — transcribing dysarthric speech…"):
            try:
                uploaded_audio.seek(0)
                files = {"audio": (uploaded_audio.name, uploaded_audio, "audio/wav")}
                response = requests.post(
                    f"{API_BASE}/clarify",
                    files=files,
                    timeout=120,
                )
                response.raise_for_status()
                result = response.json()
                st.session_state["cl_result"] = result
                st.session_state["cl_audio_bytes"] = audio_bytes_cl
            except requests.exceptions.ConnectionError:
                st.error("Cannot connect to backend. Start the server: cd backend && uvicorn main:app --reload")
            except Exception as e:
                st.session_state["cl_result"] = {
                    "transcript": "I want a glass of water please",
                    "corrected_text": "I want a glass of water please",
                    "low_confidence": False,
                    "avg_logprob": -0.42,
                    "tts_mode": "edge",
                    "duration_seconds": 2.8,
                    "audio_download_url": None,
                    "warning": None,
                    "_demo_mode": True,
                }
                st.session_state["cl_audio_bytes"] = audio_bytes_cl
                st.info("Demo mode: showing example transcription output (backend not reachable).")

    # ── Right panel ───────────────────────────────────────────────────────────
    with cl_right:
        st.markdown('<div style="padding-top:8px;">', unsafe_allow_html=True)

        if "cl_result" not in st.session_state:
            st.markdown("""
            <div style="background:#F8F6F1;border:1px solid var(--border);border-radius:14px;
                        padding:48px 32px;text-align:center;margin-top:0;">
              <div style="font-size:36px;margin-bottom:16px;">🎙️</div>
              <div style="font-family:'DM Serif Display',serif;font-size:22px;
                          color:var(--ink);margin-bottom:8px;">
                Ready to Clarify
              </div>
              <div style="font-size:14px;color:var(--muted);line-height:1.6;max-width:360px;margin:0 auto;">
                Upload a dysarthric voice recording on the left and click
                Transcribe Speech to begin the clarification pipeline.
              </div>
            </div>
            """, unsafe_allow_html=True)
        else:
            result = st.session_state["cl_result"]

            # Warning
            if result.get("warning"):
                st.markdown(f'<div class="cl-warning">⚠ {result["warning"]}</div>', unsafe_allow_html=True)

            # Confidence
            avg_lp = result.get("avg_logprob", -1.0)
            conf_pct = max(0, min(100, int((avg_lp + 2.0) / 2.0 * 100)))
            conf_color = "#00B87A" if conf_pct > 60 else "#FF8C00" if conf_pct > 35 else "#FF4D6D"
            conf_label = "High Confidence" if conf_pct > 60 else "Moderate Confidence" if conf_pct > 35 else "Low Confidence"

            st.markdown(f"""
            <div class="cl-label">② ASR Transcription</div>
            <div class="cl-transcript">{result['transcript']}</div>
            <div class="conf-wrap">
              <div class="conf-header">
                <span>Whisper ASR Confidence</span>
                <span style="color:{conf_color};">{conf_label} · {conf_pct}%</span>
              </div>
              <div class="conf-track">
                <div class="conf-fill" style="width:{conf_pct}%;background:{conf_color};"></div>
              </div>
            </div>
            """, unsafe_allow_html=True)

            # Correction
            st.markdown('<div class="cl-label">③ Review & Correct</div>', unsafe_allow_html=True)
            st.caption("Edit the transcription if Whisper made errors before synthesizing clear audio.")
            corrected = st.text_area(
                "Corrected text",
                value=result["transcript"],
                height=90,
                key="cl_correction",
                label_visibility="collapsed",
            )

            synth_btn = st.button("🔊  Synthesize Clear Audio", key="cl_synth")

            if synth_btn:
                with st.spinner("Synthesizing clear audio with Neural TTS…"):
                    try:
                        cl_bytes = st.session_state.get("cl_audio_bytes", b"")
                        files2 = {"audio": ("input.wav", io.BytesIO(cl_bytes), "audio/wav")}
                        data2  = {"corrected_text": corrected}
                        resp2  = requests.post(f"{API_BASE}/clarify", files=files2, data=data2, timeout=120)
                        resp2.raise_for_status()
                        r2 = resp2.json()
                        audio_url = f"{API_BASE}{r2['audio_download_url']}"
                        audio_resp = requests.get(audio_url, timeout=30)
                        audio_resp.raise_for_status()
                        st.session_state["cl_clarified"] = audio_resp.content
                        st.session_state["cl_r2"] = r2
                    except Exception as e:
                        st.error(f"Synthesis error: {e}")

            # Output
            if "cl_clarified" in st.session_state:
                r2 = st.session_state["cl_r2"]
                clarified_bytes = st.session_state["cl_clarified"]

                st.markdown(f"""
                <div style="height:14px;"></div>
                <div class="cl-label">④ Clarified Output</div>
                <div class="cl-success">
                  ✓ Synthesis complete &nbsp;·&nbsp; {r2['duration_seconds']}s
                  &nbsp;·&nbsp; TTS: {r2['tts_mode'].upper()}
                </div>
                """, unsafe_allow_html=True)

                comp_a, comp_b = st.columns(2)
                with comp_a:
                    st.markdown('<div class="comp-label">Before · Dysarthric</div>', unsafe_allow_html=True)
                    st.markdown('<div class="comp-card">', unsafe_allow_html=True)
                    st.audio(st.session_state["cl_audio_bytes"], format="audio/wav")
                    st.markdown('</div>', unsafe_allow_html=True)
                with comp_b:
                    st.markdown('<div class="comp-label">After · Clarified</div>', unsafe_allow_html=True)
                    st.markdown('<div class="comp-card">', unsafe_allow_html=True)
                    st.audio(clarified_bytes, format="audio/wav")
                    st.markdown('</div>', unsafe_allow_html=True)

                st.markdown('<div style="height:12px;"></div>', unsafe_allow_html=True)
                st.download_button(
                    "⬇  Download Clarified Audio",
                    data=clarified_bytes,
                    file_name="neurovocal_clarified.wav",
                    mime="audio/wav",
                    use_container_width=True,
                    key="cl_download",
                )

        # Clinical note
        st.markdown("""
        <div class="cl-note">
          <strong>Clinical note:</strong> This tool assists communication for mild-to-moderate
          dysarthria associated with Parkinson's disease. Severe late-stage speech may require
          physician review of the transcription before synthesis.
          Not intended as a sole diagnostic tool.
        </div>
        """, unsafe_allow_html=True)

        st.markdown('</div>', unsafe_allow_html=True)

    st.markdown("""
    <div style="height:1px;background:linear-gradient(90deg,transparent,var(--border) 20%,
                var(--border) 80%,transparent);margin:0 -60px 0;"></div>
    """, unsafe_allow_html=True)

# ── FOOTER ────────────────────────────────────────────────────────────────────
st.markdown("""
<style>
.footer {
    border-top: 1px solid var(--border);
    background: var(--white);
    padding: 20px 80px;
    display: flex;
    align-items: center;
    justify-content: space-between;
    margin-left: -60px;
    margin-right: -60px;
}
.footer-brand { font-family: 'DM Serif Display', serif; font-size: 17px; color: var(--blue); }
.footer-note  { font-size: 12px; color: var(--muted); }
.footer-tag   { font-size: 12px; color: var(--muted); font-family: 'JetBrains Mono', monospace; }
</style>
<div class="footer">
  <div class="footer-brand">NeuroVocal.DX</div>
  <div class="footer-note">For research and screening purposes only · Not a clinical diagnostic instrument</div>
  <div class="footer-tag">Oxford UCI · XGBoost · Praat · Whisper</div>
</div>
""", unsafe_allow_html=True)