"""
frontend/clarifier_ui.py
NeuroVocal.DX — Speech Clarifier
No demo fallback. No hardcoded text. Fails loudly if backend is down.
Run: streamlit run clarifier_ui.py --server.port 8502
"""

import io
import requests
import numpy as np
import streamlit as st
import plotly.graph_objects as go

API_BASE = "http://localhost:8000"


def render_waveform(audio_bytes: bytes, title: str, color: str = "#1A5CFF"):
    try:
        import soundfile as sf
        audio_array, samplerate = sf.read(io.BytesIO(audio_bytes))
        if len(audio_array) > 5000:
            step = len(audio_array) // 5000
            audio_array = audio_array[::step]
        time_axis = np.linspace(0, len(audio_array) / samplerate, num=len(audio_array))
        fig = go.Figure()
        fig.add_trace(go.Scatter(
            x=time_axis,
            y=audio_array if audio_array.ndim == 1 else audio_array[:, 0],
            mode="lines",
            line=dict(color=color, width=1.2),
            fill="tozeroy",
            fillcolor=f"{color}18",
        ))
        fig.update_layout(
            title=dict(text=title, font=dict(size=12, color="#9B9488", family="Syne")),
            paper_bgcolor="rgba(250,247,242,0)",
            plot_bgcolor="#F7F4EF",
            margin=dict(l=0, r=0, t=36, b=0),
            height=120,
            xaxis=dict(title="Time (s)", color="#9B9488", gridcolor="#E8E1D6",
                       showgrid=True, title_font=dict(size=10)),
            yaxis=dict(title="Amp", color="#9B9488", gridcolor="#E8E1D6",
                       showgrid=True, zeroline=True, zerolinecolor="#DDD8CF",
                       title_font=dict(size=10)),
            showlegend=False,
        )
        st.plotly_chart(fig, use_container_width=True)
    except Exception as e:
        st.caption(f"Waveform unavailable: {e}")


def render_confidence_bar(avg_logprob: float):
    confidence_pct = max(0, min(100, int((avg_logprob + 2.0) / 2.0 * 100)))
    color = "#00B87A" if confidence_pct > 60 else "#FF8C00" if confidence_pct > 35 else "#FF4D6D"
    label = "High Confidence" if confidence_pct > 60 else "Moderate Confidence" if confidence_pct > 35 else "Low Confidence"
    st.markdown(f"""
    <div style="margin:10px 0 14px;">
      <div style="display:flex;justify-content:space-between;font-size:12px;
                  font-weight:600;margin-bottom:5px;">
        <span style="color:#9B9488;letter-spacing:0.05em;">Whisper ASR Confidence</span>
        <span style="color:{color};">{label} · {confidence_pct}%</span>
      </div>
      <div style="background:#E8E1D6;border-radius:4px;height:6px;overflow:hidden;">
        <div style="background:{color};width:{confidence_pct}%;height:6px;
                    border-radius:4px;transition:width 0.6s ease;"></div>
      </div>
    </div>
    """, unsafe_allow_html=True)


def render():
    st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Syne:wght@400;500;600;700;800&family=DM+Serif+Display:ital@0;1&family=JetBrains+Mono:wght@400;500&display=swap');
:root{--cream:#FAF7F2;--white:#FFFFFF;--ink:#0F0D0A;--ink2:#3D3830;--muted:#9B9488;
      --border:#E8E1D6;--blue:#1A5CFF;--teal:#00C9A7;--green:#00B87A;--amber:#FF8C00;--coral:#FF4D6D;}
html,body,[class*="css"]{font-family:'Syne',sans-serif!important;background-color:var(--cream)!important;color:var(--ink);}
.stApp{background-color:var(--cream)!important;}
#MainMenu,footer,header{visibility:hidden;}
.block-container{padding:0 60px!important;max-width:100%!important;}

.cl-navbar{display:flex;align-items:center;justify-content:space-between;
           padding:16px 60px;border-bottom:1px solid var(--border);
           margin-bottom:36px;margin-left:-60px;margin-right:-60px;
           background:rgba(250,247,242,0.95);backdrop-filter:blur(8px);}
.cl-brand{font-family:'DM Serif Display',serif;font-size:20px;color:var(--ink);}
.cl-brand span{color:var(--blue);font-style:italic;}
.cl-tag{background:#FFF4E0;border:1px solid #FED7AA;color:#92400E;border-radius:20px;
        padding:5px 14px;font-size:11px;font-weight:700;letter-spacing:0.08em;text-transform:uppercase;}

.cl-hero{margin-bottom:36px;}
.cl-hero-badge{display:inline-flex;align-items:center;gap:7px;background:white;
               border:1px solid var(--border);border-radius:6px;padding:5px 13px;
               font-size:10.5px;font-weight:700;color:var(--muted);letter-spacing:0.1em;
               text-transform:uppercase;margin-bottom:18px;}
.cl-dot{width:6px;height:6px;background:#FF8C00;border-radius:50%;}
.cl-hero-h1{font-family:'DM Serif Display',serif;font-size:52px;font-weight:400;
            line-height:1.0;letter-spacing:-1.5px;color:var(--ink);margin-bottom:14px;}
.cl-hero-h1 .acc{color:var(--blue);font-style:italic;}
.cl-hero-h1 .amb{color:var(--amber);}
.cl-hero-desc{font-size:16px;color:var(--ink2);line-height:1.65;max-width:560px;margin-bottom:22px;}
.cl-pipeline{display:flex;align-items:center;gap:8px;flex-wrap:wrap;}
.cl-step{background:white;border:1px solid var(--border);border-radius:8px;
         padding:7px 14px;font-size:12px;font-weight:600;color:var(--ink2);}
.cl-arrow{color:var(--border);font-size:14px;font-weight:700;}

.cl-card{background:var(--white);border:1px solid var(--border);border-radius:14px;
         padding:22px;box-shadow:0 2px 12px rgba(0,0,0,0.04);margin-bottom:14px;
         position:relative;overflow:hidden;}
.cl-card-accent::before{content:'';position:absolute;top:0;left:0;right:0;height:3px;
                         background:linear-gradient(90deg,var(--amber),var(--blue));}
.cl-card-title{font-size:10.5px;font-weight:700;text-transform:uppercase;letter-spacing:0.12em;
               color:var(--muted);margin-bottom:12px;display:flex;align-items:center;gap:8px;}
.cl-card-title::after{content:'';flex:1;height:1px;background:var(--border);}

.cl-transcript{background:#F0EEE8;border:1px solid var(--border);border-left:3px solid var(--blue);
               border-radius:0 10px 10px 0;padding:14px 18px;
               font-family:'JetBrains Mono',monospace;font-size:14px;
               color:var(--ink);line-height:1.7;margin:8px 0;}
.cl-warn{background:#FFF4E0;border:1px solid #FED7AA;border-radius:8px;
         padding:10px 16px;color:#92400E;font-size:12.5px;margin:8px 0;}
.cl-error{background:#FFF0F3;border:1px solid #FECACA;border-radius:8px;
          padding:12px 16px;color:#DC2626;font-size:13px;margin:8px 0;font-weight:500;}
.cl-success{background:#E8FFF6;border:1px solid #A7F3D0;border-radius:8px;
            padding:10px 16px;color:#065F46;font-size:12.5px;margin:8px 0;font-weight:600;}
.audio-label{font-size:11px;font-weight:700;text-transform:uppercase;
             letter-spacing:0.1em;color:var(--muted);margin-bottom:6px;}

.stButton>button{background:var(--blue)!important;color:white!important;border:none!important;
                 border-radius:10px!important;font-size:14px!important;font-weight:700!important;
                 font-family:'Syne',sans-serif!important;padding:12px 28px!important;
                 width:100%!important;letter-spacing:0.04em!important;text-transform:uppercase!important;
                 box-shadow:0 4px 16px rgba(26,92,255,0.25)!important;transition:all 0.2s!important;}
.stButton>button:hover{background:#0A3FCC!important;transform:translateY(-1px)!important;}
.stButton>button:disabled{background:#E0DDD8!important;box-shadow:none!important;
                           color:#A8A29E!important;transform:none!important;}
.stDownloadButton>button{background:var(--green)!important;color:white!important;
                          border:none!important;border-radius:10px!important;font-size:14px!important;
                          font-weight:700!important;font-family:'Syne',sans-serif!important;
                          padding:12px 28px!important;width:100%!important;
                          box-shadow:0 4px 16px rgba(0,184,122,0.25)!important;}
[data-testid="stFileUploader"]{background:var(--white);border:1.5px dashed var(--border);
                                border-radius:12px;transition:all 0.2s;}
[data-testid="stFileUploader"]:hover{border-color:var(--blue);}
.stTextArea textarea{background:#F0EEE8!important;border:1px solid var(--border)!important;
                     border-radius:10px!important;font-family:'JetBrains Mono',monospace!important;
                     font-size:13px!important;color:var(--ink)!important;}
[data-testid="stHorizontalBlock"]{padding:0!important;gap:0!important;
                                   flex-wrap:nowrap!important;align-items:flex-start!important;}
[data-testid="column"]{min-width:0!important;}
.cl-footer{margin-top:40px;padding:20px 60px;border-top:1px solid var(--border);
           font-size:12px;color:var(--muted);text-align:center;
           margin-left:-60px;margin-right:-60px;background:var(--white);}
::-webkit-scrollbar{width:5px;}
::-webkit-scrollbar-track{background:var(--cream);}
::-webkit-scrollbar-thumb{background:var(--border);border-radius:3px;}
</style>""", unsafe_allow_html=True)

    # ── Navbar ────────────────────────────────────────────────────────────────
    st.markdown("""
<div class="cl-navbar">
  <div class="cl-brand">NeuroVocal<span>.DX</span></div>
  <div class="cl-tag">🎙️ Patient Communication Tool</div>
</div>""", unsafe_allow_html=True)

    # ── Hero ──────────────────────────────────────────────────────────────────
    st.markdown("""
<div class="cl-hero">
  <div class="cl-hero-badge"><div class="cl-dot"></div>Communication Aid · Parkinson's Speech Support</div>
  <div class="cl-hero-h1">Make Your Voice<br><span class="acc">Heard</span> <span class="amb">Clearly.</span></div>
  <div class="cl-hero-desc">Upload a voice recording. AI transcribes your speech and converts it into clear, natural audio — so your words are understood exactly as you intend.</div>
  <div class="cl-pipeline">
    <div class="cl-step">🎙️ Upload</div><div class="cl-arrow">→</div>
    <div class="cl-step">🤖 Transcribe</div><div class="cl-arrow">→</div>
    <div class="cl-step">✏️ Review</div><div class="cl-arrow">→</div>
    <div class="cl-step">🔊 Synthesize</div><div class="cl-arrow">→</div>
    <div class="cl-step">✅ Clear Audio</div>
  </div>
</div>""", unsafe_allow_html=True)

    left_col, gap_col, right_col = st.columns([9, 1, 11])

    # ── LEFT PANEL ────────────────────────────────────────────────────────────
    with left_col:
        st.markdown('<div class="cl-card cl-card-accent"><div class="cl-card-title">① Upload Recording</div>', unsafe_allow_html=True)

        uploaded_audio = st.file_uploader(
            label="voice", type=["wav"],
            key="cl_audio", label_visibility="collapsed",
        )
        st.markdown(
            '<div style="font-size:12px;color:#9B9488;text-align:center;margin-top:8px;">'
            'WAV format · 3–30 seconds recommended</div></div>',
            unsafe_allow_html=True,
        )

        audio_bytes = None
        if uploaded_audio:
            audio_bytes = uploaded_audio.read()
            uploaded_audio.seek(0)
            st.markdown('<div class="cl-card"><div class="cl-card-title">Waveform Preview</div>', unsafe_allow_html=True)
            st.audio(audio_bytes, format="audio/wav")
            render_waveform(audio_bytes, "Your Voice", "#1A5CFF")
            st.markdown('</div>', unsafe_allow_html=True)

        with st.expander("🎙️ Voice Reference (optional — XTTS voice cloning only)"):
            st.markdown('<div style="font-size:12.5px;color:#9B9488;margin-bottom:8px;">Upload 3–10 seconds of your clearest speech to preserve your voice identity.</div>', unsafe_allow_html=True)
            reference_voice = st.file_uploader("ref", type=["wav"], key="cl_ref", label_visibility="collapsed")

        st.markdown('<div style="height:10px;"></div>', unsafe_allow_html=True)

        transcribe_btn = st.button(
            "🤖  Transcribe Speech",
            disabled=(uploaded_audio is None),
            key="btn_transcribe",
        )

        st.markdown("""
<div class="cl-card" style="margin-top:14px;">
  <div class="cl-card-title">How It Works</div>
  <div style="font-size:13px;color:#3D3830;line-height:1.8;">
    <div style="padding:5px 0;border-bottom:1px solid #F0EDE8;"><strong style="color:#1A5CFF;">①</strong> Upload your WAV voice recording</div>
    <div style="padding:5px 0;border-bottom:1px solid #F0EDE8;"><strong style="color:#1A5CFF;">②</strong> Whisper AI transcribes what you said</div>
    <div style="padding:5px 0;border-bottom:1px solid #F0EDE8;"><strong style="color:#1A5CFF;">③</strong> Review and correct any errors</div>
    <div style="padding:5px 0;"><strong style="color:#1A5CFF;">④</strong> Get clear synthesized audio to play or download</div>
  </div>
</div>""", unsafe_allow_html=True)

    # ── TRANSCRIBE ────────────────────────────────────────────────────────────
    if transcribe_btn and uploaded_audio is not None:
        # Clear previous results
        for key in ["cl_result", "cl_audio_bytes", "cl_clarified", "cl_clarified_result", "cl_error"]:
            st.session_state.pop(key, None)

        with st.spinner("Transcribing with Whisper AI — this takes 10–30 seconds…"):
            try:
                uploaded_audio.seek(0)
                files = {"audio": (uploaded_audio.name, uploaded_audio, "audio/wav")}

                ref = st.session_state.get("cl_ref")
                if ref:
                    ref.seek(0)
                    files["reference_voice"] = (ref.name, ref, "audio/wav")

                resp = requests.post(
                    f"{API_BASE}/clarify",
                    files=files,
                    timeout=180,
                )
                resp.raise_for_status()
                data = resp.json()

                if data.get("status") == "no_speech":
                    st.session_state["cl_error"] = data.get(
                        "error",
                        "No speech detected. Try a longer recording in a quieter environment."
                    )
                else:
                    st.session_state["cl_result"]      = data
                    st.session_state["cl_audio_bytes"] = audio_bytes

            except requests.exceptions.ConnectionError:
                st.session_state["cl_error"] = (
                    f"Cannot connect to backend at {API_BASE}.\n"
                    "Make sure you ran: cd backend && uvicorn main:app --reload"
                )
            except requests.exceptions.Timeout:
                st.session_state["cl_error"] = (
                    "Request timed out. Whisper is still loading or processing. "
                    "Wait 30 seconds and try again."
                )
            except Exception as e:
                st.session_state["cl_error"] = f"Error: {str(e)}"

    # ── RIGHT PANEL ───────────────────────────────────────────────────────────
    with right_col:

        # ── Error state ───────────────────────────────────────────────────────
        if "cl_error" in st.session_state:
            st.markdown(f"""
<div style="background:#FFF0F3;border:1px solid #FECACA;border-radius:14px;
            padding:32px;text-align:center;box-shadow:0 2px 12px rgba(0,0,0,0.04);">
  <div style="font-size:36px;margin-bottom:14px;">⚠️</div>
  <div style="font-size:15px;font-weight:700;color:#DC2626;margin-bottom:10px;">Transcription Failed</div>
  <div style="font-size:13.5px;color:#78716C;line-height:1.65;max-width:400px;margin:0 auto;white-space:pre-wrap;">
    {st.session_state["cl_error"]}
  </div>
  <div style="margin-top:20px;font-size:12px;color:#A8A29E;">
    You can still use the <strong>Manual Mode</strong> below to type your message and synthesize it directly.
  </div>
</div>""", unsafe_allow_html=True)

            st.markdown('<div style="height:16px;"></div>', unsafe_allow_html=True)

            # Manual mode always available as fallback
            st.markdown('<div class="cl-card"><div class="cl-card-title">Manual Mode — Type Your Message</div>', unsafe_allow_html=True)
            st.markdown('<div style="font-size:12.5px;color:#9B9488;margin-bottom:10px;">Skip ASR entirely. Type what you want to say and synthesize it directly.</div>', unsafe_allow_html=True)
            manual_text = st.text_area("Type your message", placeholder="e.g. I would like a glass of water please", height=90, key="manual_text_error", label_visibility="collapsed")
            if st.button("🔊  Synthesize This Text", key="btn_manual_error"):
                if manual_text and manual_text.strip():
                    with st.spinner("Synthesizing…"):
                        try:
                            resp = requests.post(
                                f"{API_BASE}/clarify/synthesize",
                                data={"text": manual_text.strip()},
                                timeout=60,
                            )
                            resp.raise_for_status()
                            r2 = resp.json()
                            ar = requests.get(f"{API_BASE}{r2['audio_download_url']}", timeout=30)
                            ar.raise_for_status()
                            st.session_state["cl_manual_audio"] = ar.content
                        except Exception as e:
                            st.error(f"Synthesis failed: {e}")

            if "cl_manual_audio" in st.session_state:
                st.audio(st.session_state["cl_manual_audio"], format="audio/wav")
                st.download_button("⬇  Download", data=st.session_state["cl_manual_audio"],
                                   file_name="neurovocal_clarified.wav", mime="audio/wav",
                                   use_container_width=True, key="dl_manual_error")
            st.markdown('</div>', unsafe_allow_html=True)

        # ── Empty state ───────────────────────────────────────────────────────
        elif "cl_result" not in st.session_state:
            st.markdown("""
<div style="background:#FFFFFF;border:1px solid #E8E1D6;border-radius:14px;
            padding:56px 32px;text-align:center;box-shadow:0 2px 12px rgba(0,0,0,0.04);">
  <div style="font-size:44px;margin-bottom:18px;">🎙️</div>
  <div style="font-family:'DM Serif Display',serif;font-size:24px;color:#0F0D0A;margin-bottom:10px;">Ready to Listen</div>
  <div style="font-size:14px;color:#9B9488;line-height:1.65;max-width:300px;margin:0 auto;">
    Upload a WAV recording on the left and click <strong>Transcribe Speech</strong> to begin.
  </div>
  <div style="display:grid;grid-template-columns:1fr 1fr;gap:10px;margin-top:28px;text-align:left;">
    <div style="background:#F7F4EF;border:1px solid #E8E1D6;border-radius:8px;padding:12px 14px;font-size:12px;color:#3D3830;">
      <div style="font-size:18px;margin-bottom:5px;">🤖</div>Whisper AI Transcription
    </div>
    <div style="background:#F7F4EF;border:1px solid #E8E1D6;border-radius:8px;padding:12px 14px;font-size:12px;color:#3D3830;">
      <div style="font-size:18px;margin-bottom:5px;">✏️</div>Human Review Step
    </div>
    <div style="background:#F7F4EF;border:1px solid #E8E1D6;border-radius:8px;padding:12px 14px;font-size:12px;color:#3D3830;">
      <div style="font-size:18px;margin-bottom:5px;">🔊</div>Neural TTS Output
    </div>
    <div style="background:#F7F4EF;border:1px solid #E8E1D6;border-radius:8px;padding:12px 14px;font-size:12px;color:#3D3830;">
      <div style="font-size:18px;margin-bottom:5px;">⬇️</div>Download Clear Audio
    </div>
  </div>
</div>""", unsafe_allow_html=True)

        # ── Results ───────────────────────────────────────────────────────────
        else:
            result = st.session_state["cl_result"]

            # ASR result
            st.markdown('<div class="cl-card"><div class="cl-card-title">② ASR Transcription Result</div>', unsafe_allow_html=True)

            if result.get("hallucinated"):
                st.markdown(
                    '<div class="cl-error">⚠ Whisper could not reliably transcribe this recording. '
                    'The transcription below may be incorrect. Please edit it before synthesizing.</div>',
                    unsafe_allow_html=True,
                )
            elif result.get("warning"):
                st.markdown(f'<div class="cl-warn">⚠ {result["warning"]}</div>', unsafe_allow_html=True)

            if result.get("transcript"):
                st.markdown(
                    f'<div class="cl-transcript">"{result["transcript"]}"</div>',
                    unsafe_allow_html=True,
                )
            else:
                st.markdown(
                    '<div class="cl-transcript" style="color:#A8A29E;font-style:italic;">'
                    'No transcript — please type your message in the correction box below.</div>',
                    unsafe_allow_html=True,
                )

            render_confidence_bar(result.get("avg_logprob", -2.0))
            st.markdown('</div>', unsafe_allow_html=True)

            # Correction + synthesis
            st.markdown('<div class="cl-card"><div class="cl-card-title">③ Review & Correct · Then Synthesize</div>', unsafe_allow_html=True)
            st.markdown(
                '<div style="font-size:12.5px;color:#9B9488;margin-bottom:10px;">'
                'Edit the transcription if anything is wrong. Or type your message from scratch.</div>',
                unsafe_allow_html=True,
            )

            corrected = st.text_area(
                "Correction",
                value=result.get("transcript", ""),
                height=90,
                key="corrected_input",
                placeholder="Type your message here…",
                label_visibility="collapsed",
            )

            synthesize_btn = st.button("🔊  Synthesize Clear Audio", key="btn_synthesize")
            st.markdown('</div>', unsafe_allow_html=True)

            if synthesize_btn:
                if not corrected or not corrected.strip():
                    st.error("Please type or correct the transcription before synthesizing.")
                else:
                    with st.spinner("Synthesizing clear audio…"):
                        try:
                            ab     = st.session_state["cl_audio_bytes"]
                            files2 = {"audio": ("input.wav", io.BytesIO(ab), "audio/wav")}
                            data2  = {"corrected_text": corrected.strip()}
                            resp2  = requests.post(
                                f"{API_BASE}/clarify",
                                files=files2, data=data2,
                                timeout=120,
                            )
                            resp2.raise_for_status()
                            r2 = resp2.json()

                            if r2.get("status") == "no_speech":
                                st.error(r2.get("error", "Synthesis failed."))
                            else:
                                ar = requests.get(f"{API_BASE}{r2['audio_download_url']}", timeout=30)
                                ar.raise_for_status()
                                st.session_state["cl_clarified"]        = ar.content
                                st.session_state["cl_clarified_result"] = r2

                        except Exception as e:
                            st.error(f"Synthesis failed: {e}")

            # Output
            if "cl_clarified" in st.session_state:
                r2 = st.session_state["cl_clarified_result"]
                cb = st.session_state["cl_clarified"]

                st.markdown('<div class="cl-card"><div class="cl-card-title">④ Clarified Audio Output</div>', unsafe_allow_html=True)
                st.markdown(
                    f'<div class="cl-success">✓ Done · {r2["duration_seconds"]}s · {r2["tts_mode"].upper()}</div>',
                    unsafe_allow_html=True,
                )

                c1, c2 = st.columns(2, gap="medium")
                with c1:
                    st.markdown('<div class="audio-label">Original</div>', unsafe_allow_html=True)
                    st.audio(st.session_state["cl_audio_bytes"], format="audio/wav")
                with c2:
                    st.markdown('<div class="audio-label">Clarified</div>', unsafe_allow_html=True)
                    st.audio(cb, format="audio/wav")

                st.markdown('<div style="height:8px;"></div>', unsafe_allow_html=True)
                render_waveform(cb, "Clarified Speech", "#00C9A7")

                st.download_button(
                    "⬇  Download Clarified Audio",
                    data=cb,
                    file_name="neurovocal_clarified.wav",
                    mime="audio/wav",
                    use_container_width=True,
                    key="btn_download",
                )
                st.markdown('</div>', unsafe_allow_html=True)

    # ── Footer ────────────────────────────────────────────────────────────────
    st.markdown("""
<div class="cl-footer">
  NeuroVocal.DX · Speech Clarifier · Patient Communication Aid<br>
  <span style="font-size:11px;">Powered by OpenAI Whisper + Edge TTS · For communication assistance only</span>
</div>""", unsafe_allow_html=True)


if __name__ == "__main__":
    st.set_page_config(
        page_title="NeuroVocal.DX — Speech Clarifier",
        page_icon="🎙️",
        layout="wide",
        initial_sidebar_state="collapsed",
    )
    render()