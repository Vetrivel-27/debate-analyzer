# app/dashboard.py
import os
import sys
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import streamlit as st
import requests
import numpy as np
import io
import wave
import os
from dotenv import load_dotenv
load_dotenv()

API_URL = "http://localhost:8000"

st.set_page_config(
    page_title="Debate Analyzer",
    page_icon="🎯",
    layout="wide",
)

st.title("Debate Analyzer")
st.caption(
    "Real-time argument mining, stance detection, "
    "and counter-suggestion generation"
)

# ── Sidebar ────────────────────────────────────────────────────────────────────
with st.sidebar:
    st.header("Debate Settings")
    
    # Speaker Setup
    st.subheader("Speakers")
    name1 = st.text_input("Speaker 1 Name", value="Speaker A")
    name2 = st.text_input("Speaker 2 Name", value="Speaker B")
    
    speaker = st.radio(
        "Who is speaking?",
        options=[name1, name2],
        index=0,
        horizontal=True,
        help="Select the current speaker before recording or analyzing text."
    )
    
    st.divider()
    if "current_debate_id" not in st.session_state:
        st.session_state.current_debate_id = ""
    debate_id = st.text_input("Debate ID (optional — leave blank for new)", value=st.session_state.current_debate_id)
    if st.button("Start New Debate", use_container_width=True):
        st.session_state.current_debate_id = ""
        st.rerun()
    st.divider()
    st.markdown("**Models in use**")
    st.markdown("- Argument: `roberta-argument` + heuristics")
    st.markdown("- Stance: `nli-MiniLM2-L6` (topic-relative)")
    st.markdown("- Topics: taxonomy + BERTopic")
    st.markdown("- Generation: `Groq llama-3.1-8b-instant`")
    st.markdown("- Transcription: `Groq whisper-large-v3-turbo`")
    st.divider()
    st.markdown("**Voice settings**")
    silence_threshold = st.slider(
        "Silence threshold",
        min_value=0.001,
        max_value=0.05,
        value=0.01,
        step=0.001,
        help="Lower = more sensitive to silence. Adjust if pauses aren't detected correctly.",
        format="%.3f",
    )
    pause_duration = st.slider(
        "Pause duration (seconds)",
        min_value=0.5,
        max_value=3.0,
        value=1.2,
        step=0.1,
        help="How long a silence must last to trigger transcription.",
    )
    st.divider()
    try:
        health_check = requests.get(f"{API_URL}/health", timeout=2)
        if health_check.status_code == 200:
            st.success("API Connected")
        else:
            st.error("API Error")
    except Exception:
        st.error("API Offline (Run `python run_api.py`)")


# ── Helper: send to pipeline ───────────────────────────────────────────────────
def run_analysis(text: str):
    """Send text to /analyze and display results."""
    if not text.strip():
        st.warning("No text to analyze.")
        return

    with st.spinner("Analyzing..."):
        try:
            resp = requests.post(
                f"{API_URL}/analyze",
                json={
                    "text":      text,
                    "speaker":   speaker or None,
                    "debate_id": debate_id or None,
                },
                timeout=60,
            )
            resp.raise_for_status()
            data = resp.json()
            
            # Save the newly generated debate UUID so the next interaction
            # continues the same conversation in Neo4j
            if data.get("debate_id"):
                st.session_state.current_debate_id = data["debate_id"]
                
        except requests.exceptions.ConnectionError:
            st.error(
                "Cannot connect to API. "
                "Make sure `python run_api.py` is running in another terminal."
            )
            return
        except Exception as e:
            st.error(f"API error: {e}")
            return

    _display_results(data)


def _display_results(data: dict):
    """Render analysis results."""
    st.divider()

    col1, col2, col3 = st.columns(3)
    col1.metric("Latency",    f"{data['latency_ms']}ms")
    col2.metric("Stance",     data['stance']['stance'].upper())
    col3.metric("Confidence", f"{data['stance']['confidence']:.0%}")

    st.subheader("Arguments detected")
    type_icons = {"claim": "🔵", "premise": "🟢", "other": "⚪"}
    for arg in data["arguments"]:
        icon = type_icons.get(arg["arg_type"], "⚪")
        st.markdown(
            f"{icon} **{arg['arg_type'].upper()}** "
            f"({arg['confidence']:.0%})  {arg['text']}"
        )

    if data["topics"]:
        st.subheader("Topic detected")
        t = data["topics"][0]
        st.markdown(f"**{t['label']}**")
        if t["keywords"]:
            st.caption("Keywords: " + ", ".join(t["keywords"]))

    st.subheader("Counter-suggestions")
    for i, s in enumerate(data["counter_suggestions"], 1):
        with st.expander(f"{i}. {s['suggestion']}", expanded=(i == 1)):
            st.markdown(f"**Reasoning:** {s['reasoning']}")
            if s.get("evidence"):
                st.markdown("**Evidence used:**")
                for e in s["evidence"]:
                    st.caption(
                        f"[{e['source']}] "
                        f"(relevance {e['relevance_score']:.0%}) "
                        f"{e['text'][:120]}..."
                    )

    st.caption(f"Debate ID: {data['debate_id']}")


# ── Tabs ───────────────────────────────────────────────────────────────────────
tab_text, tab_voice = st.tabs(["Text input", "Voice input"])


# ── Tab 1: Text input ──────────────────────────────────────────────────────────
with tab_text:
    st.subheader("Enter debate text")
    text = st.text_area(
        label="Paste or type a debate argument",
        height=150,
        placeholder=(
            "e.g. Taxing billionaires is necessary because inequality has grown "
            "every year. The top 1% hold more wealth than the bottom 50% combined."
        ),
    )
    if st.button("Analyze", type="primary", disabled=not text.strip()):
        run_analysis(text)


# ── Tab 2: Voice input ─────────────────────────────────────────────────────────
with tab_voice:
    st.subheader("Speak your debate argument")
    st.caption(
        "Click the microphone to start recording. "
        "When finished, click again and the system will transcribe your audio."
    )

    from core.transcriber import Transcriber

    if "voice_transcript" not in st.session_state:
        st.session_state.voice_transcript = ""

    # Native Streamlit audio recording widget (Available in Streamlit 1.36+; we upgraded to 1.39)
    audio_data = st.audio_input("Record your argument", key="mic_input")

    if audio_data is not None:
        audio_bytes = audio_data.getvalue()
        audio_hash = hash(audio_bytes)
        
        if st.session_state.get("last_audio_hash") != audio_hash:
            with st.spinner("Transcribing..."):
                transcriber = Transcriber()
                transcript = transcriber.transcribe(audio_bytes, audio_format="wav")
                
                if transcript:
                    st.session_state.voice_transcript = transcript
                    st.session_state.last_audio_hash = audio_hash
                else:
                    st.error("No speech detected or transcription failed. Please try again.")

    if st.session_state.voice_transcript:
        st.subheader("Transcript")
        # Allow the user to edit any transcription errors
        edited_text = st.text_area(
            "Review and edit your transcript before analyzing:",
            value=st.session_state.voice_transcript,
            height=120,
            key="transcript_editor"
        )
        
        col1, col2 = st.columns([1, 4])
        with col1:
            if st.button("Analyze transcript", type="primary"):
                run_analysis(edited_text)
        with col2:
            if st.button("Clear"):
                st.session_state.voice_transcript = ""
                st.rerun()