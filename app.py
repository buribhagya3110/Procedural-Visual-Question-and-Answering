"""
=========================================================
ProcedureVQA: Interactive Web Application
Visual Question Answering for Procedural Poster Understanding
=========================================================
Architecture (without JSON):
  1. Upload procedural poster (text-based, image-based, or mixed)
  2. Detect and crop individual panels
  3. Qwen3-VL: recognize actions in each panel (per-panel analysis)
  4. PaddleOCR runs alongside Qwen3-VL for posters with text
  5. Spatial parser: determine step order
  6. Store extracted steps in Python memory (ProcedureMemory)
  7. Question answering & Audio accessibility
=========================================================
"""

import streamlit as st
import os
import time
from PIL import Image
from pipeline import ProcedureVQAPipeline
from utils.audio_setup import AudioEngine, get_web_speech_player_html, get_voice_input_html

# Page Configuration
st.set_page_config(
    page_title="ProcedureVQA - Procedural Poster Understanding",
    page_icon="🤖",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Load pipeline with caching
@st.cache_resource
def load_pipeline():
    return ProcedureVQAPipeline()

pipeline = load_pipeline()

# Custom Styling
st.markdown("""
<style>
    .main-title {
        background: -webkit-linear-gradient(45deg, #1E3A8A, #3B82F6, #10B981);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        font-weight: 800;
        font-size: 34px;
        margin-bottom: 4px;
    }
    .sub-title {
        color: #4B5563;
        font-size: 15px;
        margin-bottom: 18px;
    }
    .arch-banner {
        background: linear-gradient(90deg, #F8FAFC 0%, #EFF6FF 50%, #ECFDF5 100%);
        border: 1px solid #BFDBFE;
        border-radius: 12px;
        padding: 12px 18px;
        margin-bottom: 20px;
        font-size: 13px;
        color: #1E3A8A;
        line-height: 1.6;
    }
    .arch-step {
        display: inline-block;
        background: #FFFFFF;
        border: 1px solid #CBD5E1;
        border-radius: 6px;
        padding: 2px 8px;
        font-weight: 600;
        margin: 2px 4px;
    }
    .card-container {
        background-color: #FFFFFF;
        border-radius: 14px;
        padding: 20px;
        box-shadow: 0 4px 6px -1px rgba(0, 0, 0, 0.05), 0 2px 4px -2px rgba(0, 0, 0, 0.05);
        border: 1px solid #E5E7EB;
        margin-bottom: 20px;
    }
    .answer-box {
        background: linear-gradient(135deg, #1E40AF 0%, #2563EB 100%);
        color: #FFFFFF;
        padding: 20px;
        border-radius: 12px;
        font-size: 18px;
        font-weight: 600;
        line-height: 1.5;
        box-shadow: 0 10px 15px -3px rgba(37, 99, 235, 0.25);
        margin-bottom: 18px;
        border-left: 6px solid #10B981;
    }
    .step-pill {
        display: inline-block;
        background: #F9FAFB;
        border: 1px solid #E5E7EB;
        border-radius: 8px;
        padding: 8px 12px;
        margin: 4px 0;
        width: 100%;
        font-size: 14px;
    }
    .step-pill-highlight {
        background: #FEF3C7;
        border: 2px solid #F59E0B;
        font-weight: bold;
    }
    .badge-icon {
        display: inline-block;
        padding: 4px 10px;
        border-radius: 9999px;
        font-size: 12px;
        font-weight: 600;
        background-color: #ECFDF5;
        color: #065F46;
        border: 1px solid #A7F3D0;
    }
    .badge-ocr {
        display: inline-block;
        padding: 4px 10px;
        border-radius: 9999px;
        font-size: 12px;
        font-weight: 600;
        background-color: #EEF2FF;
        color: #3730A3;
        border: 1px solid #C7D2FE;
    }
</style>
""", unsafe_allow_html=True)

# Title & Description
st.markdown('<div class="main-title">ProcedureVQA: Procedural Poster Understanding</div>', unsafe_allow_html=True)
st.markdown('<div class="sub-title">Per-Panel Action Recognition with Qwen3-VL & PaddleOCR, Spatial Sequencing, In-Memory Step Processing, and Voice Accessibility.</div>', unsafe_allow_html=True)

# Flowchart Architecture Ribbon (Updated Architecture Without JSON)
st.markdown("""
<div class="arch-banner">
    <strong>Architecture Flow:</strong><br>
    <span class="arch-step">1. Upload Procedural Poster</span> ➔
    <span class="arch-step">2. Detect & Crop Individual Panels</span> ➔
    <span class="arch-step">3. Qwen3-VL Panel Recognition (+ PaddleOCR if text)</span> ➔
    <span class="arch-step">4. Spatial Parser (Step Order)</span> ➔
    <span class="arch-step">5. In-Memory Step Store (Python Memory)</span> ➔
    <span class="arch-step">6. Question Answering & Voice Audio</span>
</div>
""", unsafe_allow_html=True)

# ---------------------------------------------------------
# Sidebar Setup
# ---------------------------------------------------------
st.sidebar.markdown("### 🖼️ Select Procedural Poster")

POSTER_DIR = "data/posters"
available_posters = []
if os.path.exists(POSTER_DIR):
    available_posters = sorted([
        f for f in os.listdir(POSTER_DIR)
        if f.lower().endswith((".jpg", ".jpeg", ".png", ".webp"))
    ])

# Prefer cooking_procedure_notext if present
default_idx = 0
for idx, name in enumerate(available_posters):
    if "cooking_procedure_notext" in name:
        default_idx = idx
        break

selected_poster_name = st.sidebar.selectbox(
    "Choose a poster from library:",
    available_posters,
    index=default_idx if available_posters else 0
)

# Upload option
uploaded_file = st.sidebar.file_uploader("Or upload your own poster:", type=["jpg", "jpeg", "png", "webp"])

# Processing Mode selection
force_icon_mode = st.sidebar.checkbox(
    "Force Icon-Recognition Mode (Textless)",
    value=False,
    help="Check this to recognize steps purely from visual icons even if faint text exists."
)

# Accessibility Settings in Sidebar
st.sidebar.markdown("---")
st.sidebar.markdown("### ♿ Accessibility & Audio Setup")
st.sidebar.markdown("Designed for physically & visually impaired users.")

auto_speak_pref = st.sidebar.checkbox(
    "🔊 Auto-Speak Answers Aloud",
    value=True,
    help="When enabled, newly generated answers are automatically spoken aloud through your speakers."
)

# Determine final image path
if uploaded_file is not None:
    temp_dir = "output/temp_uploads"
    os.makedirs(temp_dir, exist_ok=True)
    image_path = os.path.join(temp_dir, uploaded_file.name)
    with open(image_path, "wb") as f:
        f.write(uploaded_file.getbuffer())
    poster_display_name = uploaded_file.name
else:
    image_path = os.path.join(POSTER_DIR, selected_poster_name) if available_posters else None
    poster_display_name = selected_poster_name

# ---------------------------------------------------------
# Process Poster
# ---------------------------------------------------------
if image_path:
    reload_key = f"{image_path}_{force_icon_mode}"
    if "current_image_key" not in st.session_state or st.session_state["current_image_key"] != reload_key:
        with st.spinner("Analyzing poster (Panel detection, Qwen3-VL recognition, spatial order)..."):
            procedure_mem, visual_features = pipeline.process_poster(image_path, force_icon_mode=force_icon_mode)
            st.session_state["procedure_mem"] = procedure_mem
            st.session_state["visual_features"] = visual_features
            st.session_state["current_image_key"] = reload_key
            st.session_state["current_image"] = image_path
            # Reset Q&A
            if "last_question" in st.session_state:
                del st.session_state["last_question"]
                del st.session_state["last_answer"]

    procedure_mem = st.session_state["procedure_mem"]
    visual_features = st.session_state["visual_features"]

    # Display Sidebar poster metadata
    is_textless = procedure_mem.is_textless
    st.sidebar.markdown("---")
    st.sidebar.markdown("### 📊 Detection Metadata")
    if is_textless:
        st.sidebar.markdown('<span class="badge-icon">Mode: Qwen3-VL Icon Recognition</span>', unsafe_allow_html=True)
    else:
        st.sidebar.markdown('<span class="badge-ocr">Mode: Dual-Branch (PaddleOCR + Qwen3-VL)</span>', unsafe_allow_html=True)

    st.sidebar.markdown(f"**Vision Backend:** `{pipeline.vl_model.backend.upper()}`")
    st.sidebar.markdown(f"**Storage:** `Python Memory (In-Memory)`")
    st.sidebar.markdown(f"**Flow Direction:** `{procedure_mem.flow_direction}`")
    st.sidebar.markdown(f"**Total Steps Identified:** `{procedure_mem.total_steps}`")
    st.sidebar.markdown(f"**Detected Arrows:** `{visual_features.get('arrow_count', 0)}`")

    # Narration audio option
    narration_path = procedure_mem.metadata.get("narration_audio")
    if narration_path and os.path.exists(narration_path):
        st.sidebar.markdown("---")
        st.sidebar.markdown("### 🎧 Full Spoken Guide")
        st.sidebar.markdown("Listen to the full spoken narrative:")
        st.sidebar.audio(narration_path)

    # ---------------------------------------------------------
    # Main Dashboard Columns
    # ---------------------------------------------------------
    col1, col2 = st.columns([1, 1], gap="large")

    with col1:
        st.markdown('<div class="card-container">', unsafe_allow_html=True)
        st.subheader("🖼️ Procedural Poster")
        if is_textless:
            st.info("ℹ️ Poster has no text. Each panel is cropped and recognized individually via Qwen3-VL.")
        st.image(image_path, use_column_width=True)
        st.markdown('</div>', unsafe_allow_html=True)

        # Procedural Steps List from Python Memory
        st.markdown('<div class="card-container">', unsafe_allow_html=True)
        st.subheader("📋 In-Memory Extracted Steps")
        last_matched = st.session_state.get("last_answer", {}).get("matched_step")

        if procedure_mem.steps:
            for step in procedure_mem.steps:
                is_active = (last_matched is not None and str(last_matched) == str(step.step_number))
                css_class = "step-pill step-pill-highlight" if is_active else "step-pill"
                nxt_str = f" ➔ Next: Step {step.next}" if step.next is not None else " ➔ [Final Step]"
                active_marker = " 🎯 " if is_active else ""
                source_badge = f"<span style='font-size:11px; color:#4B5563; background:#E5E7EB; padding:2px 6px; border-radius:4px; margin-left:6px;'>{step.source.upper()}</span>"

                st.markdown(
                    f'<div class="{css_class}">{active_marker}<strong>Step {step.step_number}:</strong> '
                    f'{step.action}{source_badge}<br><span style="font-size:12px; color:#6B7280;">{nxt_str}</span></div>',
                    unsafe_allow_html=True
                )
        else:
            st.warning("No steps detected yet.")
        st.markdown('</div>', unsafe_allow_html=True)

    with col2:
        # Question Interface Card
        st.markdown('<div class="card-container">', unsafe_allow_html=True)
        st.subheader("❓ Ask about Procedure & Steps")

        # Hands-free Audio Input Widget for Physically Impaired Users
        st.components.v1.html(get_voice_input_html(), height=85)

        # Preset Questions (including Next Step & Sequence)
        st.markdown("**Quick Accessible Presets:**")
        preset_cols = st.columns(3)
        p1 = preset_cols[0].button("Which step comes after what?", use_container_width=True)
        p2 = preset_cols[1].button("What is the next step?", use_container_width=True)
        p3 = preset_cols[2].button("What is the first step?", use_container_width=True)

        preset_cols2 = st.columns(3)
        p4 = preset_cols2[0].button("What comes after cut?", use_container_width=True)
        p5 = preset_cols2[1].button("Next step after washing?", use_container_width=True)
        p6 = preset_cols2[2].button("What is the last step?", use_container_width=True)

        preset_cols3 = st.columns(3)
        p7 = preset_cols3[0].button("What after applying soap?", use_container_width=True)
        p8 = preset_cols3[1].button("What after rubbing palms?", use_container_width=True)
        p9 = preset_cols3[2].button("What after wetting hands?", use_container_width=True)

        custom_question = st.text_input(
            "Or type your question here (or speak via microphone):",
            key="user_question_input",
            placeholder="e.g. Which step comes after what? / What is the next step after washing?"
        )

        # Determine active question
        question_to_ask = ""
        if p1:
            question_to_ask = "Which step comes after what based on the information?"
        elif p2:
            question_to_ask = "What is the next step?"
        elif p3:
            question_to_ask = "What is the first step?"
        elif p4:
            question_to_ask = "What comes after cut?"
        elif p5:
            question_to_ask = "What is the next step after washing?"
        elif p6:
            question_to_ask = "What is the last step?"
        elif p7:
            question_to_ask = "What is the next step after applying soap?"
        elif p8:
            question_to_ask = "What is the next step after rubbing palms?"
        elif p9:
            question_to_ask = "What is the next step after wetting hands?"
        elif custom_question.strip():
            question_to_ask = custom_question.strip()

        submit_btn = st.button("Submit Question", type="primary", use_container_width=True)
        st.markdown('</div>', unsafe_allow_html=True)

        # Process Question
        if (submit_btn or p1 or p2 or p3 or p4 or p5 or p6 or p7 or p8 or p9) and question_to_ask:
            with st.spinner("Analyzing procedure and predicting sequential flow..."):
                result = pipeline.answer_question(image_path, question_to_ask, procedure_mem)
                st.session_state["last_question"] = question_to_ask
                st.session_state["last_answer"] = result

        # Show Answer & Audio Results
        if "last_question" in st.session_state:
            q_text = st.session_state["last_question"]
            res = st.session_state["last_answer"]
            ans_text = res["answer"]

            st.markdown('<div class="card-container">', unsafe_allow_html=True)
            st.markdown(f"**Question Asked:** *{q_text}*")
            st.markdown(f'<div class="answer-box">{ans_text.replace(chr(10), "<br>")}</div>', unsafe_allow_html=True)

            # Audio setup controls for physically impaired users
            st.components.v1.html(
                get_web_speech_player_html(ans_text, auto_speak=auto_speak_pref),
                height=110
            )

            # Standard audio file player
            if res.get("audio_file") and os.path.exists(res["audio_file"]):
                st.caption("Standard Audio File Playback:")
                st.audio(res["audio_file"])

            st.markdown('</div>', unsafe_allow_html=True)

            # Visual Focus & Highlighting (Explainability)
            if res.get("highlighted_image") and res.get("crop_image"):
                st.markdown('<div class="card-container">', unsafe_allow_html=True)
                st.subheader("🎯 Visual Focus & Highlighting (Explainability)")
                img_c1, img_c2 = st.columns([1, 1])
                with img_c1:
                    st.markdown("**Target Step Highlighted:**")
                    st.image(res["highlighted_image"], use_column_width=True)
                with img_c2:
                    st.markdown("**Magnified Step Crop:**")
                    st.image(res["crop_image"], use_column_width=True)
                st.markdown('</div>', unsafe_allow_html=True)

            # Explainability Report Card
            exp = res["explanation"]
            st.markdown('<div class="card-container">', unsafe_allow_html=True)
            st.subheader("🔍 Explainability Module: Why this step was given")

            # Primary Rationale Callout
            why_text = exp.get("Why This Step", "")
            if why_text:
                st.info(f"💡 **Reasoning Rationale:** {why_text}")

            e_col1, e_col2 = st.columns([1, 1])
            with e_col1:
                st.markdown(f"**Question Intent:** `{exp.get('Question Type', 'UNKNOWN')}`")
                if exp.get("Matched Step") is not None:
                    st.markdown(f"**Identified Step:** `Step {exp['Matched Step']}`")
                st.markdown(f"**📍 Spatial Position:** {exp.get('Spatial Evidence', 'N/A')}")
                st.markdown(f"**🔄 Sequence Traversal:** `{exp.get('Sequence Transition', 'N/A')}`")
            with e_col2:
                st.markdown(f"**👁️ Visual Evidence:** {exp.get('Visual Evidence', 'N/A')}")
                st.markdown(f"**🔤 Text Evidence:** {exp.get('Textual Evidence', 'N/A')}")
                st.markdown(f"**🛡️ Module:** `{exp.get('Source', 'Rule Engine')}`")
                st.markdown(f"**📊 Confidence:** `{exp.get('Confidence', 0.95):.2f}`")

            st.caption(f"Reasoning Timestamp: {exp.get('Timestamp', '')[:19]}")
            st.markdown('</div>', unsafe_allow_html=True)