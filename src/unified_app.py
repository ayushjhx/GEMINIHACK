# Fix for SQLite version — must be before any sqlite3 import
__import__("pysqlite3")
import sys
sys.modules["sqlite3"] = sys.modules.pop("pysqlite3")

from dotenv import load_dotenv
load_dotenv()

"""
DELBY INTELLIGENCE PLATFORM — Unified Dashboard
All 5 products in a single Streamlit app with tab navigation.

Launch: streamlit run src/unified_app.py --server.port 8506 --server.address 0.0.0.0
"""

import os
import json
import math
import statistics
import streamlit as st
import streamlit.components.v1 as components
import numpy as np
import pandas as pd
from pathlib import Path

st.set_page_config(
    page_title="Delby Intelligence Platform",
    page_icon="⚡",
    layout="wide",
    initial_sidebar_state="expanded",
)

DATA_DIR = Path(os.environ.get("DELBY_DATA_DIR", "./data/processed"))
DEFAULT_SESSION = "rosbag2_2026_01_05-16_34_18"

# ============================================================================
# CSS — Unified dark theme
# ============================================================================

CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&display=swap');
:root {
    --bg: #0a0a0f; --card: #111118; --card-hover: #16161f;
    --border: rgba(255,255,255,0.08); --accent: #4285F4;
    --success: #22c55e; --warning: #fbbf24; --danger: #ef4444;
    --purple: #a855f7; --text: #e5e5e5; --text-muted: #888;
}
* { font-family: 'Inter', -apple-system, sans-serif; }
.stApp { background: var(--bg); }
.block-container { padding: 0.6rem 1.5rem !important; max-width: 1920px !important; }

.platform-header {
    display: flex; justify-content: space-between; align-items: center;
    padding: 0.5rem 0 0.6rem 0; border-bottom: 1px solid var(--border);
    margin-bottom: 0.8rem;
}
.platform-header h1 { font-size: 1.3rem; font-weight: 800; color: white; margin: 0; }
.platform-header .sub { font-size: 0.6rem; color: var(--text-muted);
    text-transform: uppercase; letter-spacing: 2px; margin-top: 2px; }
.gemini-badge {
    background: linear-gradient(135deg, #4285F4, #34A853, #FBBC04, #EA4335);
    -webkit-background-clip: text; -webkit-text-fill-color: transparent;
    font-weight: 700; font-size: 0.8rem;
}

.section-title {
    font-size: 0.9rem; font-weight: 700; color: white;
    margin: 0.8rem 0 0.4rem 0; padding-bottom: 0.3rem;
    border-bottom: 1px solid var(--border);
}

.metric-row { display: flex; gap: 10px; margin-bottom: 10px; }
.metric-box {
    flex: 1; background: var(--card); border: 1px solid var(--border);
    border-radius: 8px; padding: 8px 12px; text-align: center;
}
.metric-box .val { font-size: 1.2rem; font-weight: 800; color: white; }
.metric-box .lbl { font-size: 0.55rem; color: var(--text-muted);
    text-transform: uppercase; letter-spacing: 1px; margin-top: 2px; }
.metric-box.blue .val { color: var(--accent); }
.metric-box.green .val { color: var(--success); }
.metric-box.yellow .val { color: var(--warning); }
.metric-box.red .val { color: var(--danger); }
.metric-box.purple .val { color: var(--purple); }

.info-card {
    background: var(--card); border: 1px solid var(--border);
    border-radius: 8px; padding: 12px 14px; margin-bottom: 8px;
}
.info-card .label { font-size: 0.6rem; color: var(--text-muted);
    text-transform: uppercase; letter-spacing: 1px; margin-bottom: 3px; }
.info-card .value { font-size: 0.95rem; font-weight: 700; color: white; }
.info-card .detail { font-size: 0.8rem; color: var(--text); margin-top: 4px; line-height: 1.5; }

.reasoning-entry {
    background: var(--card); border: 1px solid var(--border);
    border-radius: 8px; padding: 10px 14px; margin-bottom: 6px;
}
.reasoning-entry .time { font-size: 0.65rem; color: var(--accent); font-weight: 600; font-family: monospace; }
.reasoning-entry .text { font-size: 0.8rem; color: var(--text); line-height: 1.4; margin-top: 4px; }

.chat-user {
    background: rgba(82,142,230,0.1); border-left: 3px solid var(--accent);
    padding: 8px 12px; margin: 6px 0; border-radius: 6px; font-size: 0.85rem;
}
.chat-ai {
    background: rgba(168,85,247,0.1); border-left: 3px solid #a855f7;
    padding: 8px 12px; margin: 6px 0; border-radius: 6px; font-size: 0.85rem;
}

.cam-label {
    font-size: 0.65rem; color: var(--text-muted); text-transform: uppercase;
    letter-spacing: 1px; margin-bottom: 2px; font-weight: 600;
}
.time-display { font-size: 1.1rem; font-weight: 700; color: var(--accent); font-family: monospace; }
.metric-sm {
    background: var(--card); border: 1px solid var(--border);
    border-radius: 8px; padding: 6px 10px; text-align: center;
}
.metric-sm .val { font-size: 1rem; font-weight: 700; color: white; }
.metric-sm .lbl { font-size: 0.55rem; color: var(--text-muted); text-transform: uppercase; letter-spacing: 1px; }

.intent-tag {
    display: inline-block; padding: 2px 8px; border-radius: 16px;
    font-size: 0.65rem; font-weight: 600; margin: 1px;
}
.tag-safe { background: rgba(34,197,94,0.15); color: #22c55e; border: 1px solid rgba(34,197,94,0.3); }
.tag-caution { background: rgba(251,191,36,0.15); color: #fbbf24; border: 1px solid rgba(251,191,36,0.3); }
.tag-danger { background: rgba(239,68,68,0.15); color: #ef4444; border: 1px solid rgba(239,68,68,0.3); }
.tag-info { background: rgba(168,85,247,0.15); color: #a855f7; border: 1px solid rgba(168,85,247,0.3); }

.data-table { width: 100%; border-collapse: collapse; font-size: 0.8rem; }
.data-table th {
    text-align: left; padding: 6px 10px; color: var(--text-muted);
    font-weight: 600; font-size: 0.6rem; text-transform: uppercase;
    letter-spacing: 1px; border-bottom: 1px solid var(--border);
}
.data-table td { padding: 8px 10px; color: var(--text); border-bottom: 1px solid rgba(255,255,255,0.04); }

.algo-box {
    background: var(--card); border: 1px solid var(--border);
    border-radius: 10px; padding: 1rem; color: var(--text);
    line-height: 1.6; font-size: 0.8rem;
}
.algo-box h4 { color: white; margin-top: 0.6rem; font-size: 0.9rem; }
.algo-box code {
    background: rgba(66,133,244,0.15); color: var(--accent);
    padding: 2px 5px; border-radius: 3px; font-size: 0.75rem;
}

.audio-card {
    background: linear-gradient(135deg, rgba(168,85,247,0.08), rgba(66,133,244,0.08));
    border: 1px solid rgba(168,85,247,0.2); border-radius: 8px;
    padding: 10px 14px; margin-bottom: 8px;
}
.audio-card .lang-badge {
    display: inline-block; padding: 2px 8px; border-radius: 12px;
    background: rgba(168,85,247,0.2); color: #a855f7; font-size: 0.6rem;
    font-weight: 700; text-transform: uppercase; letter-spacing: 1px;
}
.audio-card .transcript { font-size: 0.8rem; color: var(--text); line-height: 1.5; margin-top: 6px; }
.audio-card .original { font-size: 0.7rem; color: var(--text-muted); margin-top: 4px; font-style: italic; }
.action-badge {
    display: inline-block; padding: 3px 10px; border-radius: 16px;
    font-size: 0.65rem; font-weight: 600; margin: 2px;
    background: rgba(66,133,244,0.12); color: var(--accent); border: 1px solid rgba(66,133,244,0.25);
}
.enrichment-card {
    background: var(--card); border: 1px solid rgba(34,197,94,0.2);
    border-radius: 8px; padding: 10px 14px; margin-bottom: 8px;
}
.enrichment-card .label { font-size: 0.6rem; color: var(--success);
    text-transform: uppercase; letter-spacing: 1px; margin-bottom: 4px; font-weight: 600; }
.enrichment-card .detail { font-size: 0.8rem; color: var(--text); line-height: 1.5; }
#MainMenu, footer, .stDeployButton { display: none !important; }
</style>
"""


# ============================================================================
# Data Loading (cached)
# ============================================================================

@st.cache_data
def load_all_data(session: str):
    base = DATA_DIR / session
    data = {"session": session}

    # Clips metadata
    clips_path = base / "clips" / "clips_metadata.json"
    if clips_path.exists():
        with open(clips_path) as f:
            data["clips_meta"] = json.load(f)
    else:
        data["clips_meta"] = []

    # Perception
    perc_dir = base / "perception"
    data["perception"] = {"clips": [], "summary": []}
    summary_path = perc_dir / "perception_summary.json"
    if summary_path.exists():
        with open(summary_path) as f:
            data["perception"]["summary"] = json.load(f)

    for cm in data["clips_meta"]:
        cid = cm["clip_id"]
        clip_data = {"clip_id": cid, "meta": cm}
        ann = perc_dir / f"{cid}_annotated.mp4"
        clip_data["has_annotated"] = ann.exists()
        clip_data["annotated_path"] = str(ann)

        for suffix, key in [("_objects.json", "objects"), ("_ego_reasoning.json", "ego_reasoning"),
                              ("_audio_transcript.json", "audio_transcript"),
                              ("_audio_labels.json", "audio_labels")]:
            fpath = perc_dir / f"{cid}{suffix}"
            if fpath.exists():
                with open(fpath) as f:
                    clip_data[key] = json.load(f)
            else:
                clip_data[key] = {} if "transcript" in key or "labels" in key else []

        # Audio file path
        audio_path = base / "studio" / "audio" / f"{cid}.m4a"
        clip_data["has_audio"] = audio_path.exists()
        clip_data["audio_path"] = str(audio_path)

        data["perception"]["clips"].append(clip_data)

    # Studio
    studio_dir = base / "studio"
    data["studio"] = {"base_path": str(studio_dir)}
    for name in ["sync_index", "camera_index", "lidar_index", "imu_data", "odom_data", "gps_data"]:
        fpath = studio_dir / f"{name}.json"
        if fpath.exists():
            with open(fpath) as f:
                data["studio"][name] = json.load(f)
        else:
            data["studio"][name] = []

    # Ambulance
    amb_dir = base / "ambulance_analysis"
    data["ambulance"] = {}
    for name in ["gps_clips", "risk_hotspots", "ambulance_placements"]:
        fpath = amb_dir / f"{name}.json"
        if fpath.exists():
            with open(fpath) as f:
                data["ambulance"][name] = json.load(f)
        else:
            data["ambulance"][name] = []
    map_path = amb_dir / "ambulance_map.html"
    if map_path.exists():
        with open(map_path) as f:
            data["ambulance"]["map_html"] = f.read()
    else:
        data["ambulance"]["map_html"] = None

    return data


def find_nearest_index(data_list, target_t):
    if not data_list:
        return -1
    lo, hi = 0, len(data_list) - 1
    while lo < hi:
        mid = (lo + hi) // 2
        if data_list[mid]["t"] < target_t:
            lo = mid + 1
        else:
            hi = mid
    if lo > 0 and abs(data_list[lo - 1]["t"] - target_t) < abs(data_list[lo]["t"] - target_t):
        return lo - 1
    return lo


# ============================================================================
# AI Provider (Gemini)
# ============================================================================

def get_ai_provider():
    try:
        import google.generativeai as genai
        api_key = os.environ.get("GOOGLE_API_KEY", "")
        if api_key:
            genai.configure(api_key=api_key)
            return ("gemini", genai.GenerativeModel("gemini-3-flash-preview"))
    except Exception:
        pass
    return (None, None)


def query_ai(provider, client, prompt, max_tokens=300):
    if provider == "gemini":
        try:
            import google.generativeai as genai
            response = client.generate_content(
                prompt,
                generation_config=genai.GenerationConfig(temperature=0.4, max_output_tokens=max_tokens),
            )
            return response.text.strip()
        except Exception as e:
            print(f"Gemini API error: {e}")
            # Return error message so user knows what happened
            return f"Error: {str(e)[:200]}"
    return None


# ============================================================================
# Shared: Audio Section Renderer
# ============================================================================

def render_audio_section(clip_data, heading="🎙️ Trucker Audio"):
    """Render audio player, transcript, action labels, and behavioral enrichment."""
    st.markdown(f'<div class="section-title">{heading}</div>', unsafe_allow_html=True)

    transcript = clip_data.get("audio_transcript", {})
    labels = clip_data.get("audio_labels", {})

    col_audio, col_transcript = st.columns([1, 2])

    with col_audio:
        if clip_data.get("has_audio"):
            st.audio(clip_data["audio_path"], format="audio/mp4")
        lang = transcript.get("language", "Unknown")
        state = transcript.get("emotional_state", "unknown")
        urgency = transcript.get("urgency_level", "unknown")
        st.markdown(f"""<div class="info-card">
        <div class="label">Audio Metadata</div>
        <div class="detail">
        <b>Language:</b> {lang}<br>
        <b>Emotional State:</b> {state}<br>
        <b>Urgency:</b> {urgency}
        </div></div>""", unsafe_allow_html=True)

    with col_transcript:
        if transcript.get("english_transcript"):
            st.markdown(f"""<div class="audio-card">
            <span class="lang-badge">{transcript.get('language','?')}</span>
            <span style="font-size:0.6rem;color:var(--text-muted);margin-left:8px;">English Translation</span>
            <div class="transcript">{transcript['english_transcript']}</div>
            <div class="original">{transcript.get('original_transcript','')[:300]}</div>
            </div>""", unsafe_allow_html=True)

        # Key observations
        obs = transcript.get("key_observations", [])
        if obs:
            obs_tags = " ".join([f'<span class="action-badge">{o}</span>' for o in obs[:6]])
            st.markdown(f"""<div class="info-card"><div class="label">Key Observations</div>
            <div class="detail">{obs_tags}</div></div>""", unsafe_allow_html=True)

    # Action timeline + enrichment
    timeline = labels.get("action_timeline", [])
    enrichment = labels.get("behavioral_enrichment", {})
    supplemented = labels.get("supplemented_reasoning", "")

    if timeline:
        st.markdown('<div class="section-title">⏱️ Action Timeline (Audio + Perception Fused)</div>', unsafe_allow_html=True)
        rows = []
        for a in timeline:
            source_color = "#a855f7" if a.get("source") == "audio" else ("#4285F4" if a.get("source") == "perception" else "#22c55e")
            rows.append({
                "Time": a.get("time", ""),
                "Action": a.get("action", ""),
                "Source": a.get("source", ""),
                "Confidence": a.get("confidence", ""),
                "Description": a.get("description", "")[:80],
            })
        st.dataframe(pd.DataFrame(rows), use_container_width=True, hide_index=True)

    if enrichment or supplemented:
        col_e1, col_e2 = st.columns([1, 1])
        with col_e1:
            if enrichment:
                style = enrichment.get("driving_style", "")
                alignment = enrichment.get("audio_perception_alignment", "")
                intents = enrichment.get("intent_signals", [])
                risks = enrichment.get("risk_factors_from_audio", [])
                intent_tags = " ".join([f'<span class="action-badge">{s}</span>' for s in intents])
                risk_tags = " ".join([f'<span class="intent-tag tag-caution">{r}</span>' for r in risks])
                st.markdown(f"""<div class="enrichment-card">
                <div class="label">Behavioral Enrichment</div>
                <div class="detail">
                <b>Driving Style:</b> {style}<br>
                <b>Intent Signals:</b> {intent_tags}<br>
                <b>Risk Factors:</b> {risk_tags}<br>
                <b>Audio-Perception Alignment:</b> {alignment}
                </div></div>""", unsafe_allow_html=True)
        with col_e2:
            if supplemented:
                st.markdown(f"""<div class="enrichment-card">
                <div class="label">Supplemented Reasoning (Audio + Perception)</div>
                <div class="detail">{supplemented}</div>
                </div>""", unsafe_allow_html=True)


# ============================================================================
# TAB 1: Delby Novus (Forensic Search)
# ============================================================================

def render_novus_tab(data):
    st.markdown('<div class="section-title">🔍 Forensic Search — Semantic Clip Analysis</div>',
                unsafe_allow_html=True)

    # Try to connect to vector store
    try:
        from vector_store import DelbyVectorStore
        api_key = os.environ.get("GOOGLE_API_KEY", "")
        chroma_dir = os.environ.get("DELBY_CHROMA_DIR",
                                     f"./data/processed/{DEFAULT_SESSION}/chroma_db_local")
        if api_key and Path(chroma_dir).exists():
            if "novus_store" not in st.session_state:
                st.session_state.novus_store = DelbyVectorStore(persist_dir=chroma_dir, api_key=api_key)
            store = st.session_state.novus_store
            has_store = True
        else:
            has_store = False
    except Exception:
        has_store = False

    query = st.text_input("Search clips...", placeholder="e.g. 'near miss with motorcycle', 'pedestrian crossing'",
                          key="novus_search", label_visibility="collapsed")

    if not has_store:
        st.info("ChromaDB vector store not available. Showing clip list instead.")

    # Show clip list / search results
    clips = data["clips_meta"]
    if query and has_store:
        with st.spinner("Searching with Gemini embeddings..."):
            results = store.search(query, n_results=6)
        if results:
            st.markdown(f"**{len(results)} clips found:**")
            clips_to_show = results
        else:
            st.warning("No results found.")
            clips_to_show = clips
    else:
        clips_to_show = clips

    # Display clips
    cols = st.columns(3)
    for i, clip in enumerate(clips_to_show[:6]):
        cid = clip.get("clip_id", f"clip_{i:04d}")
        with cols[i % 3]:
            if st.button(f"📹 {cid}", key=f"novus_clip_{i}", use_container_width=True):
                st.session_state["selected_novus_clip"] = cid

    # Show selected clip detail
    selected_cid = st.session_state.get("selected_novus_clip")
    if selected_cid:
        if st.button("← Back to clips", key="novus_back"):
            st.session_state["selected_novus_clip"] = None
            st.rerun()

        # Find clip perception data
        perc_clip = None
        for c in data["perception"]["clips"]:
            if c["clip_id"] == selected_cid:
                perc_clip = c
                break

        col1, col2 = st.columns([1, 1])
        with col1:
            # Video
            if perc_clip and perc_clip.get("has_annotated"):
                st.video(perc_clip["annotated_path"])
            else:
                clip_path = None
                for cm in data["clips_meta"]:
                    if cm["clip_id"] == selected_cid:
                        clip_path = cm.get("clip_path")
                if clip_path and Path(clip_path).exists():
                    st.video(clip_path)
                else:
                    st.info(f"Video for {selected_cid} not available.")

        with col2:
            # AI Analysis
            st.markdown('<div class="section-title">🧠 Gemini Forensic Analysis</div>', unsafe_allow_html=True)
            cache_key = f"novus_analysis_{selected_cid}"
            if cache_key not in st.session_state:
                provider, client = get_ai_provider()
                if provider:
                    ego = perc_clip.get("ego_reasoning", []) if perc_clip else []
                    ego_text = "; ".join([e.get("reasoning", "")[:80] for e in ego[:3]])
                    prompt = f"""Analyze this autonomous driving clip from Indian roads.
Clip: {selected_cid}
Ego reasoning samples: {ego_text}
Provide: 1) Risk level (LOW/MEDIUM/HIGH) 2) What's happening 3) Safety recommendation.
Be concise, 3-4 sentences total."""
                    with st.spinner("Gemini analyzing..."):
                        st.session_state[cache_key] = query_ai(provider, client, prompt)

            analysis = st.session_state.get(cache_key)
            if analysis:
                st.markdown(f"""<div class="info-card"><div class="label">Gemini Analysis</div>
                <div class="detail">{analysis}</div></div>""", unsafe_allow_html=True)

            # Ego reasoning
            if perc_clip:
                for entry in perc_clip.get("ego_reasoning", [])[:3]:
                    st.markdown(f"""<div class="reasoning-entry">
                    <div class="time">t = {entry.get('t',0):.1f}s | {entry.get('ego_speed_kmph',0):.0f} km/h</div>
                    <div class="text">{entry.get('reasoning','')}</div>
                    </div>""", unsafe_allow_html=True)

        # Audio section (full width below video + analysis)
        if perc_clip and perc_clip.get("has_audio"):
            render_audio_section(perc_clip, heading="🎙️ Trucker Audio — Voice Context")

        # ── Talk to Video — Gemini Chat ──────────────────────────────
        st.markdown('<div class="section-title">💬 Talk to Video — Ask Gemini</div>', unsafe_allow_html=True)

        # Initialize chat history
        chat_key = f"novus_chat_{selected_cid}"
        if chat_key not in st.session_state:
            st.session_state[chat_key] = []

        # Build rich context including audio transcript
        def build_chat_context():
            ctx_parts = [f"## CLIP: {selected_cid}"]
            # Ego reasoning
            if perc_clip:
                ego = perc_clip.get("ego_reasoning", [])
                if ego:
                    ctx_parts.append("## EGO REASONING")
                    for e in ego[:5]:
                        ctx_parts.append(f"  t={e.get('t',0):.1f}s ({e.get('ego_speed_kmph',0):.0f} km/h): {e.get('reasoning','')}")
                # Objects
                objs = perc_clip.get("objects", [])
                if objs and len(objs) > 0:
                    latest = objs[-1] if isinstance(objs[-1], dict) else objs[-1]
                    obj_list = latest.get("objects", []) if isinstance(latest, dict) else []
                    if obj_list:
                        ctx_parts.append("## DETECTED OBJECTS")
                        for o in obj_list[:8]:
                            ctx_parts.append(f"  #{o.get('track_id',0)} {o.get('class','?')} — {o.get('speed_kmph',0):.0f} km/h")
                # Audio transcript
                transcript = perc_clip.get("audio_transcript", {})
                if transcript and transcript.get("english_transcript"):
                    ctx_parts.append("## TRUCKER AUDIO TRANSCRIPT")
                    ctx_parts.append(f"  Language: {transcript.get('language', 'unknown')}")
                    ctx_parts.append(f"  Original: {transcript.get('original_transcript', 'N/A')}")
                    ctx_parts.append(f"  English: {transcript.get('english_transcript', 'N/A')}")
                    ctx_parts.append(f"  Emotional State: {transcript.get('emotional_state', 'N/A')}")
                    ctx_parts.append(f"  Urgency: {transcript.get('urgency_level', 'N/A')}")
                    obs = transcript.get("key_observations", [])
                    if obs:
                        ctx_parts.append(f"  Key Observations: {'; '.join(obs)}")
                    actions = transcript.get("driving_actions", [])
                    if actions:
                        ctx_parts.append("  Driving Actions from Audio:")
                        for a in actions:
                            ctx_parts.append(f"    [{a.get('timestamp_approx','')}] {a.get('action','')} — {a.get('context','')}")
                # Audio labels / behavioral enrichment
                labels = perc_clip.get("audio_labels", {})
                if labels:
                    enrich = labels.get("behavioral_enrichment", {})
                    if enrich:
                        ctx_parts.append("## BEHAVIORAL ENRICHMENT (Audio + Perception Fused)")
                        ctx_parts.append(f"  Driving Style: {enrich.get('driving_style', 'N/A')}")
                        ctx_parts.append(f"  Intent Signals: {', '.join(enrich.get('intent_signals', []))}")
                        ctx_parts.append(f"  Audio-Perception Alignment: {enrich.get('audio_perception_alignment', 'N/A')}")
                    supp = labels.get("supplemented_reasoning")
                    if supp:
                        ctx_parts.append(f"  Supplemented Reasoning: {supp}")
            # Gemini analysis
            analysis_text = st.session_state.get(f"novus_analysis_{selected_cid}")
            if analysis_text:
                ctx_parts.append(f"## GEMINI FORENSIC ANALYSIS\n{analysis_text}")
            return "\n".join(ctx_parts)

        # Display chat history
        for msg in st.session_state[chat_key][-8:]:
            role_class = "chat-user" if msg["role"] == "user" else "chat-ai"
            role_label = "You" if msg["role"] == "user" else "Gemini"
            st.markdown(f'<div class="{role_class}"><b>{role_label}:</b> {msg["text"]}</div>',
                        unsafe_allow_html=True)

        # Quick questions
        st.markdown("**Quick questions:**")
        quick_qs = [
            "What is the most dangerous moment in this clip and why?",
            "What is the driver saying and how does it relate to the driving situation?",
            "What should the autonomous system do here based on all available signals?",
            "Are there any discrepancies between what the driver says and what the perception system sees?",
        ]
        qcols = st.columns(2)
        for qi, q in enumerate(quick_qs):
            with qcols[qi % 2]:
                if st.button(q[:50] + "...", key=f"novus_quick_{qi}_{selected_cid}"):
                    st.session_state[f"novus_pending_q_{selected_cid}"] = q

        # Free-form input
        user_q = st.text_input("Ask Gemini about this clip...",
                               placeholder="e.g. 'Why did the vehicle slow down?'",
                               key=f"novus_chat_input_{selected_cid}",
                               label_visibility="collapsed")
        if user_q:
            st.session_state[f"novus_pending_q_{selected_cid}"] = user_q

        # Process pending question
        pending = st.session_state.get(f"novus_pending_q_{selected_cid}")
        if pending:
            st.session_state[chat_key].append({"role": "user", "text": pending})
            context = build_chat_context()
            prompt = f"""You are Gemini, an expert AI assistant analyzing autonomous truck driving footage from Indian roads.
You have access to comprehensive multi-modal data: perception system outputs, ego reasoning, detected objects,
AND the truck driver's own voice recording (transcribed and translated from the original language).

{context}

## CONVERSATION HISTORY
{chr(10).join(f"{m['role'].upper()}: {m['text']}" for m in st.session_state[chat_key][-6:])}

## INSTRUCTIONS
Answer the user's question using ALL available context — especially the audio transcript and behavioral enrichment.
When the driver's words provide insight, explicitly reference them.
Be specific, cite timestamps and object IDs when relevant. Keep response under 200 words."""
            with st.spinner("Gemini thinking..."):
                provider, client = get_ai_provider()
                if provider:
                    response = query_ai(provider, client, prompt, max_tokens=600)
                    if response:
                        st.session_state[chat_key].append({"role": "assistant", "text": response})
                    else:
                        st.session_state[chat_key].append({"role": "assistant", "text": "Unable to generate response. Please try again."})
            del st.session_state[f"novus_pending_q_{selected_cid}"]
            st.rerun()


# ============================================================================
# TAB 2: Delby Perception
# ============================================================================

def render_perception_tab(data):
    perc = data["perception"]
    summary = perc.get("summary", [])
    clips = perc.get("clips", [])

    total_frames = sum(s.get("frames", 0) for s in summary)
    total_gemini = sum(s.get("gemini_calls", 0) for s in summary)
    total_ego = sum(s.get("ego_reasoning_entries", 0) for s in summary)

    st.markdown(f"""<div class="metric-row">
    <div class="metric-box blue"><div class="val">{len(summary)}</div><div class="lbl">Clips</div></div>
    <div class="metric-box green"><div class="val">{total_frames:,}</div><div class="lbl">Frames</div></div>
    <div class="metric-box yellow"><div class="val">{total_gemini}</div><div class="lbl">AI Predictions</div></div>
    <div class="metric-box red"><div class="val">{total_ego}</div><div class="lbl">Ego Reasoning</div></div>
    </div>""", unsafe_allow_html=True)

    clip_ids = [c["clip_id"] for c in clips if c.get("has_annotated")]
    if not clip_ids:
        clip_ids = [c["clip_id"] for c in clips]
    selected = st.selectbox("Select Clip", clip_ids, key="perc_clip_select")

    clip_data = None
    for c in clips:
        if c["clip_id"] == selected:
            clip_data = c
            break

    if not clip_data:
        st.error("No perception data found.")
        return

    # Video
    if clip_data["has_annotated"]:
        st.video(clip_data["annotated_path"])
    else:
        st.warning("Annotated video not found. Run perception_processor.py first.")

    col1, col2 = st.columns([1, 1])

    with col1:
        st.markdown('<div class="section-title">🚗 Detected Objects</div>', unsafe_allow_html=True)
        objects = clip_data.get("objects", [])
        if objects:
            latest = objects[-1]
            objs = latest.get("objects", [])
            if objs:
                rows = []
                for o in objs:
                    bbox = o.get("bbox", [0, 0, 0, 0])
                    pred = o.get("prediction", {}) or {}
                    rows.append({
                        "ID": f"#{o['track_id']}",
                        "Class": o["class"],
                        "Speed": f"{o.get('speed_kmph', 0):.0f} km/h",
                        "BBox": f"[{bbox[0]:.0f},{bbox[1]:.0f},{bbox[2]:.0f},{bbox[3]:.0f}]",
                        "Behavior": pred.get("behavior", "").replace("_", " "),
                        "Reasoning": (pred.get("reasoning", "") or "")[:60],
                    })
                st.dataframe(pd.DataFrame(rows), use_container_width=True, hide_index=True)
            else:
                st.info("No objects in latest frame.")
        else:
            st.info("No object data.")

    with col2:
        st.markdown('<div class="section-title">🧠 Ego Reasoning Timeline</div>', unsafe_allow_html=True)
        entries = clip_data.get("ego_reasoning", [])
        if entries:
            for entry in entries:
                st.markdown(f"""<div class="reasoning-entry">
                <div class="time">t = {entry.get('t',0):.1f}s | {entry.get('ego_speed_kmph',0):.0f} km/h | {entry.get('num_objects',0)} objects</div>
                <div class="text">{entry.get('reasoning','')}</div>
                </div>""", unsafe_allow_html=True)
        else:
            st.info("No ego reasoning data.")

    # Audio section
    if clip_data.get("has_audio"):
        render_audio_section(clip_data, heading="🎙️ Trucker Audio Input — Behavioral Supplement")

    with st.expander("🧮 Algorithm Details"):
        st.markdown("""<div class="algo-box">
        <h4>🎯 Object Detection & Tracking</h4>
        <p>YOLOv8 nano on every 3rd frame. <code>IoU-based tracking</code> (threshold=0.3).</p>
        <h4>🔮 Gemini Trajectory Prediction</h4>
        <p>Every 1s, object velocity history + scene context → <code>Gemini Flash</code> → predicted behavior + 5 future positions.</p>
        <h4>🧠 Ego Reasoning</h4>
        <p>Every 5s, all objects + ego state → Gemini → natural language driving behavior explanation.</p>
        <h4>🎙️ Audio Sensor Fusion</h4>
        <p>Trucker voice audio transcribed via <code>Gemini 3 Flash</code> (multilingual).
        Actions extracted and fused with perception data via <code>Gemini 3 Flash</code>.
        Enriches behavioral models with driver intent signals and situational context.</p>
        </div>""", unsafe_allow_html=True)


# ============================================================================
# TAB 3: Delby Studio
# ============================================================================

def render_studio_tab(data):
    studio = data["studio"]
    sync = studio.get("sync_index", [])
    if not sync:
        st.error("No studio data. Run studio_extractor.py first.")
        return

    max_t = sync[-1]["t"]
    col_s, col_t = st.columns([5, 1])
    with col_s:
        t = st.slider("Timeline", 0.0, max_t, 0.0, step=2.0, format="%.0fs",
                       label_visibility="collapsed", key="studio_slider")
    with col_t:
        st.markdown(f'<div class="time-display">{int(t//60):02d}:{int(t%60):02d}</div>', unsafe_allow_html=True)

    sync_idx = find_nearest_index(sync, t)
    sync_point = sync[sync_idx]

    odom = studio.get("odom_data", [])
    odom_idx = find_nearest_index(odom, t) if odom else -1
    speed = odom[odom_idx]["speed_kmph"] if odom_idx >= 0 else 0

    gps = studio.get("gps_data", [])
    gps_idx = find_nearest_index(gps, t) if gps else -1
    lat = gps[gps_idx]["lat"] if gps_idx >= 0 else 0
    lon = gps[gps_idx]["lon"] if gps_idx >= 0 else 0

    m1, m2, m3, m4 = st.columns(4)
    m1.markdown(f'<div class="metric-sm"><div class="val">{speed:.1f} km/h</div><div class="lbl">Speed</div></div>', unsafe_allow_html=True)
    m2.markdown(f'<div class="metric-sm"><div class="val">{t:.1f}s</div><div class="lbl">Time</div></div>', unsafe_allow_html=True)
    m3.markdown(f'<div class="metric-sm"><div class="val">{lat:.5f}</div><div class="lbl">Lat</div></div>', unsafe_allow_html=True)
    m4.markdown(f'<div class="metric-sm"><div class="val">{lon:.5f}</div><div class="lbl">Lon</div></div>', unsafe_allow_html=True)

    # Camera grid
    st.markdown('<div class="section-title">📷 Multi-Camera View</div>', unsafe_allow_html=True)
    cameras = sync_point.get("cameras", {})
    base_path = studio["base_path"]
    cam_order = ["front_left", "front", "front_right", "back_left", "back", "back_right"]
    cam_labels = ["Front Left", "Front", "Front Right", "Back Left", "Back", "Back Right"]

    for row_start in [0, 3]:
        cols = st.columns(3)
        for i in range(3):
            idx_cam = row_start + i
            cam = cam_order[idx_cam]
            with cols[i]:
                st.markdown(f'<div class="cam-label">{cam_labels[idx_cam]}</div>', unsafe_allow_html=True)
                cam_idx = cameras.get(cam)
                if cam_idx is not None:
                    img_path = os.path.join(base_path, "cameras", cam, f"frame_{cam_idx:04d}.jpg")
                    if os.path.exists(img_path):
                        st.image(img_path, use_container_width=True)
                    else:
                        st.info("—")
                else:
                    st.info("—")

    # LiDAR + GPS
    col_l, col_g = st.columns([1, 1])
    with col_l:
        st.markdown('<div class="section-title">📡 LiDAR Bird\'s-Eye View</div>', unsafe_allow_html=True)
        lidar_idx = sync_point.get("lidar_idx")
        if lidar_idx is not None:
            lidar_path = os.path.join(base_path, "lidar", f"bev_{lidar_idx:04d}.jpg")
            if os.path.exists(lidar_path):
                st.image(lidar_path, use_container_width=True)
            else:
                st.info("No LiDAR frame")
        else:
            st.info("No LiDAR data at this time")

    with col_g:
        st.markdown('<div class="section-title">🌍 GPS Position</div>', unsafe_allow_html=True)
        if gps:
            try:
                import folium
                from streamlit_folium import st_folium
                current = gps[gps_idx]
                trail = [(g["lat"], g["lon"]) for g in gps[:gps_idx + 1:5]]
                m = folium.Map(location=[current["lat"], current["lon"]], zoom_start=17, tiles="CartoDB dark_matter")
                if len(trail) > 1:
                    folium.PolyLine(trail, color="#4285F4", weight=3, opacity=0.7).add_to(m)
                folium.CircleMarker([current["lat"], current["lon"]], radius=6, color="#EA4335",
                                    fill=True, fill_opacity=1.0).add_to(m)
                st_folium(m, height=300, use_container_width=True)
            except ImportError:
                st.info("Folium not available for GPS map.")

    # Audio sensor — find which clip covers current time
    st.markdown('<div class="section-title">🎙️ Audio Sensor — Trucker Voice Input</div>', unsafe_allow_html=True)
    current_clip = None
    for c in data["perception"]["clips"]:
        meta = c.get("meta", {})
        if meta.get("start_time", 999) <= t <= meta.get("end_time", 0):
            current_clip = c
            break
    if current_clip and current_clip.get("has_audio"):
        col_a, col_t_audio = st.columns([1, 2])
        with col_a:
            st.audio(current_clip["audio_path"], format="audio/mp4")
        with col_t_audio:
            transcript = current_clip.get("audio_transcript", {})
            if transcript and transcript.get("english_transcript"):
                lang = transcript.get("language", "Unknown")
                st.markdown(f"""<div class="audio-card">
                <span class="lang-badge">{lang}</span>
                <div class="transcript">{transcript['english_transcript']}</div>
                <div class="original">{transcript.get('original_transcript', '')[:200]}</div>
                </div>""", unsafe_allow_html=True)
            else:
                st.info("No transcript available for this clip.")
    else:
        st.info("No audio data for current time position." if not current_clip else "No audio recording for this clip.")

    # IMU + Odom charts
    imu = studio.get("imu_data", [])
    if imu:
        st.markdown('<div class="section-title">📈 IMU & Telemetry</div>', unsafe_allow_html=True)
        import plotly.graph_objects as go
        from plotly.subplots import make_subplots

        window = [d for d in imu if t - 30 <= d["t"] <= t + 30]
        if not window:
            window = imu[:100]
        times = [d["t"] for d in window]

        fig = make_subplots(rows=2, cols=1, shared_xaxes=True,
                            subplot_titles=("Acceleration (m/s²)", "Angular Velocity (rad/s)"),
                            vertical_spacing=0.12)
        for axis, color, name in [("ax", "#4285F4", "X"), ("ay", "#EA4335", "Y"), ("az", "#34A853", "Z")]:
            fig.add_trace(go.Scatter(x=times, y=[d[axis] for d in window], mode="lines",
                                     name=name, line=dict(color=color, width=1.5)), row=1, col=1)
        for axis, color, name in [("gx", "#4285F4", "Roll"), ("gy", "#EA4335", "Pitch"), ("gz", "#FBBC04", "Yaw")]:
            fig.add_trace(go.Scatter(x=times, y=[d[axis] for d in window], mode="lines",
                                     name=name, line=dict(color=color, width=1.5)), row=2, col=1)
        for row in [1, 2]:
            fig.add_vline(x=t, line_dash="dash", line_color="#ffffff", line_width=1, opacity=0.5, row=row, col=1)
        fig.update_layout(height=280, template="plotly_dark", paper_bgcolor="#0a0a0f", plot_bgcolor="#111118",
                          margin=dict(l=40, r=10, t=25, b=25), legend=dict(orientation="h", y=1.02, font=dict(size=9)),
                          font=dict(size=9))
        st.plotly_chart(fig, use_container_width=True)

    if odom:
        st.markdown('<div class="section-title">🚗 Vehicle Speed</div>', unsafe_allow_html=True)
        import plotly.graph_objects as go
        window = [d for d in odom if t - 30 <= d["t"] <= t + 30]
        if not window:
            window = odom[:100]
        fig = go.Figure()
        fig.add_trace(go.Scatter(x=[d["t"] for d in window], y=[d["speed_kmph"] for d in window],
                                 mode="lines", line=dict(color="#4285F4", width=2),
                                 fill="tozeroy", fillcolor="rgba(66,133,244,0.1)"))
        fig.add_vline(x=t, line_dash="dash", line_color="#ffffff", line_width=1, opacity=0.5)
        fig.update_layout(height=180, template="plotly_dark", paper_bgcolor="#0a0a0f", plot_bgcolor="#111118",
                          margin=dict(l=40, r=10, t=10, b=25), yaxis_title="km/h", font=dict(size=9), showlegend=False)
        st.plotly_chart(fig, use_container_width=True)


# ============================================================================
# TAB 4: Delby Cortex
# ============================================================================

def render_cortex_tab(data):
    clips = data["perception"]["clips"]
    clip_ids = [c["clip_id"] for c in clips]
    selected = st.selectbox("Select Clip", clip_ids, key="cortex_clip_select")

    clip_data = None
    for c in clips:
        if c["clip_id"] == selected:
            clip_data = c
            break
    if not clip_data:
        st.error("No data.")
        return

    # Analyze
    objects = clip_data.get("objects", [])
    speeds = [f.get("ego_speed_kmph", 0) for f in objects]
    avg_speed = sum(speeds) / len(speeds) if speeds else 0
    max_speed = max(speeds) if speeds else 0
    min_speed = min(speeds) if speeds else 0
    speed_var = statistics.variance(speeds) if len(speeds) > 1 else 0

    all_classes = {}
    all_behaviors = {}
    unique_tracks = set()
    obj_counts = []
    for f in objects:
        objs = f.get("objects", [])
        obj_counts.append(len(objs))
        for o in objs:
            unique_tracks.add(o.get("track_id", 0))
            cls = o.get("class", "?")
            all_classes[cls] = all_classes.get(cls, 0) + 1
            pred = o.get("prediction") or {}
            beh = pred.get("behavior", "")
            if beh:
                all_behaviors[beh] = all_behaviors.get(beh, 0) + 1

    avg_obj = sum(obj_counts) / len(obj_counts) if obj_counts else 0

    # Cards
    col1, col2, col3 = st.columns(3)
    with col1:
        sp_class = "Slow" if avg_speed < 15 else ("Moderate" if avg_speed < 35 else "Fast")
        tag = "tag-safe" if sp_class == "Slow" else ("tag-caution" if sp_class == "Moderate" else "tag-danger")
        st.markdown(f"""<div class="info-card"><div class="label">Driving Profile</div>
        <div class="value">{sp_class} <span class="intent-tag {tag}">{avg_speed:.0f} km/h avg</span></div>
        <div class="detail">Range: {min_speed:.0f}–{max_speed:.0f} km/h | Variance: {speed_var:.1f}</div></div>""",
                    unsafe_allow_html=True)
    with col2:
        complexity = "Low" if avg_obj < 5 else ("Medium" if avg_obj < 12 else "High")
        tag = "tag-safe" if complexity == "Low" else ("tag-caution" if complexity == "Medium" else "tag-danger")
        top_cls = sorted(all_classes.items(), key=lambda x: -x[1])[:3]
        cls_str = ", ".join([f"{c}: {n}" for c, n in top_cls])
        st.markdown(f"""<div class="info-card"><div class="label">Scene Complexity</div>
        <div class="value">{complexity} <span class="intent-tag {tag}">{avg_obj:.0f} obj/frame</span></div>
        <div class="detail">{len(unique_tracks)} tracks | {cls_str}</div></div>""", unsafe_allow_html=True)
    with col3:
        top_beh = sorted(all_behaviors.items(), key=lambda x: -x[1])[:3]
        beh_tags = " ".join([f'<span class="intent-tag tag-info">{b.replace("_"," ")} ({n})</span>' for b, n in top_beh])
        if not beh_tags:
            beh_tags = '<span class="intent-tag tag-info">awaiting</span>'
        st.markdown(f"""<div class="info-card"><div class="label">Object Behaviors</div>
        <div class="value">Intents</div><div class="detail">{beh_tags}</div></div>""", unsafe_allow_html=True)

    # Gemini scene understanding
    st.markdown('<div class="section-title">🧠 Gemini Scene Understanding</div>', unsafe_allow_html=True)
    cache_key = f"cortex_unified_{selected}"
    if cache_key not in st.session_state:
        provider, client = get_ai_provider()
        if provider:
            cls_str = ", ".join([f"{c} ({n})" for c, n in sorted(all_classes.items(), key=lambda x: -x[1])[:5]])
            prompt = f"""Analyze this driving clip from Indian roads.
Clip: {selected}, Duration: {len(objects)} frames
Ego speed: avg {avg_speed:.0f} km/h, range {min_speed:.0f}-{max_speed:.0f}
Objects: {cls_str}, avg {avg_obj:.0f}/frame, {len(unique_tracks)} unique tracks
Provide: 1) DRIVING INTENT 2) RISK (1-10) 3) BEHAVIORAL PATTERN 4) RECOMMENDATION. Be concise."""
            with st.spinner("Gemini analyzing..."):
                st.session_state[cache_key] = query_ai(provider, client, prompt, 350)

    result = st.session_state.get(cache_key)
    if result:
        st.markdown(f"""<div class="info-card"><div class="label">Gemini Analysis</div>
        <div class="detail">{result.replace(chr(10), '<br>')}</div></div>""", unsafe_allow_html=True)

    # Timeline
    col1, col2 = st.columns([1, 1])
    with col1:
        st.markdown('<div class="section-title">📊 Behavioral Timeline</div>', unsafe_allow_html=True)
        for entry in clip_data.get("ego_reasoning", []):
            spd = entry.get("ego_speed_kmph", 0)
            color = "#22c55e" if spd < 15 else ("#fbbf24" if spd < 35 else "#ef4444")
            st.markdown(f"""<div class="reasoning-entry">
            <div class="time">t = {entry.get('t',0):.1f}s | {entry.get('num_objects',0)} objects</div>
            <span style="color:{color};font-weight:700;">{spd:.0f} km/h</span>
            <span style="color:var(--text-muted);margin-left:8px;font-size:0.8rem;">{entry.get('reasoning','')}</span>
            </div>""", unsafe_allow_html=True)

    with col2:
        st.markdown('<div class="section-title">🔬 Pipeline</div>', unsafe_allow_html=True)
        st.markdown("""<div class="algo-box">
        <h4>🔮 Intent Classification</h4>
        <p>Extracts speed profile, scene complexity, and object behaviors from perception data.
        Sends to <code>Gemini Flash</code> for intent classification, risk assessment, and recommendations.</p>
        <h4>📊 Features</h4>
        <p>Ego speed (mean, variance, range), object density, class distribution,
        tracked behaviors, temporal patterns across <code>5-second windows</code>.</p>
        </div>""", unsafe_allow_html=True)

    # Audio enrichment in Cortex
    if clip_data.get("has_audio"):
        render_audio_section(clip_data, heading="🎙️ Audio Sensor Fusion — Driver Intent Context")


# ============================================================================
# TAB 5: Ambulance Optimizer
# ============================================================================

def render_ambulance_tab(data):
    amb = data["ambulance"]
    clips = amb.get("gps_clips", [])
    hotspots = amb.get("risk_hotspots", [])
    placements = amb.get("ambulance_placements", [])
    total_gps = sum(c.get("num_gps_points", 0) for c in clips)

    st.markdown(f"""<div class="metric-row">
    <div class="metric-box blue"><div class="val">{total_gps:,}</div><div class="lbl">GPS Points</div></div>
    <div class="metric-box green"><div class="val">{len(clips)}</div><div class="lbl">Clips</div></div>
    <div class="metric-box yellow"><div class="val">{len(hotspots)}</div><div class="lbl">Risk Hotspots</div></div>
    <div class="metric-box red"><div class="val">{len(placements)}</div><div class="lbl">Ambulances</div></div>
    </div>""", unsafe_allow_html=True)

    # Map
    if amb.get("map_html"):
        st.markdown('<div class="section-title">📍 Route & Ambulance Placement Map</div>', unsafe_allow_html=True)
        components.html(amb["map_html"], height=500, scrolling=False)

    # Tables
    col1, col2 = st.columns(2)
    with col1:
        st.markdown('<div class="section-title">🎬 Clip Risk Analysis</div>', unsafe_allow_html=True)
        if clips:
            rows = []
            for c in clips:
                risk = c.get("risk_score", 0)
                rows.append({
                    "Clip": c["clip_id"],
                    "GPS Center": f"{c['centroid_lat']:.5f}, {c['centroid_lon']:.5f}",
                    "Risk": f"{risk}/10",
                    "GPS Pts": c.get("num_gps_points", 0),
                })
            st.dataframe(pd.DataFrame(rows), use_container_width=True, hide_index=True)

    with col2:
        st.markdown('<div class="section-title">🏥 Ambulance Placements</div>', unsafe_allow_html=True)
        if placements:
            rows = []
            for p in placements:
                rows.append({
                    "ID": f"#{p['ambulance_id']}",
                    "Location": f"{p['lat']:.5f}, {p['lon']:.5f}",
                    "Hotspots Served": p["served_hotspots"],
                    "Coverage": f"{p['max_coverage_m']:.0f}m",
                })
            st.dataframe(pd.DataFrame(rows), use_container_width=True, hide_index=True)

    with st.expander("🧮 Algorithm Details"):
        st.markdown(f"""<div class="algo-box">
        <h4>🧮 Floyd-Warshall</h4>
        <p>Computes all-pairs shortest paths on the road graph. Ensures ambulance routing follows actual roads.</p>
        <h4>🏥 p-Median Facility Location</h4>
        <p>Greedy heuristic places <code>{len(placements)}</code> ambulances to minimize weighted road distance to
        <code>{len(hotspots)}</code> risk hotspots.</p>
        <h4>🎯 Risk Scoring</h4>
        <p>Each clip's risk derived from Gemini forensic analysis. Risk density = Gaussian-weighted sum of nearby clip risks.</p>
        </div>""", unsafe_allow_html=True)


# ============================================================================
# Sidebar
# ============================================================================

def render_sidebar():
    with st.sidebar:
        st.markdown("""
        <div style="text-align:center;padding:0.8rem 0;">
            <div style="font-size:1.3rem;font-weight:800;color:white;">⚡ Delby Intelligence</div>
            <div style="font-size:0.55rem;color:#888;text-transform:uppercase;letter-spacing:2px;margin-top:2px;">
                Unified Platform</div>
        </div>
        """, unsafe_allow_html=True)

        st.markdown("---")

        st.markdown("""
        <div style="background:#111118;border:1px solid rgba(255,255,255,0.08);
        border-radius:8px;padding:10px 14px;font-size:0.75rem;color:#e5e5e5;line-height:1.7;">
        <b style="color:white;">Products</b><br>
        <span style="color:#4285F4;">🛡️</span> <b>Novus</b> — Forensic Search<br>
        <span style="color:#22c55e;">🧠</span> <b>Perception</b> — Trajectory & Reasoning<br>
        <span style="color:#fbbf24;">🎥</span> <b>Studio</b> — Multi-Sensor Viewer<br>
        <span style="color:#a855f7;">🔮</span> <b>Cortex</b> — Intent Classification<br>
        <span style="color:#ef4444;">🚑</span> <b>Ambulance</b> — Placement Optimizer<br>
        <hr style="border-color:rgba(255,255,255,0.08);margin:6px 0;">
        <span style="color:#a855f7;">🎙️</span> <b>Audio Sensor</b> — Multilingual transcription
        </div>
        """, unsafe_allow_html=True)

        st.markdown("---")
        st.markdown("### 📂 Session")
        sessions = []
        if DATA_DIR.exists():
            for d in sorted(DATA_DIR.iterdir()):
                if d.is_dir() and (d / "clips").exists() and list((d / "clips").glob("*.mp4")):
                    sessions.append(d.name)
        if not sessions:
            sessions = [DEFAULT_SESSION]
        # Default to the session with full data
        default_idx = 0
        if DEFAULT_SESSION in sessions:
            default_idx = sessions.index(DEFAULT_SESSION)
        session = st.selectbox("Select", sessions, index=default_idx, key="unified_session")

        st.markdown("---")
        st.markdown("""
        <div style="text-align:center;padding:8px;">
            <span style="background:linear-gradient(135deg,#4285F4,#34A853,#FBBC04,#EA4335);
            -webkit-background-clip:text;-webkit-text-fill-color:transparent;
            font-weight:700;font-size:0.75rem;">Powered by Google Gemini</span>
        </div>
        """, unsafe_allow_html=True)

        return session


# ============================================================================
# Main
# ============================================================================

def main():
    st.markdown(CSS, unsafe_allow_html=True)
    session = render_sidebar()
    data = load_all_data(session)

    # Header
    st.markdown("""
    <div class="platform-header">
        <div>
            <h1>⚡ Delby Intelligence Platform</h1>
            <div class="sub">Unified Autonomous Driving Analytics</div>
        </div>
        <span class="gemini-badge">Powered by Google Gemini</span>
    </div>
    """, unsafe_allow_html=True)

    # Tabs
    tab1, tab2, tab3, tab4, tab5 = st.tabs([
        "🛡️ Delby Novus",
        "🧠 Delby Perception",
        "🎥 Delby Studio",
        "🔮 Delby Cortex",
        "🚑 Ambulance Optimizer",
    ])

    with tab1:
        render_novus_tab(data)

    with tab2:
        render_perception_tab(data)

    with tab3:
        render_studio_tab(data)

    with tab4:
        render_cortex_tab(data)

    with tab5:
        render_ambulance_tab(data)


if __name__ == "__main__":
    main()
