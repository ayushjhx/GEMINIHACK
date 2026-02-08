"""
DELBY PERCEPTION - Trajectory Prediction & Ego Reasoning Dashboard
Visualizes YOLO detection, velocity vectors, Gemini-guided trajectory predictions,
and ego movement reasoning from real rosbag data.

Launch: streamlit run src/perception_app.py --server.port 8504 --server.address 0.0.0.0
"""

import os
import json
import streamlit as st
from pathlib import Path

st.set_page_config(
    page_title="Delby Perception | Trajectory & Reasoning",
    page_icon="🧠",
    layout="wide",
    initial_sidebar_state="expanded",
)

DATA_DIR = Path(os.environ.get("DELBY_DATA_DIR", "./data/processed"))
DEFAULT_SESSION = "rosbag2_2026_01_05-16_34_18"

# ============================================================================
# CSS
# ============================================================================

CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&display=swap');
:root {
    --bg: #0a0a0f; --card: #111118; --card-hover: #16161f;
    --border: rgba(255,255,255,0.08); --accent: #4285F4;
    --success: #22c55e; --warning: #fbbf24; --danger: #ef4444;
    --text: #e5e5e5; --text-muted: #888;
}
* { font-family: 'Inter', -apple-system, sans-serif; }
.stApp { background: var(--bg); }
.block-container { padding: 0.8rem 1.5rem !important; max-width: 1920px !important; }

.perc-header {
    display: flex; justify-content: space-between; align-items: center;
    padding: 0.6rem 0 0.8rem 0; border-bottom: 1px solid var(--border);
    margin-bottom: 1rem;
}
.perc-header h1 { font-size: 1.4rem; font-weight: 800; color: white; margin: 0; }
.perc-header .sub { font-size: 0.65rem; color: var(--text-muted);
    text-transform: uppercase; letter-spacing: 2px; margin-top: 2px; }
.gemini-badge {
    background: linear-gradient(135deg, #4285F4, #34A853, #FBBC04, #EA4335);
    -webkit-background-clip: text; -webkit-text-fill-color: transparent;
    font-weight: 700; font-size: 0.8rem;
}

.section-title {
    font-size: 0.95rem; font-weight: 700; color: white;
    margin: 1rem 0 0.5rem 0; padding-bottom: 0.3rem;
    border-bottom: 1px solid var(--border);
}

.reasoning-entry {
    background: var(--card); border: 1px solid var(--border);
    border-radius: 8px; padding: 12px 16px; margin-bottom: 8px;
}
.reasoning-entry .time {
    font-size: 0.7rem; color: var(--accent); font-weight: 600;
    font-family: monospace; margin-bottom: 4px;
}
.reasoning-entry .speed {
    font-size: 0.7rem; color: var(--text-muted); margin-bottom: 6px;
}
.reasoning-entry .text {
    font-size: 0.85rem; color: var(--text); line-height: 1.5;
}

.obj-table {
    width: 100%; border-collapse: collapse; font-size: 0.8rem;
}
.obj-table th {
    text-align: left; padding: 6px 10px; color: var(--text-muted);
    font-weight: 600; font-size: 0.65rem; text-transform: uppercase;
    letter-spacing: 1px; border-bottom: 1px solid var(--border);
}
.obj-table td {
    padding: 8px 10px; color: var(--text);
    border-bottom: 1px solid rgba(255,255,255,0.04);
}

.metric-row {
    display: flex; gap: 12px; margin-bottom: 12px;
}
.metric-box {
    flex: 1; background: var(--card); border: 1px solid var(--border);
    border-radius: 8px; padding: 10px 14px; text-align: center;
}
.metric-box .val { font-size: 1.3rem; font-weight: 800; color: white; }
.metric-box .lbl { font-size: 0.6rem; color: var(--text-muted);
    text-transform: uppercase; letter-spacing: 1px; margin-top: 2px; }
.metric-box.blue .val { color: var(--accent); }
.metric-box.green .val { color: var(--success); }
.metric-box.yellow .val { color: var(--warning); }
.metric-box.red .val { color: var(--danger); }

.legend {
    background: var(--card); border: 1px solid var(--border);
    border-radius: 8px; padding: 12px 16px; font-size: 0.8rem;
    color: var(--text); line-height: 1.8;
}
.legend b { color: white; }

.algo-box {
    background: var(--card); border: 1px solid var(--border);
    border-radius: 12px; padding: 1.2rem; color: var(--text);
    line-height: 1.7; font-size: 0.85rem;
}
.algo-box h4 { color: white; margin-top: 0.8rem; }
.algo-box code {
    background: rgba(66,133,244,0.15); color: var(--accent);
    padding: 2px 6px; border-radius: 4px; font-size: 0.8rem;
}
</style>
"""


# ============================================================================
# Data Loading
# ============================================================================

@st.cache_data
def load_perception(session: str):
    base = DATA_DIR / session / "perception"
    data = {"clips": [], "base_path": str(base)}

    summary_path = base / "perception_summary.json"
    if summary_path.exists():
        with open(summary_path) as f:
            data["summary"] = json.load(f)
    else:
        data["summary"] = []

    # Find all annotated clips
    clips_meta_path = DATA_DIR / session / "clips" / "clips_metadata.json"
    if clips_meta_path.exists():
        with open(clips_meta_path) as f:
            clips_meta = json.load(f)
        for cm in clips_meta:
            cid = cm["clip_id"]
            annotated = base / f"{cid}_annotated.mp4"
            objects_f = base / f"{cid}_objects.json"
            ego_f = base / f"{cid}_ego_reasoning.json"

            clip_data = {
                "clip_id": cid,
                "has_annotated": annotated.exists(),
                "annotated_path": str(annotated),
            }

            if objects_f.exists():
                with open(objects_f) as f:
                    clip_data["objects"] = json.load(f)
            else:
                clip_data["objects"] = []

            if ego_f.exists():
                with open(ego_f) as f:
                    clip_data["ego_reasoning"] = json.load(f)
            else:
                clip_data["ego_reasoning"] = []

            data["clips"].append(clip_data)

    return data


# ============================================================================
# Render
# ============================================================================

def render_header():
    st.markdown(CSS, unsafe_allow_html=True)
    st.markdown("""
    <div class="perc-header">
        <div>
            <h1>🧠 Delby Perception</h1>
            <div class="sub">Action Labeling, Trajectory Prediction & Ego Reasoning</div>
        </div>
        <span class="gemini-badge">Powered by Google Gemini</span>
    </div>
    """, unsafe_allow_html=True)


def render_metrics(data):
    summary = data.get("summary", [])
    total_frames = sum(s.get("frames", 0) for s in summary)
    total_gemini = sum(s.get("gemini_calls", 0) for s in summary)
    total_ego = sum(s.get("ego_reasoning_entries", 0) for s in summary)

    st.markdown(f"""
    <div class="metric-row">
        <div class="metric-box blue"><div class="val">{len(summary)}</div><div class="lbl">Clips Processed</div></div>
        <div class="metric-box green"><div class="val">{total_frames:,}</div><div class="lbl">Frames Analyzed</div></div>
        <div class="metric-box yellow"><div class="val">{total_gemini}</div><div class="lbl">Gemini Predictions</div></div>
        <div class="metric-box red"><div class="val">{total_ego}</div><div class="lbl">Ego Reasoning Steps</div></div>
    </div>
    """, unsafe_allow_html=True)


def render_video(clip_data):
    if clip_data["has_annotated"]:
        st.video(clip_data["annotated_path"])
    else:
        st.warning(f"Annotated video for {clip_data['clip_id']} not found. "
                   "Run perception_processor.py first.")


def render_object_table(clip_data):
    objects = clip_data.get("objects", [])
    if not objects:
        st.info("No object data available.")
        return

    # Show latest frame's objects
    latest = objects[-1] if objects else {"objects": []}
    objs = latest.get("objects", [])

    if not objs:
        st.info("No objects detected in latest frame.")
        return

    import pandas as pd
    rows = []
    for o in objs:
        bbox = o.get("bbox", [0, 0, 0, 0])
        behavior = ""
        reasoning = ""
        if o.get("prediction"):
            behavior = o["prediction"].get("behavior", "").replace("_", " ")
            reasoning = o["prediction"].get("reasoning", "")
        rows.append({
            "ID": f"#{o['track_id']}",
            "Class": o["class"],
            "Speed (km/h)": round(o.get("speed_kmph", 0), 1),
            "Heading (°)": round(o.get("heading_deg", 0), 1),
            "BBox [x1,y1,x2,y2]": f"[{bbox[0]:.0f}, {bbox[1]:.0f}, {bbox[2]:.0f}, {bbox[3]:.0f}]",
            "Behavior": behavior,
            "Reasoning": reasoning[:80] if reasoning else "",
        })

    df = pd.DataFrame(rows)
    st.dataframe(df, use_container_width=True, hide_index=True)


def render_ego_reasoning(clip_data):
    entries = clip_data.get("ego_reasoning", [])
    if not entries:
        st.info("No ego reasoning data available.")
        return

    for entry in entries:
        t = entry.get("t", 0)
        speed = entry.get("ego_speed_kmph", 0)
        reasoning = entry.get("reasoning", "")
        n_obj = entry.get("num_objects", 0)

        st.markdown(f"""
        <div class="reasoning-entry">
            <div class="time">t = {t:.1f}s | Frame {entry.get('frame', '?')}</div>
            <div class="speed">Ego: {speed:.1f} km/h | {n_obj} objects in scene</div>
            <div class="text">{reasoning}</div>
        </div>
        """, unsafe_allow_html=True)


def render_legend():
    st.markdown("""
    <div class="legend">
        <b>Annotation Legend:</b><br>
        <span style="color:#ffdc32;">━━━</span> <b>Velocity Vector</b> — Current speed and direction of each detected object<br>
        <span style="color:#00ff50;">● ● ●</span> <b>Predicted Trajectory</b> — Gemini-guided 2-second future path prediction<br>
        <span style="color:#00c8ff;">▲ EGO</span> <b>Ego Indicator</b> — Vehicle speed at bottom center<br>
        <span style="color:#6490ff;">■ REASONING</span> <b>Gemini Reasoning</b> — Ego behavior explanation updated every 5 seconds
    </div>
    """, unsafe_allow_html=True)


def render_algorithm():
    st.markdown("""
    <div class="algo-box">
        <h4>🎯 Object Detection & Tracking</h4>
        <p>YOLOv8 nano runs on every 3rd frame. Objects are tracked across frames using
        <code>IoU-based matching</code> (threshold=0.3). Each tracked object maintains
        a position and velocity history.</p>

        <h4>📐 Velocity Estimation</h4>
        <p>Per-object velocity is computed from frame-to-frame position displacement
        (pixel-space), converted to km/h using calibration of <code>50 px/m</code>
        at 0.2s intervals.</p>

        <h4>🔮 Gemini Trajectory Prediction</h4>
        <p>Every 1 second, each active object's velocity history and scene context
        is sent to <code>Gemini Flash</code>. Gemini predicts behavioral intent
        (continue, slow, turn, stop, lane change) with direction and speed adjustments.
        These are applied to a constant-velocity model to extrapolate 5 future positions
        (green trajectory dots).</p>

        <h4>🧠 Ego Reasoning</h4>
        <p>Every 5 seconds, all object velocities and the ego vehicle's state are sent to
        Gemini. It returns a natural language explanation of the ego vehicle's driving
        behavior — why it's at this speed, how it's responding to surrounding traffic.</p>
    </div>
    """, unsafe_allow_html=True)


# ============================================================================
# Sidebar
# ============================================================================

def render_sidebar(data):
    with st.sidebar:
        st.markdown("### 🔗 Navigation")
        st.markdown("""
        <a style="display:block;padding:6px 12px;background:#111118;border:1px solid rgba(255,255,255,0.08);
        border-radius:6px;color:#4285F4;text-decoration:none;font-weight:600;font-size:0.8rem;margin:4px 0;"
        href="http://18.234.219.178:8501" target="_blank">🛡️ Delby Novus</a>
        <a style="display:block;padding:6px 12px;background:#111118;border:1px solid rgba(255,255,255,0.08);
        border-radius:6px;color:#4285F4;text-decoration:none;font-weight:600;font-size:0.8rem;margin:4px 0;"
        href="http://18.234.219.178:8503" target="_blank">🎥 Delby Studio</a>
        <a style="display:block;padding:6px 12px;background:#111118;border:1px solid rgba(255,255,255,0.08);
        border-radius:6px;color:#4285F4;text-decoration:none;font-weight:600;font-size:0.8rem;margin:4px 0;"
        href="http://18.234.219.178:8502" target="_blank">🚑 Ambulance Optimizer</a>
        """, unsafe_allow_html=True)

        st.markdown("---")

        clips = data.get("clips", [])
        clip_ids = [c["clip_id"] for c in clips if c.get("has_annotated")]
        if not clip_ids:
            clip_ids = [c["clip_id"] for c in clips]

        selected = st.selectbox("Select Clip", clip_ids if clip_ids else ["No clips"])

        st.markdown("---")
        render_legend()

        return selected


# ============================================================================
# Main
# ============================================================================

def main():
    data = load_perception(DEFAULT_SESSION)
    selected_clip = render_sidebar(data)
    render_header()
    render_metrics(data)

    # Find selected clip data
    clip_data = None
    for c in data.get("clips", []):
        if c["clip_id"] == selected_clip:
            clip_data = c
            break

    if clip_data is None:
        st.error("No perception data found. Run perception_processor.py first.")
        return

    st.markdown(f'<div class="section-title">🎬 {selected_clip} — Annotated Analysis</div>',
                unsafe_allow_html=True)
    render_video(clip_data)

    col1, col2 = st.columns([1, 1])

    with col1:
        st.markdown('<div class="section-title">🚗 Detected Objects</div>',
                    unsafe_allow_html=True)
        render_object_table(clip_data)

    with col2:
        st.markdown('<div class="section-title">🧠 Ego Reasoning Timeline</div>',
                    unsafe_allow_html=True)
        render_ego_reasoning(clip_data)

    with st.expander("🧮 Algorithm Details", expanded=False):
        render_algorithm()


if __name__ == "__main__":
    main()
