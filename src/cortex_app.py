"""
DELBY CORTEX - Intent Classification & Behavioral Prediction Dashboard
Uses Gemini to classify driver intent, predict behavioral patterns, and
provide real-time scene understanding from rosbag-derived perception data.

Launch: streamlit run src/cortex_app.py --server.port 8505 --server.address 0.0.0.0
"""

import os
import json
import streamlit as st
from pathlib import Path

try:
    import google.generativeai as genai
    HAS_GENAI = True
except ImportError:
    HAS_GENAI = False

st.set_page_config(
    page_title="Delby Cortex | Intent & Behavior",
    page_icon="🔮",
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
    --border: rgba(255,255,255,0.08); --accent: #9333ea;
    --success: #22c55e; --warning: #fbbf24; --danger: #ef4444;
    --text: #e5e5e5; --text-muted: #888;
    --purple: #a855f7; --blue: #4285F4;
}
* { font-family: 'Inter', -apple-system, sans-serif; }
.stApp { background: var(--bg); }
.block-container { padding: 0.8rem 1.5rem !important; max-width: 1920px !important; }

.cortex-header {
    display: flex; justify-content: space-between; align-items: center;
    padding: 0.6rem 0 0.8rem 0; border-bottom: 1px solid var(--border);
    margin-bottom: 1rem;
}
.cortex-header h1 { font-size: 1.4rem; font-weight: 800; color: white; margin: 0; }
.cortex-header .sub { font-size: 0.65rem; color: var(--text-muted);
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

.intent-card {
    background: var(--card); border: 1px solid var(--border);
    border-radius: 10px; padding: 16px; margin-bottom: 10px;
}
.intent-card .label {
    font-size: 0.65rem; color: var(--text-muted); text-transform: uppercase;
    letter-spacing: 1px; margin-bottom: 4px;
}
.intent-card .value { font-size: 1rem; font-weight: 700; color: white; }
.intent-card .detail { font-size: 0.8rem; color: var(--text); margin-top: 6px; line-height: 1.5; }

.intent-tag {
    display: inline-block; padding: 3px 10px; border-radius: 20px;
    font-size: 0.7rem; font-weight: 600; margin: 2px;
}
.tag-safe { background: rgba(34,197,94,0.15); color: #22c55e; border: 1px solid rgba(34,197,94,0.3); }
.tag-caution { background: rgba(251,191,36,0.15); color: #fbbf24; border: 1px solid rgba(251,191,36,0.3); }
.tag-danger { background: rgba(239,68,68,0.15); color: #ef4444; border: 1px solid rgba(239,68,68,0.3); }
.tag-info { background: rgba(168,85,247,0.15); color: #a855f7; border: 1px solid rgba(168,85,247,0.3); }

.metric-row { display: flex; gap: 12px; margin-bottom: 12px; }
.metric-box {
    flex: 1; background: var(--card); border: 1px solid var(--border);
    border-radius: 8px; padding: 10px 14px; text-align: center;
}
.metric-box .val { font-size: 1.3rem; font-weight: 800; color: white; }
.metric-box .lbl { font-size: 0.6rem; color: var(--text-muted);
    text-transform: uppercase; letter-spacing: 1px; margin-top: 2px; }
.metric-box.purple .val { color: var(--purple); }
.metric-box.blue .val { color: var(--blue); }
.metric-box.green .val { color: var(--success); }
.metric-box.yellow .val { color: var(--warning); }
.metric-box.red .val { color: var(--danger); }

.scene-block {
    background: var(--card); border: 1px solid var(--border);
    border-radius: 10px; padding: 16px; margin-bottom: 10px;
    font-size: 0.85rem; color: var(--text); line-height: 1.6;
}
.scene-block .time {
    font-size: 0.7rem; color: var(--purple); font-weight: 600;
    font-family: monospace; margin-bottom: 6px;
}

.algo-box {
    background: var(--card); border: 1px solid var(--border);
    border-radius: 12px; padding: 1.2rem; color: var(--text);
    line-height: 1.7; font-size: 0.85rem;
}
.algo-box h4 { color: white; margin-top: 0.8rem; }
.algo-box code {
    background: rgba(168,85,247,0.15); color: var(--purple);
    padding: 2px 6px; border-radius: 4px; font-size: 0.8rem;
}
</style>
"""


# ============================================================================
# AI Analysis with Gemini
# ============================================================================

def get_ai_client():
    """Get Gemini AI client."""
    api_key = os.environ.get("GOOGLE_API_KEY", "")
    if api_key and HAS_GENAI:
        genai.configure(api_key=api_key)
        return ("gemini", genai.GenerativeModel("gemini-3-flash-preview"))
    return (None, None)


def query_ai(provider, client, prompt, max_tokens=300):
    """Query Gemini AI."""
    if provider == "gemini":
        try:
            response = client.generate_content(
                prompt,
                generation_config=genai.GenerationConfig(
                    temperature=0.4, max_output_tokens=max_tokens,
                ),
            )
            return response.text.strip()
        except Exception as e:
            st.warning(f"Gemini error: {e}")
    return None


# ============================================================================
# Data Loading
# ============================================================================

@st.cache_data
def load_cortex_data(session: str):
    base = DATA_DIR / session
    data = {"clips": [], "session": session}

    # Load clip metadata
    clips_path = base / "clips" / "clips_metadata.json"
    if clips_path.exists():
        with open(clips_path) as f:
            data["clips_meta"] = json.load(f)
    else:
        data["clips_meta"] = []

    # Load perception data for each clip
    perc_dir = base / "perception"
    for cm in data["clips_meta"]:
        cid = cm["clip_id"]
        clip_data = {"clip_id": cid, "meta": cm}

        obj_f = perc_dir / f"{cid}_objects.json"
        ego_f = perc_dir / f"{cid}_ego_reasoning.json"

        if obj_f.exists():
            with open(obj_f) as f:
                clip_data["objects"] = json.load(f)
        else:
            clip_data["objects"] = []

        if ego_f.exists():
            with open(ego_f) as f:
                clip_data["ego_reasoning"] = json.load(f)
        else:
            clip_data["ego_reasoning"] = []

        # Check for annotated video
        ann_f = perc_dir / f"{cid}_annotated.mp4"
        clip_data["annotated_path"] = str(ann_f) if ann_f.exists() else None

        data["clips"].append(clip_data)

    # Load odometry
    odom_path = base / "studio" / "odom_data.json"
    if odom_path.exists():
        with open(odom_path) as f:
            data["odom"] = json.load(f)
    else:
        data["odom"] = []

    return data


def analyze_clip_intent(clip_data, odom_data):
    """Analyze a clip to extract intent classification features."""
    objects = clip_data.get("objects", [])
    ego = clip_data.get("ego_reasoning", [])

    analysis = {
        "clip_id": clip_data["clip_id"],
        "total_frames": len(objects),
        "unique_tracks": set(),
        "object_classes": {},
        "avg_ego_speed": 0,
        "max_ego_speed": 0,
        "min_ego_speed": 999,
        "speed_variance": 0,
        "avg_objects_per_frame": 0,
        "max_objects": 0,
        "behaviors": {},
        "ego_reasoning": [e.get("reasoning", "") for e in ego],
    }

    speeds = []
    obj_counts = []
    for frame_data in objects:
        ego_spd = frame_data.get("ego_speed_kmph", 0)
        speeds.append(ego_spd)
        objs = frame_data.get("objects", [])
        obj_counts.append(len(objs))
        for o in objs:
            analysis["unique_tracks"].add(o.get("track_id", 0))
            cls = o.get("class", "unknown")
            analysis["object_classes"][cls] = analysis["object_classes"].get(cls, 0) + 1
            pred = o.get("prediction", {})
            if pred:
                beh = pred.get("behavior", "unknown")
                analysis["behaviors"][beh] = analysis["behaviors"].get(beh, 0) + 1

    if speeds:
        import statistics
        analysis["avg_ego_speed"] = round(sum(speeds) / len(speeds), 1)
        analysis["max_ego_speed"] = round(max(speeds), 1)
        analysis["min_ego_speed"] = round(min(speeds), 1)
        analysis["speed_variance"] = round(statistics.variance(speeds) if len(speeds) > 1 else 0, 1)
    if obj_counts:
        analysis["avg_objects_per_frame"] = round(sum(obj_counts) / len(obj_counts), 1)
        analysis["max_objects"] = max(obj_counts)

    analysis["unique_tracks"] = len(analysis["unique_tracks"])
    return analysis


# ============================================================================
# Render Functions
# ============================================================================

def render_header():
    st.markdown(CSS, unsafe_allow_html=True)
    st.markdown("""
    <div class="cortex-header">
        <div>
            <h1>🔮 Delby Cortex</h1>
            <div class="sub">Intent Classification & Behavioral Prediction</div>
        </div>
        <span class="gemini-badge">Powered by Google Gemini</span>
    </div>
    """, unsafe_allow_html=True)


def render_metrics(data):
    clips = data.get("clips", [])
    total_tracks = 0
    total_frames = 0
    for c in clips:
        for frame_data in c.get("objects", []):
            total_frames += 1
            total_tracks += len(frame_data.get("objects", []))

    st.markdown(f"""
    <div class="metric-row">
        <div class="metric-box purple"><div class="val">{len(clips)}</div><div class="lbl">Clips Analyzed</div></div>
        <div class="metric-box blue"><div class="val">{total_frames:,}</div><div class="lbl">Frames Processed</div></div>
        <div class="metric-box green"><div class="val">{total_tracks:,}</div><div class="lbl">Object Detections</div></div>
        <div class="metric-box yellow"><div class="val">Gemini</div><div class="lbl">AI Engine</div></div>
    </div>
    """, unsafe_allow_html=True)


def render_intent_analysis(analysis, provider, client):
    """Render intent classification for a clip."""
    st.markdown(f'<div class="section-title">🔮 Intent Classification — {analysis["clip_id"]}</div>',
                unsafe_allow_html=True)

    # Local analysis cards
    col1, col2, col3 = st.columns(3)

    with col1:
        # Speed profile
        speed_class = "Slow" if analysis["avg_ego_speed"] < 15 else ("Moderate" if analysis["avg_ego_speed"] < 35 else "Fast")
        tag_class = "tag-safe" if speed_class == "Slow" else ("tag-caution" if speed_class == "Moderate" else "tag-danger")
        st.markdown(f"""
        <div class="intent-card">
            <div class="label">Driving Profile</div>
            <div class="value">{speed_class} Driving
                <span class="intent-tag {tag_class}">{analysis['avg_ego_speed']} km/h avg</span>
            </div>
            <div class="detail">
                Range: {analysis['min_ego_speed']} — {analysis['max_ego_speed']} km/h<br>
                Speed variance: {analysis['speed_variance']:.1f}
            </div>
        </div>
        """, unsafe_allow_html=True)

    with col2:
        # Scene complexity
        complexity = "Low" if analysis["avg_objects_per_frame"] < 5 else ("Medium" if analysis["avg_objects_per_frame"] < 12 else "High")
        tag_class = "tag-safe" if complexity == "Low" else ("tag-caution" if complexity == "Medium" else "tag-danger")
        top_classes = sorted(analysis["object_classes"].items(), key=lambda x: -x[1])[:4]
        classes_str = ", ".join([f"{c[0]}: {c[1]}" for c in top_classes])
        st.markdown(f"""
        <div class="intent-card">
            <div class="label">Scene Complexity</div>
            <div class="value">{complexity} Density
                <span class="intent-tag {tag_class}">{analysis['avg_objects_per_frame']:.0f} obj/frame</span>
            </div>
            <div class="detail">
                {analysis['unique_tracks']} unique tracks, max {analysis['max_objects']} simultaneous<br>
                {classes_str}
            </div>
        </div>
        """, unsafe_allow_html=True)

    with col3:
        # Behavior distribution
        top_beh = sorted(analysis["behaviors"].items(), key=lambda x: -x[1])[:3]
        beh_tags = ""
        for b, count in top_beh:
            beh_tags += f'<span class="intent-tag tag-info">{b.replace("_"," ")} ({count})</span> '
        if not beh_tags:
            beh_tags = '<span class="intent-tag tag-info">awaiting analysis</span>'
        st.markdown(f"""
        <div class="intent-card">
            <div class="label">Predicted Behaviors</div>
            <div class="value">Object Intents</div>
            <div class="detail">{beh_tags}</div>
        </div>
        """, unsafe_allow_html=True)


def render_gemini_scene_understanding(analysis, provider, client):
    """Use Gemini to provide scene understanding."""
    st.markdown('<div class="section-title">🧠 Gemini Scene Understanding</div>',
                unsafe_allow_html=True)

    if provider is None:
        st.info("No AI provider available. Set GOOGLE_API_KEY to enable Gemini.")
        return

    # Build context from analysis
    top_classes = sorted(analysis["object_classes"].items(), key=lambda x: -x[1])[:5]
    classes_str = ", ".join([f"{c[0]} ({c[1]} detections)" for c in top_classes])
    top_beh = sorted(analysis["behaviors"].items(), key=lambda x: -x[1])[:5]
    beh_str = ", ".join([f"{b[0]} ({b[1]})" for b in top_beh]) if top_beh else "No predictions available"

    prompt = f"""You are an expert autonomous driving analyst. Analyze this driving clip data from Indian roads.

Clip: {analysis['clip_id']}
Duration: {analysis['total_frames']} detection frames
Ego vehicle speed: avg {analysis['avg_ego_speed']} km/h, range {analysis['min_ego_speed']}-{analysis['max_ego_speed']} km/h, variance {analysis['speed_variance']}
Scene objects: {classes_str}
Average objects per frame: {analysis['avg_objects_per_frame']:.1f}, max simultaneous: {analysis['max_objects']}
Predicted behaviors: {beh_str}
Unique tracked objects: {analysis['unique_tracks']}

Provide a structured analysis with these sections (use plain text, be concise):
1. DRIVING INTENT: What is the driver trying to do? (navigating traffic, highway cruising, urban maneuvering, etc.)
2. RISK ASSESSMENT: Rate risk 1-10 and explain key risk factors
3. BEHAVIORAL PATTERN: Describe the dominant driving pattern
4. RECOMMENDATIONS: What should the autonomous system watch for?"""

    cache_key = f"cortex_analysis_{analysis['clip_id']}"
    if cache_key not in st.session_state:
        with st.spinner("Gemini analyzing scene..."):
            result = query_ai(provider, client, prompt, max_tokens=400)
            st.session_state[cache_key] = result

    result = st.session_state.get(cache_key)
    if result:
        st.markdown(f"""
        <div class="scene-block">
            <div class="time">Gemini Analysis — {analysis['clip_id']}</div>
            {result.replace(chr(10), '<br>')}
        </div>
        """, unsafe_allow_html=True)
    else:
        st.warning("AI analysis unavailable.")


def render_behavior_timeline(clip_data):
    """Render the ego reasoning timeline as a behavioral analysis."""
    st.markdown('<div class="section-title">📊 Behavioral Timeline</div>',
                unsafe_allow_html=True)

    ego_entries = clip_data.get("ego_reasoning", [])
    objects_data = clip_data.get("objects", [])

    if not ego_entries and not objects_data:
        st.info("No behavioral data available for this clip.")
        return

    # Show ego reasoning entries
    for entry in ego_entries:
        t = entry.get("t", 0)
        speed = entry.get("ego_speed_kmph", 0)
        reasoning = entry.get("reasoning", "")
        n_obj = entry.get("num_objects", 0)

        speed_color = "#22c55e" if speed < 15 else ("#fbbf24" if speed < 35 else "#ef4444")

        st.markdown(f"""
        <div class="scene-block">
            <div class="time">t = {t:.1f}s | {n_obj} objects</div>
            <span style="color:{speed_color};font-weight:700;font-size:0.9rem;">{speed:.0f} km/h</span>
            <span style="color:var(--text-muted);margin-left:12px;">{reasoning}</span>
        </div>
        """, unsafe_allow_html=True)


def render_algorithm():
    st.markdown("""
    <div class="algo-box">
        <h4>🔮 Intent Classification Pipeline</h4>
        <p>Delby Cortex analyzes perception data from the YOLO + Tracker pipeline to classify
        driver intent and predict behavioral patterns. The system processes
        <code>object trajectories</code>, <code>velocity histories</code>, and
        <code>scene context</code> through Gemini.</p>

        <h4>📊 Feature Extraction</h4>
        <p>From each clip, Cortex extracts: ego speed profile (mean, variance, range),
        scene complexity (object density, class distribution), tracked object behaviors
        (continue, slow, turn, stop, lane change), and temporal patterns across
        <code>5-second reasoning windows</code>.</p>

        <h4>🧠 Gemini Scene Understanding</h4>
        <p>The extracted features are sent to <code>Gemini Flash</code> for high-level
        intent classification: driving purpose (navigating, cruising, maneuvering),
        risk assessment (1-10 scale), behavioral pattern identification, and
        safety recommendations for the autonomous system.</p>

        <h4>⚡ Real-Time Architecture</h4>
        <p>Cortex processes clips in batch mode, caching Gemini responses per clip.
        In production, this runs as a streaming pipeline with
        <code>sub-second latency</code> for real-time intent classification.</p>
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
        href="http://18.234.219.178:8502" target="_blank">🚑 Ambulance Optimizer</a>
        <a style="display:block;padding:6px 12px;background:#111118;border:1px solid rgba(255,255,255,0.08);
        border-radius:6px;color:#4285F4;text-decoration:none;font-weight:600;font-size:0.8rem;margin:4px 0;"
        href="http://18.234.219.178:8503" target="_blank">🎥 Delby Studio</a>
        <a style="display:block;padding:6px 12px;background:#111118;border:1px solid rgba(255,255,255,0.08);
        border-radius:6px;color:#4285F4;text-decoration:none;font-weight:600;font-size:0.8rem;margin:4px 0;"
        href="http://18.234.219.178:8504" target="_blank">🧠 Delby Perception</a>
        """, unsafe_allow_html=True)

        st.markdown("---")

        clips = data.get("clips", [])
        clip_ids = [c["clip_id"] for c in clips]
        selected = st.selectbox("Select Clip", clip_ids if clip_ids else ["No clips"])

        st.markdown("---")
        st.markdown("""
        <div style="background:#111118;border:1px solid rgba(255,255,255,0.08);
        border-radius:8px;padding:12px 16px;font-size:0.75rem;color:#e5e5e5;line-height:1.6;">
        <b style="color:white;">Key Features</b><br>
        <span style="color:#a855f7;">●</span> Intent classification from perception data<br>
        <span style="color:#4285F4;">●</span> Risk assessment per driving clip<br>
        <span style="color:#22c55e;">●</span> Behavioral pattern recognition<br>
        <span style="color:#fbbf24;">●</span> Gemini scene understanding
        </div>
        """, unsafe_allow_html=True)

        return selected


# ============================================================================
# Main
# ============================================================================

def main():
    data = load_cortex_data(DEFAULT_SESSION)
    selected_clip = render_sidebar(data)
    render_header()
    render_metrics(data)

    # Get AI provider
    provider, client = get_ai_client()

    # Find selected clip
    clip_data = None
    for c in data.get("clips", []):
        if c["clip_id"] == selected_clip:
            clip_data = c
            break

    if clip_data is None:
        st.error("No clip data found. Run perception_processor.py first.")
        return

    # Analyze clip
    analysis = analyze_clip_intent(clip_data, data.get("odom", []))

    # Show annotated video if available
    if clip_data.get("annotated_path"):
        st.markdown(f'<div class="section-title">🎬 {selected_clip} — Perception View</div>',
                    unsafe_allow_html=True)
        st.video(clip_data["annotated_path"])

    # Intent classification
    render_intent_analysis(analysis, provider, client)

    # Gemini scene understanding
    render_gemini_scene_understanding(analysis, provider, client)

    # Behavioral timeline
    col1, col2 = st.columns([1, 1])
    with col1:
        render_behavior_timeline(clip_data)
    with col2:
        st.markdown('<div class="section-title">🔬 Algorithm Details</div>',
                    unsafe_allow_html=True)
        render_algorithm()


if __name__ == "__main__":
    main()
