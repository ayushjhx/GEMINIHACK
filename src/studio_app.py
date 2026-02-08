"""
DELBY STUDIO - Unified Multi-Sensor Viewer
Synchronized playback of cameras, LiDAR, IMU, odometry, and GPS.

Launch: streamlit run src/studio_app.py --server.port 8503 --server.address 0.0.0.0
"""

import os
import json
import base64
import streamlit as st
import streamlit.components.v1 as components
import numpy as np
from pathlib import Path

st.set_page_config(
    page_title="Delby Studio | Multi-Sensor Viewer",
    page_icon="🎥",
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
    --bg: #0a0a0f; --card: #111118; --border: rgba(255,255,255,0.08);
    --accent: #4285F4; --text: #e5e5e5; --text-muted: #888;
}
* { font-family: 'Inter', -apple-system, sans-serif; }
.stApp { background: var(--bg); }
.block-container { padding: 0.8rem 1.5rem !important; max-width: 1920px !important; }

.studio-header {
    display: flex; justify-content: space-between; align-items: center;
    padding: 0.6rem 0 0.8rem 0; border-bottom: 1px solid var(--border);
    margin-bottom: 1rem;
}
.studio-header h1 { font-size: 1.4rem; font-weight: 800; color: white; margin: 0; }
.studio-header .sub { font-size: 0.65rem; color: var(--text-muted);
    text-transform: uppercase; letter-spacing: 2px; margin-top: 2px; }
.gemini-badge {
    background: linear-gradient(135deg, #4285F4, #34A853, #FBBC04, #EA4335);
    -webkit-background-clip: text; -webkit-text-fill-color: transparent;
    font-weight: 700; font-size: 0.8rem;
}

.cam-label {
    font-size: 0.7rem; color: var(--text-muted); text-transform: uppercase;
    letter-spacing: 1px; margin-bottom: 2px; font-weight: 600;
}
.section-title {
    font-size: 0.95rem; font-weight: 700; color: white;
    margin: 0.8rem 0 0.5rem 0; padding-bottom: 0.3rem;
    border-bottom: 1px solid var(--border);
}
.time-display {
    font-size: 1.2rem; font-weight: 700; color: var(--accent);
    font-family: monospace;
}
.metric-sm {
    background: var(--card); border: 1px solid var(--border);
    border-radius: 8px; padding: 8px 12px; text-align: center;
}
.metric-sm .val { font-size: 1.1rem; font-weight: 700; color: white; }
.metric-sm .lbl { font-size: 0.6rem; color: var(--text-muted);
    text-transform: uppercase; letter-spacing: 1px; }
</style>
"""


# ============================================================================
# Data Loading
# ============================================================================

@st.cache_data
def load_studio(session: str):
    base = DATA_DIR / session / "studio"
    data = {}

    for name in ["sync_index", "camera_index", "lidar_index",
                  "imu_data", "odom_data", "gps_data"]:
        path = base / f"{name}.json"
        if path.exists():
            with open(path) as f:
                data[name] = json.load(f)
        else:
            data[name] = [] if "index" in name or "data" in name else {}

    data["base_path"] = str(base)
    return data


def load_camera_image(base_path: str, cam: str, idx: int) -> bytes:
    path = os.path.join(base_path, "cameras", cam, f"frame_{idx:04d}.jpg")
    if os.path.exists(path):
        with open(path, "rb") as f:
            return f.read()
    return None


def load_lidar_image(base_path: str, idx: int) -> bytes:
    path = os.path.join(base_path, "lidar", f"bev_{idx:04d}.jpg")
    if os.path.exists(path):
        with open(path, "rb") as f:
            return f.read()
    return None


def find_nearest_index(data_list, target_t):
    """Binary search for nearest timestamp."""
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
# Render
# ============================================================================

def render_header():
    st.markdown(CSS, unsafe_allow_html=True)
    st.markdown("""
    <div class="studio-header">
        <div>
            <h1>🎥 Delby Studio</h1>
            <div class="sub">Multi-Sensor Capture, Playback & Validation</div>
        </div>
        <span class="gemini-badge">Powered by Google Gemini</span>
    </div>
    """, unsafe_allow_html=True)


def render_cameras(base_path, sync_point):
    """Render 6-camera grid for a sync point."""
    cameras = sync_point.get("cameras", {})
    cam_order = ["front_left", "front", "front_right",
                 "back_left", "back", "back_right"]
    cam_labels = ["Front Left", "Front", "Front Right",
                  "Back Left", "Back", "Back Right"]

    cols = st.columns(3)
    for i, (cam, label) in enumerate(zip(cam_order, cam_labels)):
        col = cols[i % 3]
        if i == 3:
            cols = st.columns(3)
        col_actual = cols[i % 3]

        with col_actual:
            st.markdown(f'<div class="cam-label">{label}</div>', unsafe_allow_html=True)
            idx = cameras.get(cam)
            if idx is not None:
                img = load_camera_image(base_path, cam, idx)
                if img:
                    st.image(img, use_container_width=True)
                else:
                    st.info("Frame not available")
            else:
                st.info("No data")


def render_lidar(base_path, sync_point):
    """Render LiDAR bird's-eye view."""
    idx = sync_point.get("lidar_idx")
    if idx is not None:
        img = load_lidar_image(base_path, idx)
        if img:
            st.image(img, caption="Bird's-Eye View (top-down, color = height)",
                     use_container_width=True)
            return
    st.info("No LiDAR data at this time step")


def render_gps_map(gps_data, current_t):
    """Render GPS position on a simple map."""
    try:
        import folium
        from streamlit_folium import st_folium
        HAS_FOLIUM_ST = True
    except ImportError:
        HAS_FOLIUM_ST = False

    if not gps_data:
        st.info("No GPS data")
        return

    # Find current position
    idx = find_nearest_index(gps_data, current_t)
    current = gps_data[idx]

    # Build trail (every 10th point up to current time)
    trail = [(g["lat"], g["lon"]) for g in gps_data[:idx + 1:5]]
    if not trail:
        trail = [(current["lat"], current["lon"])]

    if HAS_FOLIUM_ST:
        m = folium.Map(location=[current["lat"], current["lon"]],
                       zoom_start=17, tiles="CartoDB dark_matter")
        if len(trail) > 1:
            folium.PolyLine(trail, color="#4285F4", weight=3, opacity=0.7).add_to(m)
        folium.CircleMarker([current["lat"], current["lon"]],
                            radius=6, color="#EA4335", fill=True,
                            fill_opacity=1.0, popup="Current").add_to(m)
        st_folium(m, height=300, use_container_width=True)
    else:
        # Fallback: embed raw folium HTML
        import folium as fl
        m = fl.Map(location=[current["lat"], current["lon"]],
                   zoom_start=17, tiles="CartoDB dark_matter")
        if len(trail) > 1:
            fl.PolyLine(trail, color="#4285F4", weight=3, opacity=0.7).add_to(m)
        fl.CircleMarker([current["lat"], current["lon"]],
                        radius=6, color="#EA4335", fill=True,
                        fill_opacity=1.0).add_to(m)
        html = m._repr_html_()
        components.html(html, height=300)


def render_imu_chart(imu_data, current_t):
    """Render IMU acceleration and angular velocity charts."""
    if not imu_data:
        st.info("No IMU data")
        return

    # Window: show ±30s around current time
    window = [d for d in imu_data if current_t - 30 <= d["t"] <= current_t + 30]
    if not window:
        window = imu_data[:100]

    import plotly.graph_objects as go
    from plotly.subplots import make_subplots

    fig = make_subplots(rows=2, cols=1, shared_xaxes=True,
                        subplot_titles=("Acceleration (m/s²)", "Angular Velocity (rad/s)"),
                        vertical_spacing=0.12)

    times = [d["t"] for d in window]

    # Acceleration
    for axis, color, name in [("ax", "#4285F4", "X (fwd)"),
                               ("ay", "#EA4335", "Y (lat)"),
                               ("az", "#34A853", "Z (vert)")]:
        fig.add_trace(go.Scatter(
            x=times, y=[d[axis] for d in window],
            mode="lines", name=name, line=dict(color=color, width=1.5),
        ), row=1, col=1)

    # Angular velocity
    for axis, color, name in [("gx", "#4285F4", "Roll"),
                               ("gy", "#EA4335", "Pitch"),
                               ("gz", "#FBBC04", "Yaw")]:
        fig.add_trace(go.Scatter(
            x=times, y=[d[axis] for d in window],
            mode="lines", name=name, line=dict(color=color, width=1.5),
        ), row=2, col=1)

    # Current time cursor
    for row in [1, 2]:
        fig.add_vline(x=current_t, line_dash="dash", line_color="#ffffff",
                      line_width=1, opacity=0.5, row=row, col=1)

    fig.update_layout(
        height=300, template="plotly_dark",
        paper_bgcolor="#0a0a0f", plot_bgcolor="#111118",
        margin=dict(l=40, r=10, t=30, b=30),
        legend=dict(orientation="h", yanchor="bottom", y=1.02, font=dict(size=10)),
        font=dict(size=10),
    )
    st.plotly_chart(fig, use_container_width=True)


def render_odom_chart(odom_data, current_t):
    """Render odometry speed chart."""
    if not odom_data:
        st.info("No odometry data")
        return

    window = [d for d in odom_data if current_t - 30 <= d["t"] <= current_t + 30]
    if not window:
        window = odom_data[:100]

    import plotly.graph_objects as go

    fig = go.Figure()
    times = [d["t"] for d in window]
    speeds = [d["speed_kmph"] for d in window]

    fig.add_trace(go.Scatter(
        x=times, y=speeds, mode="lines", name="Speed",
        line=dict(color="#4285F4", width=2),
        fill="tozeroy", fillcolor="rgba(66,133,244,0.1)",
    ))
    fig.add_vline(x=current_t, line_dash="dash", line_color="#ffffff",
                  line_width=1, opacity=0.5)

    fig.update_layout(
        height=200, template="plotly_dark",
        paper_bgcolor="#0a0a0f", plot_bgcolor="#111118",
        margin=dict(l=40, r=10, t=10, b=30),
        yaxis_title="Speed (km/h)",
        font=dict(size=10),
        showlegend=False,
    )
    st.plotly_chart(fig, use_container_width=True)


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
        href="http://18.234.219.178:8504" target="_blank">🧠 Delby Perception</a>
        """, unsafe_allow_html=True)

        st.markdown("---")
        st.markdown("### 📂 Session")
        sessions = []
        if DATA_DIR.exists():
            for d in sorted(DATA_DIR.iterdir()):
                if d.is_dir() and (d / "studio").exists():
                    sessions.append(d.name)
        session = st.selectbox("Select", sessions if sessions else [DEFAULT_SESSION])

        st.markdown("---")
        st.markdown("### ℹ️ Sensor Summary")
        sync = data.get("sync_index", [])
        st.markdown(f"""
        - **Time steps**: {len(sync)}
        - **Duration**: {sync[-1]['t']:.0f}s
        - **Cameras**: 6 synchronized
        - **LiDAR**: {len(data.get('lidar_index', []))} frames
        - **IMU**: {len(data.get('imu_data', []))} samples
        - **GPS**: {len(data.get('gps_data', []))} points
        """) if sync else None

        return session


# ============================================================================
# Main
# ============================================================================

def main():
    data = load_studio(DEFAULT_SESSION)
    session = render_sidebar(data)

    if session != DEFAULT_SESSION:
        data = load_studio(session)

    render_header()

    sync = data.get("sync_index", [])
    if not sync:
        st.error("No studio data found. Run studio_extractor.py first.")
        return

    max_t = sync[-1]["t"]

    # Timeline controls
    col_slider, col_time = st.columns([5, 1])
    with col_slider:
        t = st.slider("Timeline", 0.0, max_t, 0.0, step=2.0,
                       format="%.0fs", label_visibility="collapsed")
    with col_time:
        minutes = int(t // 60)
        seconds = int(t % 60)
        st.markdown(f'<div class="time-display">{minutes:02d}:{seconds:02d}</div>',
                    unsafe_allow_html=True)

    # Find nearest sync point
    sync_idx = find_nearest_index(sync, t)
    sync_point = sync[sync_idx]

    # Current speed from odometry
    odom = data.get("odom_data", [])
    odom_idx = find_nearest_index(odom, t) if odom else -1
    speed = odom[odom_idx]["speed_kmph"] if odom_idx >= 0 else 0

    gps = data.get("gps_data", [])
    gps_idx = find_nearest_index(gps, t) if gps else -1
    lat = gps[gps_idx]["lat"] if gps_idx >= 0 else 0
    lon = gps[gps_idx]["lon"] if gps_idx >= 0 else 0

    # Quick metrics
    m1, m2, m3, m4 = st.columns(4)
    m1.markdown(f'<div class="metric-sm"><div class="val">{speed:.1f} km/h</div><div class="lbl">Speed</div></div>',
                unsafe_allow_html=True)
    m2.markdown(f'<div class="metric-sm"><div class="val">{t:.1f}s</div><div class="lbl">Time</div></div>',
                unsafe_allow_html=True)
    m3.markdown(f'<div class="metric-sm"><div class="val">{lat:.5f}</div><div class="lbl">Latitude</div></div>',
                unsafe_allow_html=True)
    m4.markdown(f'<div class="metric-sm"><div class="val">{lon:.5f}</div><div class="lbl">Longitude</div></div>',
                unsafe_allow_html=True)

    st.markdown("")

    # Camera grid
    st.markdown('<div class="section-title">📷 Multi-Camera View</div>', unsafe_allow_html=True)
    render_cameras(data["base_path"], sync_point)

    st.markdown("")

    # LiDAR + GPS row
    col_lidar, col_gps = st.columns([1, 1])
    with col_lidar:
        st.markdown('<div class="section-title">📡 LiDAR Bird\'s-Eye View</div>',
                    unsafe_allow_html=True)
        render_lidar(data["base_path"], sync_point)

    with col_gps:
        st.markdown('<div class="section-title">🌍 GPS Position</div>',
                    unsafe_allow_html=True)
        render_gps_map(gps, t)

    # IMU + Odometry charts
    st.markdown('<div class="section-title">📈 IMU & Telemetry</div>', unsafe_allow_html=True)
    render_imu_chart(data.get("imu_data", []), t)

    st.markdown('<div class="section-title">🚗 Vehicle Speed</div>', unsafe_allow_html=True)
    render_odom_chart(odom, t)


if __name__ == "__main__":
    main()
