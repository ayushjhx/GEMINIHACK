"""
DELBY NOVUS - Ambulance Placement Optimizer Dashboard
Visualizes GPS risk analysis and optimal ambulance placement results.

Launch: streamlit run src/ambulance_dashboard.py --server.port 8502 --server.address 0.0.0.0
"""

import os
import json
import streamlit as st
import streamlit.components.v1 as components
import numpy as np
from pathlib import Path

# ============================================================================
# Configuration
# ============================================================================

st.set_page_config(
    page_title="Delby Novus | Ambulance Optimizer",
    page_icon="🚑",
    layout="wide",
    initial_sidebar_state="expanded",
)

DATA_DIR = Path(os.environ.get("DELBY_DATA_DIR", "./data/processed"))
DEFAULT_SESSION = "rosbag2_2026_01_05-16_34_18"

# ============================================================================
# CSS — Dark theme matching the main Delby Novus app
# ============================================================================

DASHBOARD_CSS = """
<style>
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&display=swap');

    :root {
        --bg: #0a0a0f;
        --card: #111118;
        --card-hover: #16161f;
        --border: rgba(255,255,255,0.08);
        --accent: #4285F4;
        --success: #22c55e;
        --warning: #fbbf24;
        --danger: #ef4444;
        --text: #e5e5e5;
        --text-muted: #888;
    }

    * { font-family: 'Inter', -apple-system, sans-serif; }
    .stApp { background: var(--bg); }
    .block-container { padding: 1rem 2rem !important; max-width: 1920px !important; }

    .header-bar {
        display: flex; justify-content: space-between; align-items: center;
        padding: 0.8rem 0 1.2rem 0; border-bottom: 1px solid var(--border);
        margin-bottom: 1.5rem;
    }
    .header-bar h1 {
        font-size: 1.6rem; font-weight: 800; color: white;
        margin: 0; letter-spacing: -0.5px;
    }
    .header-bar .subtitle {
        font-size: 0.7rem; color: var(--text-muted);
        text-transform: uppercase; letter-spacing: 2px; margin-top: 2px;
    }
    .gemini-badge {
        background: linear-gradient(135deg, #4285F4, #34A853, #FBBC04, #EA4335);
        -webkit-background-clip: text; -webkit-text-fill-color: transparent;
        font-weight: 700; font-size: 0.85rem;
    }

    .metric-card {
        background: var(--card); border: 1px solid var(--border);
        border-radius: 12px; padding: 1.2rem 1.5rem; text-align: center;
    }
    .metric-card .value {
        font-size: 2rem; font-weight: 800; color: white; margin: 0;
    }
    .metric-card .label {
        font-size: 0.75rem; color: var(--text-muted);
        text-transform: uppercase; letter-spacing: 1px; margin-top: 4px;
    }
    .metric-card.accent .value { color: var(--accent); }
    .metric-card.success .value { color: var(--success); }
    .metric-card.warning .value { color: var(--warning); }
    .metric-card.danger .value { color: var(--danger); }

    .section-title {
        font-size: 1.1rem; font-weight: 700; color: white;
        margin: 1.5rem 0 0.8rem 0; padding-bottom: 0.4rem;
        border-bottom: 1px solid var(--border);
    }

    .data-table {
        width: 100%; border-collapse: collapse; font-size: 0.85rem;
    }
    .data-table th {
        text-align: left; padding: 8px 12px; color: var(--text-muted);
        font-weight: 600; font-size: 0.7rem; text-transform: uppercase;
        letter-spacing: 1px; border-bottom: 1px solid var(--border);
    }
    .data-table td {
        padding: 10px 12px; color: var(--text);
        border-bottom: 1px solid rgba(255,255,255,0.04);
    }
    .data-table tr:hover td { background: var(--card-hover); }

    .risk-bar {
        height: 6px; border-radius: 3px; background: rgba(255,255,255,0.06);
        position: relative; width: 80px; display: inline-block;
    }
    .risk-bar-fill {
        height: 100%; border-radius: 3px; position: absolute; left: 0; top: 0;
    }

    .algo-box {
        background: var(--card); border: 1px solid var(--border);
        border-radius: 12px; padding: 1.5rem; color: var(--text);
        line-height: 1.7; font-size: 0.9rem;
    }
    .algo-box h4 { color: white; margin-top: 1rem; }
    .algo-box code {
        background: rgba(66, 133, 244, 0.15); color: var(--accent);
        padding: 2px 6px; border-radius: 4px; font-size: 0.8rem;
    }

    .link-btn {
        display: inline-block; padding: 8px 16px; background: var(--card);
        border: 1px solid var(--border); border-radius: 8px;
        color: var(--accent); text-decoration: none; font-weight: 600;
        font-size: 0.85rem; transition: background 0.2s;
    }
    .link-btn:hover { background: var(--card-hover); }
</style>
"""


# ============================================================================
# Data Loading
# ============================================================================

@st.cache_data
def load_analysis(session: str):
    base = DATA_DIR / session / "ambulance_analysis"
    data = {}

    for name in ["gps_clips", "risk_hotspots", "ambulance_placements"]:
        path = base / f"{name}.json"
        if path.exists():
            with open(path) as f:
                data[name] = json.load(f)
        else:
            data[name] = []

    dist_path = base / "distance_matrix.npy"
    if dist_path.exists():
        data["distance_matrix"] = np.load(dist_path)
    else:
        data["distance_matrix"] = None

    map_path = base / "ambulance_map.html"
    if map_path.exists():
        with open(map_path) as f:
            data["map_html"] = f.read()
    else:
        data["map_html"] = None

    return data


def risk_color(score):
    if score >= 7:
        return "#ef4444"
    elif score >= 4:
        return "#fbbf24"
    return "#22c55e"


def risk_label(score):
    if score >= 7:
        return "High"
    elif score >= 4:
        return "Moderate"
    return "Low"


# ============================================================================
# Render Functions
# ============================================================================

def render_header():
    st.markdown(DASHBOARD_CSS, unsafe_allow_html=True)
    st.markdown("""
    <div class="header-bar">
        <div>
            <h1>🚑 Delby Novus — Ambulance Placement Optimizer</h1>
            <div class="subtitle">Forensic Risk Analysis & Emergency Response Optimization</div>
        </div>
        <div>
            <span class="gemini-badge">Powered by Google Gemini</span>
        </div>
    </div>
    """, unsafe_allow_html=True)


def render_metrics(data):
    clips = data.get("gps_clips", [])
    hotspots = data.get("risk_hotspots", [])
    placements = data.get("ambulance_placements", [])
    total_gps = sum(c.get("num_gps_points", 0) for c in clips)

    cols = st.columns(4)
    metrics = [
        ("accent", f"{total_gps:,}", "GPS Points Extracted"),
        ("success", str(len(clips)), "Clips Analyzed"),
        ("warning", str(len(hotspots)), "Risk Hotspots"),
        ("danger", str(len(placements)), "Ambulances Placed"),
    ]
    for col, (cls, val, label) in zip(cols, metrics):
        col.markdown(f"""
        <div class="metric-card {cls}">
            <div class="value">{val}</div>
            <div class="label">{label}</div>
        </div>
        """, unsafe_allow_html=True)


def render_map(data):
    st.markdown('<div class="section-title">📍 Interactive Route & Placement Map</div>',
                unsafe_allow_html=True)
    if data.get("map_html"):
        components.html(data["map_html"], height=620, scrolling=False)
    else:
        st.warning("No map data available. Run the ambulance optimizer first.")


def render_clip_table(data):
    clips = data.get("gps_clips", [])
    if not clips:
        st.info("No clip data available.")
        return

    rows = ""
    for c in clips:
        risk = c.get("risk_score", 0)
        color = risk_color(risk)
        label = risk_label(risk)
        pct = min(100, risk * 10)
        rows += f"""
        <tr>
            <td><strong>{c['clip_id']}</strong></td>
            <td>{c['centroid_lat']:.5f}, {c['centroid_lon']:.5f}</td>
            <td>
                <span style="color:{color};font-weight:700;">{risk}/10</span>
                <span style="color:var(--text-muted);font-size:0.75rem;"> ({label})</span>
                <div class="risk-bar"><div class="risk-bar-fill" style="width:{pct}%;background:{color};"></div></div>
            </td>
            <td>{c.get('num_gps_points', 0):,}</td>
            <td>{c.get('start_time', 0):.0f}s – {c.get('end_time', 0):.0f}s</td>
        </tr>
        """

    st.markdown(f"""
    <table class="data-table">
        <tr><th>Clip</th><th>GPS Centroid</th><th>Risk Score</th><th>GPS Pts</th><th>Time Range</th></tr>
        {rows}
    </table>
    """, unsafe_allow_html=True)


def render_ambulance_table(data):
    placements = data.get("ambulance_placements", [])
    if not placements:
        st.info("No placement data available.")
        return

    rows = ""
    for p in placements:
        rows += f"""
        <tr>
            <td><strong>#{p['ambulance_id']}</strong></td>
            <td>{p['lat']:.5f}, {p['lon']:.5f}</td>
            <td style="text-align:center;">{p['served_hotspots']}</td>
            <td>{p['max_coverage_m']:.0f}m</td>
        </tr>
        """

    st.markdown(f"""
    <table class="data-table">
        <tr><th>Ambulance</th><th>GPS Location</th><th>Hotspots Served</th><th>Max Coverage</th></tr>
        {rows}
    </table>
    """, unsafe_allow_html=True)


def render_hotspots_chart(data):
    hotspots = data.get("risk_hotspots", [])
    if not hotspots:
        return

    top = hotspots[:15]
    rows = ""
    max_density = max(h["risk_density"] for h in top) if top else 1

    for i, h in enumerate(top):
        pct = (h["risk_density"] / max_density) * 100
        color = risk_color(h["risk_density"])
        rows += f"""
        <tr>
            <td style="color:var(--text-muted);font-size:0.8rem;">#{i+1}</td>
            <td>{h['lat']:.5f}, {h['lon']:.5f}</td>
            <td>
                <div style="display:flex;align-items:center;gap:8px;">
                    <div style="width:120px;height:8px;background:rgba(255,255,255,0.06);border-radius:4px;">
                        <div style="width:{pct}%;height:100%;background:{color};border-radius:4px;"></div>
                    </div>
                    <span style="color:{color};font-weight:600;">{h['risk_density']:.1f}</span>
                </div>
            </td>
        </tr>
        """

    st.markdown(f"""
    <table class="data-table">
        <tr><th>Rank</th><th>Location</th><th>Risk Density</th></tr>
        {rows}
    </table>
    """, unsafe_allow_html=True)


def render_algorithm_details(data):
    dist = data.get("distance_matrix")
    clips = data.get("gps_clips", [])
    hotspots = data.get("risk_hotspots", [])
    placements = data.get("ambulance_placements", [])

    n = dist.shape[0] if dist is not None else 0
    total_route = 0
    if dist is not None:
        for i in range(n - 1):
            total_route += dist[i][i + 1]

    avg_risk = sum(c.get("risk_score", 0) for c in clips) / len(clips) if clips else 0
    total_coverage = sum(p.get("max_coverage_m", 0) for p in placements)
    avg_coverage = total_coverage / len(placements) if placements else 0

    st.markdown(f"""
    <div class="algo-box">
        <h4>📊 Route Statistics</h4>
        <ul>
            <li>Total route distance: <code>{total_route:.0f}m</code> ({total_route/1000:.2f} km)</li>
            <li>Road graph nodes: <code>{n}</code> (sampled every ~20m)</li>
            <li>Average clip risk: <code>{avg_risk:.1f}/10</code></li>
            <li>Average ambulance coverage radius: <code>{avg_coverage:.0f}m</code></li>
        </ul>

        <h4>🧮 Floyd-Warshall Algorithm</h4>
        <p>Computes <strong>all-pairs shortest paths</strong> on the road graph.
        The <code>{n}×{n}</code> distance matrix captures travel distance along the road,
        not straight-line distance — ensuring ambulance routing follows actual roads.</p>

        <h4>🏥 p-Median Facility Location</h4>
        <p>Places <code>{len(placements)}</code> ambulances using a <strong>greedy heuristic</strong>:</p>
        <ol>
            <li>Each risk hotspot is a <em>demand point</em> weighted by its risk density</li>
            <li>First ambulance placed at the node minimizing total weighted road distance to all hotspots</li>
            <li>Each subsequent ambulance placed at the node that most reduces remaining weighted distance</li>
            <li>Result: near-optimal coverage of <code>{len(hotspots)}</code> hotspots with minimum response time</li>
        </ol>

        <h4>🎯 Risk Scoring</h4>
        <p>Each clip's risk is derived from <strong>Gemini forensic analysis</strong>:</p>
        <ul>
            <li>Gemini assigns a <code>safety_score</code> (1-10) based on YOLO detections, near-misses, road conditions</li>
            <li>Risk = <code>10 - safety_score</code> (inverted so higher = more dangerous)</li>
            <li>Risk density at each road point = Gaussian-weighted sum of nearby clip risks (radius: 100m)</li>
        </ul>
    </div>
    """, unsafe_allow_html=True)

    # Distance matrix heatmap
    if dist is not None:
        st.markdown("**Floyd-Warshall Distance Matrix (meters)**")
        # Clamp infinite values for display
        display = dist.copy()
        display[display == np.inf] = 0
        max_val = display.max()
        if max_val > 0:
            normalized = (display / max_val * 255).astype(np.uint8)
            # Create a simple RGB heatmap
            import io
            from PIL import Image

            h, w = normalized.shape
            img = Image.new("RGB", (w, h))
            for y in range(h):
                for x in range(w):
                    v = normalized[y][x]
                    # Blue (close) to Red (far)
                    r = v
                    b = 255 - v
                    g = max(0, 128 - abs(v - 128))
                    img.putpixel((x, y), (r, g, b))
            img = img.resize((400, 400), Image.NEAREST)
            st.image(img, caption=f"70×70 distance matrix — blue=near, red=far",
                     use_container_width=False, width=400)


# ============================================================================
# Sidebar
# ============================================================================

def render_sidebar():
    with st.sidebar:
        st.markdown("### 🔗 Navigation")
        st.markdown("""
        <a class="link-btn" href="/" target="_self">🚑 Ambulance Optimizer</a>
        <br><br>
        <a class="link-btn" href="http://18.234.219.178:8501" target="_blank">🛡️ Forensic Analysis App</a>
        """, unsafe_allow_html=True)

        st.markdown("---")
        st.markdown("### 📂 Session")
        sessions = []
        if DATA_DIR.exists():
            for d in sorted(DATA_DIR.iterdir()):
                if d.is_dir() and (d / "ambulance_analysis").exists():
                    sessions.append(d.name)

        if sessions:
            session = st.selectbox("Select session", sessions, index=0)
        else:
            session = DEFAULT_SESSION
            st.info(f"Using default: {session}")

        st.markdown("---")
        st.markdown("### ℹ️ About")
        st.markdown("""
        This dashboard visualizes the output of the
        **Delby Novus Ambulance Placement Optimizer**.

        It extracts GNSS coordinates from ROS2 bags,
        computes per-clip risk scores using Gemini
        forensic analysis, identifies risk hotspots,
        and uses **Floyd-Warshall + p-median** to
        optimally place emergency response vehicles.
        """)

        st.markdown("""
        <div style="margin-top:2rem;padding:12px;background:#111118;
             border:1px solid rgba(255,255,255,0.08);border-radius:8px;
             text-align:center;">
            <span class="gemini-badge" style="font-size:0.75rem;">
                Built with Google Gemini
            </span>
        </div>
        """, unsafe_allow_html=True)

        return session


# ============================================================================
# Main
# ============================================================================

def main():
    session = render_sidebar()
    render_header()

    data = load_analysis(session)

    if not data.get("gps_clips"):
        st.error(f"No ambulance analysis data found for session `{session}`.\n\n"
                 f"Run the optimizer first:\n```\npython src/ambulance_optimizer.py "
                 f"--bag_dir data/raw/delby/{session} "
                 f"--processed_dir data/processed/{session}\n```")
        return

    # Metrics row
    render_metrics(data)
    st.markdown("<br>", unsafe_allow_html=True)

    # Interactive map
    render_map(data)
    st.markdown("<br>", unsafe_allow_html=True)

    # Two-column: Clips + Ambulances
    col1, col2 = st.columns(2)
    with col1:
        st.markdown('<div class="section-title">🎬 Clip Risk Analysis</div>',
                    unsafe_allow_html=True)
        render_clip_table(data)

    with col2:
        st.markdown('<div class="section-title">🏥 Ambulance Placements</div>',
                    unsafe_allow_html=True)
        render_ambulance_table(data)

    st.markdown("<br>", unsafe_allow_html=True)

    # Risk hotspots
    st.markdown('<div class="section-title">🔥 Top Risk Hotspots</div>',
                unsafe_allow_html=True)
    render_hotspots_chart(data)

    st.markdown("<br>", unsafe_allow_html=True)

    # Algorithm details
    with st.expander("🧮 Algorithm Details & Distance Matrix", expanded=False):
        render_algorithm_details(data)


if __name__ == "__main__":
    main()
