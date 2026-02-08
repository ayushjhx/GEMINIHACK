"""
DELBY NOVUS - Ambulance Placement Optimizer
Extracts GPS from rosbags, computes per-clip risk scores, identifies hotspots,
and uses Floyd-Warshall + p-median to optimally place ambulances.

Usage:
    python src/ambulance_optimizer.py \
        --bag_dir data/raw/delby/rosbag2_2026_01_05-16_34_18 \
        --processed_dir data/processed/rosbag2_2026_01_05-16_34_18 \
        --num_ambulances 10 \
        --api_key YOUR_API_KEY
"""

import argparse
import json
import math
import os
import sys
from pathlib import Path
from typing import List, Tuple, Dict, Optional

import numpy as np

try:
    import folium
    from folium.plugins import AntPath
    HAS_FOLIUM = True
except ImportError:
    HAS_FOLIUM = False
    print("Warning: folium not installed. Map visualization will be skipped.")
    print("Install with: pip install folium")


# ---------------------------------------------------------------------------
# Haversine distance (meters) between two GPS coordinates
# ---------------------------------------------------------------------------
def haversine(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    R = 6371000  # Earth radius in meters
    phi1, phi2 = math.radians(lat1), math.radians(lat2)
    dphi = math.radians(lat2 - lat1)
    dlam = math.radians(lon2 - lon1)
    a = math.sin(dphi / 2) ** 2 + math.cos(phi1) * math.cos(phi2) * math.sin(dlam / 2) ** 2
    return 2 * R * math.atan2(math.sqrt(a), math.sqrt(1 - a))


# ---------------------------------------------------------------------------
# Step 1: Extract GPS trace from rosbag
# ---------------------------------------------------------------------------
def extract_gps_from_bag(bag_dir: str) -> List[Tuple[float, float, float]]:
    """Extract (timestamp_sec, lat, lon) from NavSatFix messages."""
    from rosbags.rosbag2 import Reader
    from rosbags.typesys import Stores, get_typestore

    typestore = get_typestore(Stores.ROS2_HUMBLE)
    points = []

    with Reader(bag_dir) as reader:
        fix_conns = [c for c in reader.connections if c.topic == "/novatel/oem7/fix"]
        if not fix_conns:
            print("ERROR: No /novatel/oem7/fix topic found in bag.")
            return points

        first_ts = None
        for conn, ts, data in reader.messages(connections=fix_conns):
            msg = typestore.deserialize_cdr(data, conn.msgtype)
            if first_ts is None:
                first_ts = ts
            t_sec = (ts - first_ts) / 1e9
            points.append((t_sec, msg.latitude, msg.longitude))

    print(f"Extracted {len(points)} GPS points over {points[-1][0]:.1f}s")
    return points


# ---------------------------------------------------------------------------
# Step 2: Map GPS to clips and compute risk scores
# ---------------------------------------------------------------------------
def map_gps_to_clips(
    gps_points: List[Tuple[float, float, float]],
    processed_dir: str,
) -> List[Dict]:
    """Map GPS coordinates to each clip and assign risk scores."""

    clips_meta_path = os.path.join(processed_dir, "clips", "clips_metadata.json")
    with open(clips_meta_path) as f:
        clips_meta = json.load(f)

    # Load forensic analysis if available
    analysis_path = os.path.join(processed_dir, "analysis", "forensic_analysis.json")
    forensic_map = {}
    if os.path.exists(analysis_path):
        with open(analysis_path) as f:
            analyses = json.load(f)
        for a in analyses:
            cid = a.get("clip_id", "")
            inner = a.get("analysis", {})
            forensic_map[cid] = inner

    clip_data = []
    for clip in clips_meta:
        cid = clip["clip_id"]
        t_start = clip["start_time"]
        t_end = clip["end_time"]

        # Filter GPS points within clip time range
        clip_gps = [(t, lat, lon) for t, lat, lon in gps_points
                    if t_start <= t <= t_end]

        if not clip_gps:
            # Fallback: find nearest GPS points
            clip_gps = [(t, lat, lon) for t, lat, lon in gps_points
                        if abs(t - (t_start + t_end) / 2) < 60]

        if not clip_gps:
            print(f"  {cid}: No GPS data found, skipping")
            continue

        lats = [p[1] for p in clip_gps]
        lons = [p[2] for p in clip_gps]
        centroid_lat = sum(lats) / len(lats)
        centroid_lon = sum(lons) / len(lons)

        # Risk score from forensic analysis
        if cid in forensic_map:
            safety = forensic_map[cid].get("safety_score", 5)
            risk = 10 - safety  # Invert: lower safety = higher risk
        else:
            risk = 5  # Default moderate risk for unanalyzed clips

        clip_data.append({
            "clip_id": cid,
            "centroid_lat": centroid_lat,
            "centroid_lon": centroid_lon,
            "risk_score": risk,
            "safety_score": 10 - risk,
            "gps_trace": [(lat, lon) for _, lat, lon in clip_gps[::10]],  # Subsample
            "start_time": t_start,
            "end_time": t_end,
            "num_gps_points": len(clip_gps),
        })
        print(f"  {cid}: centroid=({centroid_lat:.6f}, {centroid_lon:.6f}), "
              f"risk={risk}, gps_points={len(clip_gps)}")

    return clip_data


# ---------------------------------------------------------------------------
# Step 3: Build road network graph from GPS trajectory
# ---------------------------------------------------------------------------
def build_road_graph(
    gps_points: List[Tuple[float, float, float]],
    sample_interval_m: float = 20.0,
) -> Tuple[List[Tuple[float, float]], np.ndarray]:
    """
    Sample GPS trajectory at regular intervals and build adjacency matrix.
    Returns (nodes, adjacency_matrix) where nodes are (lat, lon) tuples.
    """
    # Sample points at approximately sample_interval_m apart
    nodes = [(gps_points[0][1], gps_points[0][2])]
    accumulated_dist = 0.0

    for i in range(1, len(gps_points)):
        d = haversine(gps_points[i - 1][1], gps_points[i - 1][2],
                      gps_points[i][1], gps_points[i][2])
        accumulated_dist += d
        if accumulated_dist >= sample_interval_m:
            nodes.append((gps_points[i][1], gps_points[i][2]))
            accumulated_dist = 0.0

    # Ensure last point is included
    last = (gps_points[-1][1], gps_points[-1][2])
    if nodes[-1] != last:
        nodes.append(last)

    n = len(nodes)
    print(f"Road graph: {n} nodes sampled at ~{sample_interval_m}m intervals")

    # Build adjacency matrix (INF for non-adjacent nodes)
    INF = float("inf")
    adj = np.full((n, n), INF)
    np.fill_diagonal(adj, 0.0)

    for i in range(n - 1):
        d = haversine(nodes[i][0], nodes[i][1], nodes[i + 1][0], nodes[i + 1][1])
        adj[i][i + 1] = d
        adj[i + 1][i] = d  # Bidirectional

    return nodes, adj


# ---------------------------------------------------------------------------
# Step 4: Floyd-Warshall all-pairs shortest paths
# ---------------------------------------------------------------------------
def floyd_warshall(adj: np.ndarray) -> np.ndarray:
    """Compute all-pairs shortest paths using Floyd-Warshall."""
    n = adj.shape[0]
    dist = adj.copy()

    for k in range(n):
        for i in range(n):
            for j in range(n):
                if dist[i][k] + dist[k][j] < dist[i][j]:
                    dist[i][j] = dist[i][k] + dist[k][j]

    print(f"Floyd-Warshall complete: {n}x{n} distance matrix")
    return dist


# ---------------------------------------------------------------------------
# Step 5: Identify risk hotspots
# ---------------------------------------------------------------------------
def identify_hotspots(
    nodes: List[Tuple[float, float]],
    clip_data: List[Dict],
    influence_radius_m: float = 100.0,
) -> List[Dict]:
    """Compute risk density at each road node and identify hotspots."""
    risk_density = np.zeros(len(nodes))

    for i, (nlat, nlon) in enumerate(nodes):
        for clip in clip_data:
            d = haversine(nlat, nlon, clip["centroid_lat"], clip["centroid_lon"])
            if d < influence_radius_m:
                # Gaussian-like weighting: closer clips contribute more
                weight = math.exp(-(d ** 2) / (2 * (influence_radius_m / 3) ** 2))
                risk_density[i] += clip["risk_score"] * weight

    # Normalize to 0-10 scale
    max_density = risk_density.max() if risk_density.max() > 0 else 1
    risk_density_norm = (risk_density / max_density) * 10

    # Build hotspot list (nodes with density > threshold)
    threshold = 2.0  # Minimum risk density to be a hotspot
    hotspots = []
    for i, density in enumerate(risk_density_norm):
        if density >= threshold:
            hotspots.append({
                "node_index": i,
                "lat": nodes[i][0],
                "lon": nodes[i][1],
                "risk_density": round(float(density), 2),
                "raw_density": round(float(risk_density[i]), 2),
            })

    hotspots.sort(key=lambda h: h["risk_density"], reverse=True)
    print(f"Identified {len(hotspots)} risk hotspots (threshold={threshold})")
    return hotspots


# ---------------------------------------------------------------------------
# Step 6: p-median ambulance placement
# ---------------------------------------------------------------------------
def place_ambulances(
    nodes: List[Tuple[float, float]],
    dist_matrix: np.ndarray,
    hotspots: List[Dict],
    num_ambulances: int = 10,
) -> List[Dict]:
    """
    Greedy p-median heuristic: place ambulances to minimize total
    weighted distance from each hotspot to its nearest ambulance.
    """
    if not hotspots:
        print("No hotspots found. Cannot place ambulances.")
        return []

    # Demand points: hotspot node indices with their risk weights
    demand_indices = [h["node_index"] for h in hotspots]
    demand_weights = np.array([h["risk_density"] for h in hotspots])

    # Candidate locations: all road nodes
    n_candidates = len(nodes)
    num_ambulances = min(num_ambulances, n_candidates)

    placed = []
    remaining_candidates = set(range(n_candidates))

    for k in range(num_ambulances):
        best_node = None
        best_cost = float("inf")

        for candidate in remaining_candidates:
            # Compute total weighted distance if we add this candidate
            test_placed = placed + [candidate]
            cost = 0.0
            for di, dw in zip(demand_indices, demand_weights):
                min_dist = min(dist_matrix[di][p] for p in test_placed)
                cost += dw * min_dist
            if cost < best_cost:
                best_cost = cost
                best_node = candidate

        if best_node is not None:
            placed.append(best_node)
            remaining_candidates.discard(best_node)
            print(f"  Ambulance {k + 1}: node {best_node} "
                  f"({nodes[best_node][0]:.6f}, {nodes[best_node][1]:.6f}), "
                  f"total cost={best_cost:.1f}")

    # Compute coverage stats
    placements = []
    for i, node_idx in enumerate(placed):
        # Find which hotspots this ambulance is closest to
        served_hotspots = []
        for h in hotspots:
            dists_to_placed = [dist_matrix[h["node_index"]][p] for p in placed]
            nearest = placed[np.argmin(dists_to_placed)]
            if nearest == node_idx:
                served_hotspots.append(h["node_index"])

        # Max distance to any served hotspot
        if served_hotspots:
            max_coverage = max(dist_matrix[node_idx][sh] for sh in served_hotspots)
        else:
            max_coverage = 0

        placements.append({
            "ambulance_id": i + 1,
            "node_index": node_idx,
            "lat": nodes[node_idx][0],
            "lon": nodes[node_idx][1],
            "served_hotspots": len(served_hotspots),
            "max_coverage_m": round(float(max_coverage), 1),
        })

    return placements


# ---------------------------------------------------------------------------
# Step 7: Generate interactive map
# ---------------------------------------------------------------------------
def generate_map(
    gps_points: List[Tuple[float, float, float]],
    clip_data: List[Dict],
    hotspots: List[Dict],
    placements: List[Dict],
    nodes: List[Tuple[float, float]],
    output_path: str,
):
    """Generate an interactive Folium map with route, hotspots, and ambulances."""
    if not HAS_FOLIUM:
        print("Skipping map generation (folium not installed)")
        return

    # Center map on route centroid
    all_lats = [p[1] for p in gps_points]
    all_lons = [p[2] for p in gps_points]
    center = [sum(all_lats) / len(all_lats), sum(all_lons) / len(all_lons)]

    m = folium.Map(location=center, zoom_start=16, tiles="CartoDB positron")

    # --- GPS Route trace colored by risk ---
    # Build risk color per GPS point based on nearest clip risk
    route_coords = [(p[1], p[2]) for p in gps_points[::5]]  # Subsample for performance

    def risk_color(lat, lon):
        min_d = float("inf")
        risk = 5
        for clip in clip_data:
            d = haversine(lat, lon, clip["centroid_lat"], clip["centroid_lon"])
            if d < min_d:
                min_d = d
                risk = clip["risk_score"]
        if risk >= 7:
            return "#dc3545"
        elif risk >= 4:
            return "#ffc107"
        return "#28a745"

    # Draw route segments with color
    for i in range(len(route_coords) - 1):
        color = risk_color(route_coords[i][0], route_coords[i][1])
        folium.PolyLine(
            [route_coords[i], route_coords[i + 1]],
            color=color, weight=4, opacity=0.8,
        ).add_to(m)

    # --- Clip centroids ---
    for clip in clip_data:
        color = "#dc3545" if clip["risk_score"] >= 7 else (
            "#ffc107" if clip["risk_score"] >= 4 else "#28a745")
        folium.CircleMarker(
            [clip["centroid_lat"], clip["centroid_lon"]],
            radius=8 + clip["risk_score"],
            color=color, fill=True, fill_opacity=0.7,
            popup=folium.Popup(
                f"<b>{clip['clip_id']}</b><br>"
                f"Risk: {clip['risk_score']}/10<br>"
                f"Safety: {clip['safety_score']}/10<br>"
                f"GPS points: {clip['num_gps_points']}",
                max_width=200,
            ),
        ).add_to(m)

    # --- Risk hotspots ---
    for h in hotspots[:20]:  # Top 20
        folium.Circle(
            [h["lat"], h["lon"]],
            radius=10 + h["risk_density"] * 5,
            color="#dc3545", fill=True, fill_opacity=0.2,
            popup=f"Hotspot: risk density {h['risk_density']:.1f}",
        ).add_to(m)

    # --- Ambulance placements ---
    for p in placements:
        folium.Marker(
            [p["lat"], p["lon"]],
            icon=folium.Icon(color="blue", icon="plus-sign"),
            popup=folium.Popup(
                f"<b>Ambulance #{p['ambulance_id']}</b><br>"
                f"Serves {p['served_hotspots']} hotspots<br>"
                f"Max coverage: {p['max_coverage_m']:.0f}m",
                max_width=200,
            ),
        ).add_to(m)

        # Coverage circle
        folium.Circle(
            [p["lat"], p["lon"]],
            radius=max(50, p["max_coverage_m"]),
            color="#4285f4", fill=True, fill_opacity=0.08,
            weight=1, dash_array="5",
        ).add_to(m)

    # --- Legend ---
    legend_html = """
    <div style="position:fixed;bottom:30px;left:30px;z-index:1000;
         background:white;padding:12px 16px;border-radius:8px;
         box-shadow:0 2px 8px rgba(0,0,0,0.2);font-family:Arial,sans-serif;font-size:13px;">
        <b>Delby Novus — Ambulance Optimizer</b><br><br>
        <span style="color:#28a745;">&#9679;</span> Low risk (0-3)<br>
        <span style="color:#ffc107;">&#9679;</span> Moderate risk (4-6)<br>
        <span style="color:#dc3545;">&#9679;</span> High risk (7-10)<br>
        <span style="color:#4285f4;">&#9899;</span> Ambulance placement<br>
        <span style="color:#4285f4;opacity:0.3;">&#9711;</span> Coverage radius
    </div>
    """
    m.get_root().html.add_child(folium.Element(legend_html))

    m.save(output_path)
    print(f"Map saved to {output_path}")


# ---------------------------------------------------------------------------
# Main pipeline
# ---------------------------------------------------------------------------
def run_optimizer(
    bag_dir: str,
    processed_dir: str,
    num_ambulances: int = 10,
    sample_interval_m: float = 20.0,
    influence_radius_m: float = 100.0,
):
    output_dir = os.path.join(processed_dir, "ambulance_analysis")
    os.makedirs(output_dir, exist_ok=True)

    # Step 1: Extract GPS
    print("\n=== Step 1: Extracting GPS from rosbag ===")
    gps_points = extract_gps_from_bag(bag_dir)
    if not gps_points:
        print("FATAL: No GPS data found. Cannot proceed.")
        sys.exit(1)

    # Step 2: Map GPS to clips and get risk scores
    print("\n=== Step 2: Mapping GPS to clips + risk scores ===")
    clip_data = map_gps_to_clips(gps_points, processed_dir)
    if not clip_data:
        print("FATAL: No clips could be mapped to GPS data.")
        sys.exit(1)

    # Save clip GPS data
    with open(os.path.join(output_dir, "gps_clips.json"), "w") as f:
        json.dump(clip_data, f, indent=2)
    print(f"Saved gps_clips.json ({len(clip_data)} clips)")

    # Step 3: Build road graph
    print("\n=== Step 3: Building road network graph ===")
    nodes, adj = build_road_graph(gps_points, sample_interval_m)

    # Step 4: Floyd-Warshall
    print("\n=== Step 4: Running Floyd-Warshall ===")
    dist_matrix = floyd_warshall(adj)

    # Save distance matrix
    np.save(os.path.join(output_dir, "distance_matrix.npy"), dist_matrix)
    print(f"Saved distance_matrix.npy ({dist_matrix.shape})")

    # Step 5: Identify hotspots
    print("\n=== Step 5: Identifying risk hotspots ===")
    hotspots = identify_hotspots(nodes, clip_data, influence_radius_m)

    with open(os.path.join(output_dir, "risk_hotspots.json"), "w") as f:
        json.dump(hotspots, f, indent=2)
    print(f"Saved risk_hotspots.json ({len(hotspots)} hotspots)")

    # Step 6: Place ambulances
    print(f"\n=== Step 6: Placing {num_ambulances} ambulances (p-median) ===")
    placements = place_ambulances(nodes, dist_matrix, hotspots, num_ambulances)

    with open(os.path.join(output_dir, "ambulance_placements.json"), "w") as f:
        json.dump(placements, f, indent=2)
    print(f"Saved ambulance_placements.json ({len(placements)} placements)")

    # Step 7: Generate map
    print("\n=== Step 7: Generating interactive map ===")
    map_path = os.path.join(output_dir, "ambulance_map.html")
    generate_map(gps_points, clip_data, hotspots, placements, nodes, map_path)

    # Summary
    print("\n" + "=" * 60)
    print("AMBULANCE PLACEMENT SUMMARY")
    print("=" * 60)
    print(f"Route: {len(gps_points)} GPS points, {gps_points[-1][0]:.0f}s duration")
    print(f"Clips analyzed: {len(clip_data)}")
    print(f"Road graph: {len(nodes)} nodes")
    print(f"Risk hotspots: {len(hotspots)}")
    print(f"Ambulances placed: {len(placements)}")
    print(f"\nOutputs saved to: {output_dir}/")
    for p in placements:
        print(f"  Ambulance #{p['ambulance_id']}: "
              f"({p['lat']:.6f}, {p['lon']:.6f}) "
              f"covers {p['served_hotspots']} hotspots, "
              f"radius={p['max_coverage_m']:.0f}m")

    return {
        "clip_data": clip_data,
        "hotspots": hotspots,
        "placements": placements,
        "num_nodes": len(nodes),
    }


# ---------------------------------------------------------------------------
# CLI entry point
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Delby Novus Ambulance Placement Optimizer")
    parser.add_argument("--bag_dir", required=True, help="Path to ROS2 bag directory")
    parser.add_argument("--processed_dir", required=True, help="Path to processed data directory")
    parser.add_argument("--num_ambulances", type=int, default=10, help="Number of ambulances to place")
    parser.add_argument("--sample_interval", type=float, default=20.0, help="Road graph node spacing in meters")
    parser.add_argument("--influence_radius", type=float, default=100.0, help="Risk influence radius in meters")
    parser.add_argument("--api_key", help="Gemini API key (for analyzing clips without existing analysis)")
    args = parser.parse_args()

    if args.api_key:
        os.environ["GOOGLE_API_KEY"] = args.api_key

    run_optimizer(
        bag_dir=args.bag_dir,
        processed_dir=args.processed_dir,
        num_ambulances=args.num_ambulances,
        sample_interval_m=args.sample_interval,
        influence_radius_m=args.influence_radius,
    )
