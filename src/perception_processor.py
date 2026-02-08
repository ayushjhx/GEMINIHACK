"""
DELBY PERCEPTION - Trajectory Prediction & Ego Reasoning Processor
Runs YOLO detection, velocity estimation, Gemini-guided trajectory prediction,
and ego movement reasoning on video clips from real rosbag data.

Usage:
    python src/perception_processor.py \
        --processed_dir data/processed/rosbag2_2026_01_05-16_34_18 \
        --api_key YOUR_API_KEY
"""

import argparse
import json
import math
import os
import sys
import time as time_mod
from pathlib import Path
from typing import List, Dict, Tuple, Optional

import cv2
import numpy as np

from rosbags.rosbag2 import Reader
from rosbags.typesys import Stores, get_typestore

try:
    from ultralytics import YOLO
    HAS_YOLO = True
except ImportError:
    HAS_YOLO = False
    print("WARNING: ultralytics not installed. YOLO detection unavailable.")

try:
    import google.generativeai as genai
    HAS_GENAI = True
except ImportError:
    HAS_GENAI = False
    print("WARNING: google-generativeai not installed.")


# ============================================================================
# Object Tracker (IoU-based)
# ============================================================================

class TrackedObj:
    def __init__(self, track_id, cls, bbox, conf):
        self.track_id = track_id
        self.cls = cls
        self.bboxes = [bbox]
        self.positions = [self._center(bbox)]
        self.velocities = []  # (vx_px, vy_px) per frame interval
        self.confidences = [conf]
        self.age = 0
        self.prediction = None  # Gemini prediction
        self.predicted_traj = []  # Future positions

    @staticmethod
    def _center(bbox):
        return ((bbox[0] + bbox[2]) / 2, (bbox[1] + bbox[3]) / 2)

    def update(self, bbox, conf):
        old_pos = self.positions[-1]
        new_pos = self._center(bbox)
        self.bboxes.append(bbox)
        self.positions.append(new_pos)
        self.confidences.append(conf)
        self.velocities.append((new_pos[0] - old_pos[0], new_pos[1] - old_pos[1]))
        self.age = 0

    @property
    def last_bbox(self):
        return self.bboxes[-1]

    @property
    def speed_px(self):
        if not self.velocities:
            return 0
        vx, vy = self.velocities[-1]
        return math.sqrt(vx ** 2 + vy ** 2)

    @property
    def speed_kmph(self):
        # Approx: 50 px = 1m, sample every 3 frames at 15fps → dt=0.2s
        return (self.speed_px / 50.0) / 0.2 * 3.6

    @property
    def heading_deg(self):
        if not self.velocities:
            return 0
        vx, vy = self.velocities[-1]
        return math.degrees(math.atan2(vy, vx))


def iou(a, b):
    x1 = max(a[0], b[0])
    y1 = max(a[1], b[1])
    x2 = min(a[2], b[2])
    y2 = min(a[3], b[3])
    inter = max(0, x2 - x1) * max(0, y2 - y1)
    area_a = (a[2] - a[0]) * (a[3] - a[1])
    area_b = (b[2] - b[0]) * (b[3] - b[1])
    union = area_a + area_b - inter
    return inter / union if union > 0 else 0


class SimpleTracker:
    def __init__(self, iou_threshold=0.3, max_age=8):
        self.tracks: List[TrackedObj] = []
        self.next_id = 0
        self.iou_threshold = iou_threshold
        self.max_age = max_age

    def update(self, detections):
        """detections: list of (cls, bbox, conf)"""
        if not self.tracks:
            for cls, bbox, conf in detections:
                self.tracks.append(TrackedObj(self.next_id, cls, bbox, conf))
                self.next_id += 1
            return self.tracks

        # Compute IoU matrix
        matched_tracks = set()
        matched_dets = set()

        for di, (cls, bbox, conf) in enumerate(detections):
            best_iou = 0
            best_ti = -1
            for ti, track in enumerate(self.tracks):
                if ti in matched_tracks:
                    continue
                score = iou(track.last_bbox, bbox)
                if score > best_iou:
                    best_iou = score
                    best_ti = ti
            if best_iou > self.iou_threshold and best_ti >= 0:
                self.tracks[best_ti].update(bbox, conf)
                matched_tracks.add(best_ti)
                matched_dets.add(di)

        # Age unmatched tracks
        for ti, track in enumerate(self.tracks):
            if ti not in matched_tracks:
                track.age += 1

        # Remove old tracks
        self.tracks = [t for t in self.tracks if t.age < self.max_age]

        # Add new detections
        for di, (cls, bbox, conf) in enumerate(detections):
            if di not in matched_dets:
                self.tracks.append(TrackedObj(self.next_id, cls, bbox, conf))
                self.next_id += 1

        return self.tracks


# ============================================================================
# Gemini-Guided Trajectory Prediction
# ============================================================================

def setup_gemini(api_key: str):
    if not HAS_GENAI:
        return None
    genai.configure(api_key=api_key)
    model = genai.GenerativeModel("gemini-3-flash-preview")
    return model


def _build_trajectory_prompt(obj: TrackedObj, scene_objects: List[TrackedObj]):
    """Build the trajectory prediction prompt."""
    recent_v = obj.velocities[-5:] if len(obj.velocities) >= 5 else obj.velocities
    v_str = ", ".join([f"({v[0]:.1f}, {v[1]:.1f})" for v in recent_v])

    nearby = []
    ox, oy = obj.positions[-1]
    for other in scene_objects:
        if other.track_id == obj.track_id:
            continue
        px, py = other.positions[-1]
        dist = math.sqrt((px - ox) ** 2 + (py - oy) ** 2)
        if dist < 300:
            nearby.append(f"{other.cls} at ({px:.0f},{py:.0f}) speed={other.speed_kmph:.0f}km/h")

    nearby_str = "; ".join(nearby[:5]) if nearby else "No nearby objects"

    prompt = f"""You are analyzing an autonomous driving scene from Indian roads.

Object: {obj.cls} (track #{obj.track_id})
Current position: ({ox:.0f}, {oy:.0f}) in image coordinates
Current speed: {obj.speed_kmph:.1f} km/h
Heading: {obj.heading_deg:.0f} degrees (0=right, 90=down)
Velocity history (px/frame, last 5): [{v_str}]
Nearby objects: {nearby_str}

Predict this object's behavior for the next 2 seconds.
Respond with ONLY a JSON object:
{{"behavior": "continue_straight|slow_down|accelerate|turn_left|turn_right|stop|lane_change",
  "direction_change_deg": <float, positive=clockwise>,
  "speed_change_pct": <float, -100 to +50, negative=slower>,
  "reasoning": "<brief explanation>"}}"""
    return prompt


def query_gemini_trajectory(model, obj: TrackedObj, scene_objects: List[TrackedObj]):
    """Ask Gemini to predict object behavior."""
    if model is None:
        return {"behavior": "continue_straight", "direction_change_deg": 0, "speed_change_pct": 0}

    prompt = _build_trajectory_prompt(obj, scene_objects)

    try:
        response = model.generate_content(
            prompt,
            generation_config=genai.GenerationConfig(
                temperature=0.2,
                response_mime_type="application/json",
                max_output_tokens=200,
            ),
        )
        return json.loads(response.text)
    except Exception as e:
        print(f"    Gemini trajectory error: {e}")

    return {"behavior": "continue_straight", "direction_change_deg": 0,
            "speed_change_pct": 0, "reasoning": "API unavailable"}


def query_gemini_ego_reasoning(model, ego_speed, ego_heading,
                                scene_objects: List[TrackedObj]):
    """Ask Gemini to explain ego vehicle's driving behavior."""
    if model is None:
        return "Ego vehicle maintaining steady speed on the road."

    obj_strs = []
    for obj in scene_objects[:8]:
        ox, oy = obj.positions[-1]
        obj_strs.append(f"{obj.cls} at ({ox:.0f},{oy:.0f}) "
                        f"speed={obj.speed_kmph:.0f}km/h heading={obj.heading_deg:.0f}°")
    obj_list = "\n".join(obj_strs) if obj_strs else "No detected objects"

    prompt = f"""You are analyzing an autonomous vehicle's driving behavior on Indian roads.

Ego vehicle: speed={ego_speed:.1f} km/h
Objects in scene:
{obj_list}

In 1-2 concise sentences, explain the ego vehicle's current driving behavior and reasoning.
Focus on why it's driving at this speed given the surrounding traffic.
Respond with plain text only, no JSON."""

    try:
        response = model.generate_content(
            prompt,
            generation_config=genai.GenerationConfig(
                temperature=0.5,
                max_output_tokens=100,
            ),
        )
        return response.text.strip()
    except Exception as e:
        print(f"    Gemini ego reasoning error: {e}")

    return "Ego vehicle proceeding with caution."


def predict_trajectory(obj: TrackedObj, prediction: Dict, n_steps=5, dt_frames=3):
    """Extrapolate future positions using current velocity + Gemini adjustment."""
    if not obj.velocities:
        return []

    vx, vy = obj.velocities[-1]
    speed_adj = 1.0 + prediction.get("speed_change_pct", 0) / 100.0
    dir_adj = math.radians(prediction.get("direction_change_deg", 0))

    # Rotate velocity by direction change (spread over n_steps)
    future = []
    cx, cy = obj.positions[-1]
    for i in range(1, n_steps + 1):
        angle = math.atan2(vy, vx) + dir_adj * (i / n_steps)
        speed = math.sqrt(vx ** 2 + vy ** 2) * (1 + (speed_adj - 1) * (i / n_steps))
        dx = math.cos(angle) * speed * dt_frames
        dy = math.sin(angle) * speed * dt_frames
        cx += dx
        cy += dy
        future.append((cx, cy))

    obj.predicted_traj = future
    return future


# ============================================================================
# Ego Velocity from Odometry (extracted from rosbag)
# ============================================================================

def extract_ego_velocities(bag_dir: str):
    """Extract ego speed time series from odometry topic."""
    typestore = get_typestore(Stores.ROS2_HUMBLE)
    ego_data = []

    with Reader(bag_dir) as reader:
        odom_conns = [c for c in reader.connections if c.topic == "/novatel/oem7/odom"]
        if not odom_conns:
            return []
        first_ts = None
        for conn, ts, data in reader.messages(connections=odom_conns):
            if first_ts is None:
                first_ts = ts
            msg = typestore.deserialize_cdr(data, conn.msgtype)
            t = (ts - first_ts) / 1e9
            vx = float(msg.twist.twist.linear.x)
            vy = float(msg.twist.twist.linear.y)
            speed = math.sqrt(vx ** 2 + vy ** 2) * 3.6
            ego_data.append({"t": t, "speed_kmph": speed, "vx": vx, "vy": vy})

    return ego_data


def get_ego_speed_at(ego_data, t):
    """Binary search for ego speed at time t."""
    if not ego_data:
        return 0, 0, 0
    lo, hi = 0, len(ego_data) - 1
    while lo < hi:
        mid = (lo + hi) // 2
        if ego_data[mid]["t"] < t:
            lo = mid + 1
        else:
            hi = mid
    d = ego_data[lo]
    return d["speed_kmph"], d.get("vx", 0), d.get("vy", 0)


# ============================================================================
# Annotation Drawing
# ============================================================================

def draw_velocity_arrow(frame, obj: TrackedObj):
    """Draw cyan velocity arrow on object."""
    if not obj.velocities:
        return
    cx, cy = int(obj.positions[-1][0]), int(obj.positions[-1][1])
    vx, vy = obj.velocities[-1]
    scale = 3.0  # Scale for visibility
    ex, ey = int(cx + vx * scale), int(cy + vy * scale)

    # Arrow
    cv2.arrowedLine(frame, (cx, cy), (ex, ey), (255, 220, 50), 2, tipLength=0.3)

    # Label
    label = f"{obj.cls} {obj.speed_kmph:.0f}km/h"
    bx1, by1 = obj.last_bbox[0], obj.last_bbox[1]
    cv2.putText(frame, label, (int(bx1), int(by1) - 8),
                cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 220, 50), 1, cv2.LINE_AA)


def draw_bbox(frame, obj: TrackedObj):
    """Draw detection bounding box."""
    b = obj.last_bbox
    color = (255, 220, 50)  # Cyan-ish
    cv2.rectangle(frame, (int(b[0]), int(b[1])), (int(b[2]), int(b[3])),
                  color, 1)


def draw_predicted_trajectory(frame, obj: TrackedObj):
    """Draw green predicted trajectory dots and line."""
    if not obj.predicted_traj:
        return
    pts = [(int(obj.positions[-1][0]), int(obj.positions[-1][1]))]
    for px, py in obj.predicted_traj:
        pts.append((int(px), int(py)))

    # Green line
    for i in range(len(pts) - 1):
        alpha = 0.3 + 0.7 * (1 - i / len(pts))
        green = (0, int(255 * alpha), 0)
        cv2.line(frame, pts[i], pts[i + 1], green, 2, cv2.LINE_AA)

    # Green dots
    for i, (px, py) in enumerate(pts[1:]):
        radius = max(2, 5 - i)
        cv2.circle(frame, (px, py), radius, (0, 255, 80), -1)


def draw_ego_indicator(frame, speed, h, w):
    """Draw ego speed indicator at bottom center."""
    cx, cy = w // 2, h - 40
    # Semi-transparent background
    overlay = frame.copy()
    cv2.rectangle(overlay, (cx - 80, cy - 20), (cx + 80, cy + 20),
                  (20, 20, 30), -1)
    cv2.addWeighted(overlay, 0.7, frame, 0.3, 0, frame)

    # Speed text
    text = f"EGO: {speed:.0f} km/h"
    cv2.putText(frame, text, (cx - 65, cy + 6),
                cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 200, 255), 1, cv2.LINE_AA)

    # Forward arrow
    cv2.arrowedLine(frame, (cx, cy + 15), (cx, cy - 15),
                    (0, 200, 255), 2, tipLength=0.4)


def draw_reasoning_text(frame, text, h, w):
    """Draw Gemini reasoning as overlay at top of frame."""
    if not text:
        return

    # Wrap text
    max_chars = 80
    lines = []
    words = text.split()
    line = ""
    for word in words:
        if len(line) + len(word) + 1 > max_chars:
            lines.append(line)
            line = word
        else:
            line = (line + " " + word).strip()
    if line:
        lines.append(line)

    # Background
    box_h = 25 + len(lines) * 20
    overlay = frame.copy()
    cv2.rectangle(overlay, (10, 10), (w - 10, 10 + box_h), (15, 15, 25), -1)
    cv2.addWeighted(overlay, 0.75, frame, 0.25, 0, frame)

    # Header
    cv2.putText(frame, "GEMINI REASONING", (20, 28),
                cv2.FONT_HERSHEY_SIMPLEX, 0.4, (100, 160, 255), 1, cv2.LINE_AA)

    # Text
    for i, line in enumerate(lines):
        cv2.putText(frame, line, (20, 48 + i * 20),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.45, (220, 225, 240), 1, cv2.LINE_AA)


# ============================================================================
# Main Processing Pipeline
# ============================================================================

def process_clip(clip_path: str, clip_meta: Dict, ego_data: List,
                 gemini_model, output_dir: str,
                 sample_rate: int = 3, gemini_interval: int = 15,
                 ego_reasoning_interval: int = 75):
    """Process a single clip: detect, track, predict, annotate."""

    clip_id = clip_meta["clip_id"]
    clip_start_time = clip_meta.get("start_time", 0)
    print(f"\n  Processing {clip_id} ({clip_path})")

    cap = cv2.VideoCapture(clip_path)
    if not cap.isOpened():
        print(f"  ERROR: Cannot open {clip_path}")
        return

    fps = cap.get(cv2.CAP_PROP_FPS) or 15
    w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

    # Output video
    out_path = os.path.join(output_dir, f"{clip_id}_annotated.mp4")
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(out_path, fourcc, fps, (w, h))

    # YOLO model
    yolo = YOLO("yolov8n.pt") if HAS_YOLO else None
    tracker = SimpleTracker()

    # Data collection
    objects_data = []
    ego_reasoning_data = []
    current_reasoning = ""
    prev_gray = None

    frame_idx = 0
    gemini_calls = 0

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        t_clip = frame_idx / fps
        t_bag = clip_start_time + t_clip

        # Get ego speed
        ego_speed, ego_vx, ego_vy = get_ego_speed_at(ego_data, t_bag)

        # YOLO detection every sample_rate frames
        if frame_idx % sample_rate == 0 and yolo is not None:
            results = yolo(frame, verbose=False, conf=0.3)
            detections = []
            for r in results:
                for box in r.boxes:
                    cls_id = int(box.cls[0])
                    cls_name = r.names[cls_id]
                    conf = float(box.conf[0])
                    x1, y1, x2, y2 = box.xyxy[0].tolist()
                    detections.append((cls_name, [x1, y1, x2, y2], conf))

            tracker.update(detections)

        # Gemini trajectory prediction at intervals
        has_ai = gemini_model is not None
        if (frame_idx % gemini_interval == 0 and frame_idx > 0 and has_ai):
            active_tracks = [t for t in tracker.tracks if t.age == 0 and len(t.velocities) >= 2]
            for obj in active_tracks[:5]:  # Limit to top 5 objects
                pred = query_gemini_trajectory(gemini_model, obj, tracker.tracks)
                obj.prediction = pred
                predict_trajectory(obj, pred)
                gemini_calls += 1
                time_mod.sleep(0.3)  # Rate limit

        # Ego reasoning at intervals
        if (frame_idx % ego_reasoning_interval == 0 and has_ai):
            active = [t for t in tracker.tracks if t.age < 3]
            reasoning = query_gemini_ego_reasoning(
                gemini_model, ego_speed, 0, active)
            current_reasoning = reasoning
            ego_reasoning_data.append({
                "frame": frame_idx,
                "t": round(t_clip, 2),
                "ego_speed_kmph": round(ego_speed, 1),
                "reasoning": reasoning,
                "num_objects": len(active),
            })
            gemini_calls += 1
            time_mod.sleep(0.3)
            print(f"    [{clip_id} f{frame_idx}] Ego: {reasoning[:80]}...")

        # ===== Draw annotations =====
        annotated = frame.copy()

        # Object annotations
        for obj in tracker.tracks:
            if obj.age > 2:
                continue
            draw_bbox(annotated, obj)
            draw_velocity_arrow(annotated, obj)
            draw_predicted_trajectory(annotated, obj)

        # Ego indicator
        draw_ego_indicator(annotated, ego_speed, h, w)

        # Reasoning text
        draw_reasoning_text(annotated, current_reasoning, h, w)

        writer.write(annotated)

        # Collect frame data
        if frame_idx % sample_rate == 0:
            frame_objects = []
            for obj in tracker.tracks:
                if obj.age > 2:
                    continue
                frame_objects.append({
                    "track_id": obj.track_id,
                    "class": obj.cls,
                    "bbox": [round(x, 1) for x in obj.last_bbox],
                    "position": [round(obj.positions[-1][0], 1),
                                 round(obj.positions[-1][1], 1)],
                    "speed_kmph": round(obj.speed_kmph, 1),
                    "heading_deg": round(obj.heading_deg, 1),
                    "prediction": obj.prediction,
                    "predicted_traj": [(round(x, 1), round(y, 1))
                                       for x, y in obj.predicted_traj] if obj.predicted_traj else [],
                })
            objects_data.append({
                "frame": frame_idx,
                "t": round(t_clip, 2),
                "ego_speed_kmph": round(ego_speed, 1),
                "objects": frame_objects,
            })

        frame_idx += 1

    cap.release()
    writer.release()

    # Save data
    with open(os.path.join(output_dir, f"{clip_id}_objects.json"), "w") as f:
        json.dump(objects_data, f, indent=1)

    with open(os.path.join(output_dir, f"{clip_id}_ego_reasoning.json"), "w") as f:
        json.dump(ego_reasoning_data, f, indent=2)

    print(f"  {clip_id}: {frame_idx} frames, {gemini_calls} Gemini calls, "
          f"saved {out_path}")

    return {
        "clip_id": clip_id,
        "frames": frame_idx,
        "gemini_calls": gemini_calls,
        "ego_reasoning_entries": len(ego_reasoning_data),
        "annotated_video": out_path,
    }


# ============================================================================
# Entry Point
# ============================================================================

def run_perception(processed_dir: str, bag_dir: str = None, api_key: str = None,
                   clip_filter: str = None):
    output_dir = os.path.join(processed_dir, "perception")
    os.makedirs(output_dir, exist_ok=True)

    # Load clip metadata
    clips_path = os.path.join(processed_dir, "clips", "clips_metadata.json")
    with open(clips_path) as f:
        clips = json.load(f)
    print(f"Found {len(clips)} clips")

    # Extract ego velocities from rosbag
    ego_data = []
    if bag_dir:
        print("Extracting ego velocities from rosbag...")
        ego_data = extract_ego_velocities(bag_dir)
        print(f"  {len(ego_data)} ego velocity samples")
    else:
        # Try to load from studio extraction
        odom_path = os.path.join(processed_dir, "studio", "odom_data.json")
        if os.path.exists(odom_path):
            with open(odom_path) as f:
                ego_data = json.load(f)
            print(f"  Loaded {len(ego_data)} ego samples from studio data")

    # Setup Gemini
    gemini_model = None
    if api_key:
        gemini_model = setup_gemini(api_key)
        print("Gemini connected")

    # Process each clip
    summaries = []
    for clip in clips:
        if clip_filter and clip["clip_id"] != clip_filter:
            continue
        clip_path = (clip.get("clip_path") or clip.get("path")
                     or os.path.join(processed_dir, "clips", f"{clip['clip_id']}.mp4"))
        if not os.path.exists(clip_path):
            print(f"  SKIP: {clip_path} not found")
            continue

        result = process_clip(
            clip_path=clip_path,
            clip_meta=clip,
            ego_data=ego_data,
            gemini_model=gemini_model,
            output_dir=output_dir,
        )
        if result:
            summaries.append(result)

    # Save summary
    with open(os.path.join(output_dir, "perception_summary.json"), "w") as f:
        json.dump(summaries, f, indent=2)

    print("\n" + "=" * 50)
    print("PERCEPTION PROCESSING COMPLETE")
    print("=" * 50)
    print(f"Clips processed: {len(summaries)}")
    total_gemini = sum(s["gemini_calls"] for s in summaries)
    print(f"Total Gemini calls: {total_gemini}")
    print(f"Output: {output_dir}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Delby Perception Processor")
    parser.add_argument("--processed_dir", required=True)
    parser.add_argument("--bag_dir", help="Path to raw rosbag for ego velocity extraction")
    parser.add_argument("--api_key", help="Gemini API key")
    parser.add_argument("--clip", help="Process only this clip ID (e.g. clip_0000)")
    args = parser.parse_args()

    if args.api_key:
        os.environ["GOOGLE_API_KEY"] = args.api_key

    run_perception(args.processed_dir, args.bag_dir, args.api_key, args.clip)
