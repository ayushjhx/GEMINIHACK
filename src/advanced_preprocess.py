"""
Advanced Video Preprocessing for Delby Cortex
Uses YOLO for object detection, optical flow for velocity estimation,
and object tracking for consistent IDs across frames.

This module generates rich labels to feed into Gemini for better analysis.
3D understanding comes from LiDAR data, not monocular depth estimation.
"""

import os
import json
import cv2
import numpy as np
from pathlib import Path
from typing import List, Dict, Tuple, Optional, Any
from dataclasses import dataclass, asdict
from collections import defaultdict
import tempfile


def convert_to_serializable(obj):
    """Convert numpy types to Python native types for JSON serialization."""
    if isinstance(obj, np.integer):
        return int(obj)
    elif isinstance(obj, np.floating):
        return float(obj)
    elif isinstance(obj, np.ndarray):
        return obj.tolist()
    elif isinstance(obj, dict):
        return {k: convert_to_serializable(v) for k, v in obj.items()}
    elif isinstance(obj, (list, tuple)):
        return [convert_to_serializable(i) for i in obj]
    return obj

# Object classes relevant to Indian roads
INDIAN_ROAD_CLASSES = {
    # Vehicles
    "car": "four_wheeler",
    "truck": "heavy_vehicle",
    "bus": "heavy_vehicle",
    "motorcycle": "two_wheeler",
    "bicycle": "two_wheeler",
    # Indian specific
    "auto_rickshaw": "three_wheeler",
    "rickshaw": "three_wheeler",
    "tractor": "agricultural_vehicle",
    "bullock_cart": "animal_vehicle",
    # Pedestrians and animals
    "person": "pedestrian",
    "cow": "animal",
    "dog": "animal",
    "horse": "animal",
    # Infrastructure
    "traffic_light": "traffic_control",
    "stop_sign": "traffic_sign",
}

# Motion categories based on velocity
MOTION_CATEGORIES = {
    (0, 5): "stationary",
    (5, 15): "slow",
    (15, 30): "moderate",
    (30, 60): "fast",
    (60, float('inf')): "very_fast"
}


@dataclass
class TrackedObject:
    """Represents an object tracked across frames."""
    track_id: int
    class_name: str
    category: str
    positions: List[Tuple[float, float]]  # Center positions over time
    velocities: List[float]  # km/h at each frame
    bboxes: List[List[float]]  # Bounding boxes
    confidences: List[float]
    first_frame: int
    last_frame: int

    def to_dict(self) -> Dict:
        return {
            "track_id": self.track_id,
            "class": self.class_name,
            "category": self.category,
            "trajectory": {
                "positions": self.positions[-10:],  # Last 10 positions
                "avg_velocity": round(np.mean(self.velocities) if self.velocities else 0, 1),
                "max_velocity": round(max(self.velocities) if self.velocities else 0, 1),
                "motion_pattern": self._analyze_motion_pattern()
            },
            "presence": {
                "first_frame": self.first_frame,
                "last_frame": self.last_frame,
                "duration_frames": self.last_frame - self.first_frame + 1
            }
        }

    def _analyze_motion_pattern(self) -> str:
        """Analyze the motion pattern of this object."""
        if len(self.velocities) < 2:
            return "unknown"

        avg_vel = np.mean(self.velocities)
        vel_std = np.std(self.velocities)

        if avg_vel < 5:
            return "stationary"
        elif vel_std < 5:
            return "steady"
        elif self.velocities[-1] > self.velocities[0] * 1.5:
            return "accelerating"
        elif self.velocities[-1] < self.velocities[0] * 0.5:
            return "decelerating"
        else:
            return "variable"


class SimpleTracker:
    """Simple object tracker using IoU matching."""

    def __init__(self, iou_threshold: float = 0.3, max_age: int = 10):
        self.tracks: Dict[int, TrackedObject] = {}
        self.next_id = 0
        self.iou_threshold = iou_threshold
        self.max_age = max_age
        self.frame_count = 0

    def _iou(self, box1: List[float], box2: List[float]) -> float:
        """Calculate IoU between two boxes."""
        x1 = max(box1[0], box2[0])
        y1 = max(box1[1], box2[1])
        x2 = min(box1[2], box2[2])
        y2 = min(box1[3], box2[3])

        inter = max(0, x2 - x1) * max(0, y2 - y1)
        area1 = (box1[2] - box1[0]) * (box1[3] - box1[1])
        area2 = (box2[2] - box2[0]) * (box2[3] - box2[1])
        union = area1 + area2 - inter

        return inter / union if union > 0 else 0

    def update(self, detections: List[Dict], velocities: List[float] = None) -> List[Dict]:
        """Update tracks with new detections."""
        self.frame_count += 1

        if velocities is None:
            velocities = [0] * len(detections)

        # Match detections to existing tracks
        matched = set()
        updated_detections = []

        for i, det in enumerate(detections):
            best_track_id = None
            best_iou = self.iou_threshold

            for track_id, track in self.tracks.items():
                if track_id in matched:
                    continue
                if track.class_name != det["class"]:
                    continue

                iou = self._iou(track.bboxes[-1], det["bbox"])
                if iou > best_iou:
                    best_iou = iou
                    best_track_id = track_id

            if best_track_id is not None:
                # Update existing track
                track = self.tracks[best_track_id]
                track.positions.append(tuple(det["center"]))
                track.velocities.append(velocities[i])
                track.bboxes.append(det["bbox"])
                track.confidences.append(det["confidence"])
                track.last_frame = self.frame_count
                matched.add(best_track_id)

                det["track_id"] = best_track_id
            else:
                # Create new track
                category = INDIAN_ROAD_CLASSES.get(det["class"], "other")
                new_track = TrackedObject(
                    track_id=self.next_id,
                    class_name=det["class"],
                    category=category,
                    positions=[tuple(det["center"])],
                    velocities=[velocities[i]],
                    bboxes=[det["bbox"]],
                    confidences=[det["confidence"]],
                    first_frame=self.frame_count,
                    last_frame=self.frame_count
                )
                self.tracks[self.next_id] = new_track
                det["track_id"] = self.next_id
                self.next_id += 1

            updated_detections.append(det)

        # Remove old tracks
        to_remove = []
        for track_id, track in self.tracks.items():
            if self.frame_count - track.last_frame > self.max_age:
                to_remove.append(track_id)
        for track_id in to_remove:
            del self.tracks[track_id]

        return updated_detections

    def get_all_tracks(self) -> List[Dict]:
        """Get all tracks as dictionaries."""
        return [track.to_dict() for track in self.tracks.values()]


class AdvancedVideoPreprocessor:
    """
    Advanced video preprocessing with:
    - YOLO object detection
    - Object tracking across frames (consistent IDs)
    - Optical flow velocity estimation
    - Scene understanding
    - Lane detection
    - Risk assessment
    """

    def __init__(self, yolo_model: str = "yolov8n.pt"):
        """Initialize the preprocessor."""
        self.yolo_model = None
        self.tracker = SimpleTracker()

        # Try to load YOLO
        try:
            from ultralytics import YOLO
            self.yolo_model = YOLO(yolo_model)
            print(f"Loaded YOLO model: {yolo_model}")
        except ImportError:
            print("YOLO not available, using OpenCV fallback")
        except Exception as e:
            print(f"Could not load YOLO: {e}")

    def detect_objects(self, frame: np.ndarray) -> List[Dict]:
        """Detect objects in a frame."""
        if self.yolo_model is None:
            return self._detect_opencv(frame)

        results = self.yolo_model(frame, verbose=False)[0]
        detections = []

        for box in results.boxes:
            cls_id = int(box.cls[0])
            cls_name = results.names[cls_id]
            conf = float(box.conf[0])
            x1, y1, x2, y2 = [float(v) for v in box.xyxy[0].tolist()]

            detections.append({
                "class": cls_name,
                "confidence": round(conf, 3),
                "bbox": [x1, y1, x2, y2],
                "center": [float((x1 + x2) / 2), float((y1 + y2) / 2)],
                "size": [float(x2 - x1), float(y2 - y1)],
                "area": float((x2 - x1) * (y2 - y1))
            })

        return detections

    def _detect_opencv(self, frame: np.ndarray) -> List[Dict]:
        """Fallback detection using OpenCV."""
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        blurred = cv2.GaussianBlur(gray, (5, 5), 0)
        edges = cv2.Canny(blurred, 50, 150)
        contours, _ = cv2.findContours(edges, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

        detections = []
        for contour in contours:
            area = float(cv2.contourArea(contour))
            if area > 500:
                x, y, w, h = cv2.boundingRect(contour)
                detections.append({
                    "class": "object",
                    "confidence": 0.5,
                    "bbox": [float(x), float(y), float(x + w), float(y + h)],
                    "center": [float(x + w/2), float(y + h/2)],
                    "size": [float(w), float(h)],
                    "area": area
                })

        return detections

    def compute_velocities(
        self,
        prev_frame: np.ndarray,
        curr_frame: np.ndarray,
        detections: List[Dict],
        frame_interval: float,
        pixels_per_meter: float = 50.0
    ) -> List[float]:
        """Compute velocities using optical flow."""
        gray1 = cv2.cvtColor(prev_frame, cv2.COLOR_BGR2GRAY)
        gray2 = cv2.cvtColor(curr_frame, cv2.COLOR_BGR2GRAY)

        flow = cv2.calcOpticalFlowFarneback(
            gray1, gray2, None,
            pyr_scale=0.5, levels=3, winsize=15,
            iterations=3, poly_n=5, poly_sigma=1.2, flags=0
        )

        magnitude, _ = cv2.cartToPolar(flow[..., 0], flow[..., 1])

        velocities = []
        for det in detections:
            x1, y1, x2, y2 = [int(v) for v in det["bbox"]]
            region = magnitude[max(0,y1):y2, max(0,x1):x2]

            if region.size > 0:
                avg_flow = np.mean(region)
                vel_mps = (avg_flow / pixels_per_meter) / frame_interval
                vel_kmph = vel_mps * 3.6
                velocities.append(round(vel_kmph, 1))
            else:
                velocities.append(0)

        return velocities

    def detect_lanes(self, frame: np.ndarray) -> Dict:
        """Detect lane markings in the frame."""
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        h, w = gray.shape

        # Focus on lower half of frame (road area)
        roi = gray[h//2:, :]

        # Edge detection
        edges = cv2.Canny(roi, 50, 150)

        # Hough lines
        lines = cv2.HoughLinesP(edges, 1, np.pi/180, 50, minLineLength=50, maxLineGap=100)

        left_lines = []
        right_lines = []

        if lines is not None:
            for line in lines:
                x1, y1, x2, y2 = line[0]
                if x2 - x1 == 0:
                    continue
                slope = (y2 - y1) / (x2 - x1)

                # Filter by slope
                if 0.3 < abs(slope) < 2:
                    if slope < 0:
                        left_lines.append(line[0])
                    else:
                        right_lines.append(line[0])

        return {
            "left_lane_detected": len(left_lines) > 2,
            "right_lane_detected": len(right_lines) > 2,
            "lane_markings_visible": len(left_lines) + len(right_lines) > 4,
            "estimated_lane_count": 1 if len(left_lines) + len(right_lines) > 4 else 0
        }

    def analyze_scene_risk(self, detections: List[Dict], velocities: List[float]) -> Dict:
        """Analyze risk factors in the scene."""
        risk_factors = []
        risk_score = 0

        # Count object types
        pedestrians = sum(1 for d in detections if d["class"] == "person")
        two_wheelers = sum(1 for d in detections
                         if d["class"] in ["motorcycle", "bicycle"])
        heavy_vehicles = sum(1 for d in detections
                           if d["class"] in ["truck", "bus"])

        # Risk from pedestrians
        if pedestrians > 0:
            risk_factors.append(f"{pedestrians} pedestrian(s) in scene")
            risk_score += pedestrians * 2

        # Risk from two-wheelers (common in India)
        if two_wheelers > 2:
            risk_factors.append(f"{two_wheelers} two-wheelers - weaving risk")
            risk_score += two_wheelers

        # Risk from high velocities
        fast_objects = sum(1 for v in velocities if v > 50)
        if fast_objects > 0:
            risk_factors.append(f"{fast_objects} fast-moving object(s)")
            risk_score += fast_objects * 2

        # Risk from crowding
        if len(detections) > 10:
            risk_factors.append(f"Crowded scene ({len(detections)} objects)")
            risk_score += 3

        # Determine risk level
        if risk_score <= 3:
            risk_level = "low"
        elif risk_score <= 7:
            risk_level = "moderate"
        elif risk_score <= 12:
            risk_level = "high"
        else:
            risk_level = "critical"

        return {
            "risk_level": risk_level,
            "risk_score": risk_score,
            "risk_factors": risk_factors
        }

    def preprocess_video(
        self,
        video_path: str,
        output_path: str = None,
        sample_rate: int = 3,
        fps: float = 15.0
    ) -> Dict:
        """
        Full preprocessing pipeline.

        Args:
            video_path: Path to video
            output_path: Where to save results
            sample_rate: Process every Nth frame
            fps: Video FPS

        Returns:
            Comprehensive preprocessing results
        """
        print(f"Advanced preprocessing: {video_path}")

        cap = cv2.VideoCapture(video_path)
        if not cap.isOpened():
            return {"error": f"Could not open video: {video_path}"}

        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        video_fps = cap.get(cv2.CAP_PROP_FPS) or fps
        frame_interval = sample_rate / video_fps

        # Reset tracker
        self.tracker = SimpleTracker()

        frame_analyses = []
        prev_frame = None
        frame_idx = 0
        processed_count = 0

        while cap.isOpened():
            ret, frame = cap.read()
            if not ret:
                break

            if frame_idx % sample_rate == 0:
                timestamp = frame_idx / video_fps

                # Detect objects
                detections = self.detect_objects(frame)

                # Compute velocities
                if prev_frame is not None:
                    velocities = self.compute_velocities(
                        prev_frame, frame, detections, frame_interval
                    )
                else:
                    velocities = [0] * len(detections)

                # Update tracker
                tracked_detections = self.tracker.update(detections, velocities)

                # Add velocity to detections
                for i, det in enumerate(tracked_detections):
                    det["velocity_kmph"] = velocities[i] if i < len(velocities) else 0
                    for low, high in MOTION_CATEGORIES:
                        if low <= det["velocity_kmph"] < high:
                            det["motion_category"] = MOTION_CATEGORIES[(low, high)]
                            break

                # Detect lanes
                lanes = self.detect_lanes(frame)

                # Analyze risk
                risk = self.analyze_scene_risk(tracked_detections, velocities)

                # Scene composition
                h, w = frame.shape[:2]
                scene = {
                    "object_count": len(tracked_detections),
                    "pedestrians": sum(1 for d in tracked_detections if d["class"] == "person"),
                    "vehicles": sum(1 for d in tracked_detections
                                   if d["class"] in ["car", "truck", "bus", "motorcycle"]),
                    "density": "sparse" if len(tracked_detections) < 5 else
                              "moderate" if len(tracked_detections) < 10 else "crowded"
                }

                frame_analyses.append({
                    "timestamp": round(timestamp, 2),
                    "frame_index": frame_idx,
                    "objects": tracked_detections,
                    "lanes": lanes,
                    "risk": risk,
                    "scene": scene
                })

                prev_frame = frame.copy()
                processed_count += 1

            frame_idx += 1

        cap.release()

        # Get final tracks
        all_tracks = self.tracker.get_all_tracks()

        # Aggregate statistics
        all_classes = []
        all_velocities = []
        for fa in frame_analyses:
            for obj in fa["objects"]:
                all_classes.append(obj["class"])
                if obj.get("velocity_kmph", 0) > 0:
                    all_velocities.append(obj["velocity_kmph"])

        class_counts = defaultdict(int)
        for cls in all_classes:
            class_counts[cls] += 1

        # Find key events
        key_events = []
        for fa in frame_analyses:
            # High risk frames
            if fa["risk"]["risk_level"] in ["high", "critical"]:
                key_events.append({
                    "timestamp": fa["timestamp"],
                    "type": "high_risk",
                    "details": fa["risk"]["risk_factors"]
                })

            # Fast objects
            for obj in fa["objects"]:
                if obj.get("velocity_kmph", 0) > 50:
                    key_events.append({
                        "timestamp": fa["timestamp"],
                        "type": "fast_object",
                        "object": obj["class"],
                        "velocity": obj["velocity_kmph"]
                    })

        result = {
            "video_path": video_path,
            "video_info": {
                "total_frames": total_frames,
                "fps": video_fps,
                "duration_seconds": round(total_frames / video_fps, 2),
                "frames_processed": processed_count
            },
            "object_statistics": {
                "class_counts": dict(class_counts),
                "unique_classes": list(class_counts.keys()),
                "total_detections": len(all_classes),
                "avg_velocity_kmph": round(np.mean(all_velocities), 1) if all_velocities else 0,
                "max_velocity_kmph": round(max(all_velocities), 1) if all_velocities else 0
            },
            "tracked_objects": all_tracks,
            "key_events": key_events[:20],  # Top 20 events
            "frame_analyses": frame_analyses,
            "overall_risk": self._compute_overall_risk(frame_analyses)
        }

        if output_path:
            # Convert numpy types to Python native for JSON serialization
            serializable_result = convert_to_serializable(result)
            with open(output_path, 'w') as f:
                json.dump(serializable_result, f, indent=2)
            print(f"  Saved to: {output_path}")

        return result

    def _compute_overall_risk(self, frame_analyses: List[Dict]) -> Dict:
        """Compute overall risk assessment."""
        risk_levels = [fa["risk"]["risk_level"] for fa in frame_analyses]
        risk_scores = [fa["risk"]["risk_score"] for fa in frame_analyses]

        level_counts = defaultdict(int)
        for level in risk_levels:
            level_counts[level] += 1

        return {
            "avg_risk_score": round(np.mean(risk_scores), 1) if risk_scores else 0,
            "max_risk_score": max(risk_scores) if risk_scores else 0,
            "risk_level_distribution": dict(level_counts),
            "dominant_risk_level": max(level_counts, key=level_counts.get) if level_counts else "unknown"
        }

    def generate_gemini_context(self, preprocessing: Dict) -> str:
        """Generate rich context string for Gemini prompt."""
        lines = [
            "=" * 70,
            "ADVANCED PREPROCESSING ANALYSIS",
            "(Object Detection, Tracking, Velocity Estimation, Risk Assessment)",
            "=" * 70,
            "",
            f"Video Duration: {preprocessing['video_info']['duration_seconds']}s",
            f"Frames Analyzed: {preprocessing['video_info']['frames_processed']}",
            "",
            "=== DETECTED OBJECTS ===",
        ]

        for cls, count in preprocessing["object_statistics"]["class_counts"].items():
            category = INDIAN_ROAD_CLASSES.get(cls, "other")
            lines.append(f"  {cls} ({category}): {count} detections")

        lines.append("")
        lines.append(f"Average Object Velocity: {preprocessing['object_statistics']['avg_velocity_kmph']} km/h")
        lines.append(f"Max Object Velocity: {preprocessing['object_statistics']['max_velocity_kmph']} km/h")

        lines.append("")
        lines.append("=== TRACKED OBJECTS (Consistent IDs Across Frames) ===")

        for track in preprocessing["tracked_objects"][:10]:
            traj = track["trajectory"]
            lines.append(
                f"  Track #{track['track_id']}: {track['class']} - "
                f"avg {traj['avg_velocity']}km/h, max {traj['max_velocity']}km/h, "
                f"pattern: {traj['motion_pattern']}"
            )

        lines.append("")
        lines.append("=== KEY EVENTS ===")

        for event in preprocessing["key_events"][:10]:
            if event["type"] == "high_risk":
                lines.append(f"  [{event['timestamp']}s] HIGH RISK: {', '.join(event['details'])}")
            elif event["type"] == "fast_object":
                lines.append(f"  [{event['timestamp']}s] FAST: {event['object']} at {event['velocity']}km/h")

        lines.append("")
        lines.append("=== OVERALL RISK ASSESSMENT ===")
        risk = preprocessing["overall_risk"]
        lines.append(f"  Average Risk Score: {risk['avg_risk_score']}/15")
        lines.append(f"  Dominant Risk Level: {risk['dominant_risk_level']}")
        lines.append(f"  Risk Distribution: {risk['risk_level_distribution']}")

        lines.append("")
        lines.append("=" * 70)
        lines.append("Use this preprocessing data to enhance your forensic analysis.")
        lines.append("Pay special attention to tracked objects and their motion patterns.")
        lines.append("=" * 70)
        lines.append("")

        return "\n".join(lines)


def preprocess_all_clips(clips_dir: str, output_dir: str) -> Dict[str, str]:
    """Preprocess all clips in a directory."""
    preprocessor = AdvancedVideoPreprocessor()

    clips_path = Path(clips_dir)
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)

    clip_files = sorted(clips_path.glob("*.mp4"))
    print(f"Found {len(clip_files)} clips")

    results = {}
    for clip_file in clip_files:
        clip_id = clip_file.stem
        out_file = output_path / f"{clip_id}_preprocess.json"

        try:
            preprocessor.preprocess_video(str(clip_file), str(out_file))
            results[clip_id] = str(out_file)
        except Exception as e:
            print(f"  Error: {clip_id}: {e}")

    return results


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("--clips_dir", required=True)
    parser.add_argument("--output_dir", required=True)

    args = parser.parse_args()
    preprocess_all_clips(args.clips_dir, args.output_dir)
