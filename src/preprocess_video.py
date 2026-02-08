"""
Video Preprocessing for Delby Cortex
Uses SAM (Segment Anything) + Optical Flow for velocity estimation
Feeds structured data to Gemini for better understanding
"""

import os
import json
import cv2
import numpy as np
from pathlib import Path
from typing import List, Dict, Tuple, Optional
import subprocess
import tempfile

# Try to import SAM - will use fallback if not available
try:
    from segment_anything import sam_model_registry, SamAutomaticMaskGenerator
    SAM_AVAILABLE = True
except ImportError:
    SAM_AVAILABLE = False
    print("SAM not available - using OpenCV-based segmentation")

# Try to import YOLO for object detection
try:
    from ultralytics import YOLO
    YOLO_AVAILABLE = True
except ImportError:
    YOLO_AVAILABLE = False
    print("YOLO not available - using basic detection")


class VideoPreprocessor:
    """Preprocess video clips with object detection, segmentation, and velocity estimation."""

    def __init__(self, sam_checkpoint: str = None, yolo_model: str = "yolov8n.pt"):
        """
        Initialize preprocessor.

        Args:
            sam_checkpoint: Path to SAM checkpoint (optional)
            yolo_model: YOLO model to use for object detection
        """
        self.sam_generator = None
        self.yolo_model = None

        # Initialize YOLO for object detection
        if YOLO_AVAILABLE:
            try:
                self.yolo_model = YOLO(yolo_model)
                print(f"YOLO model loaded: {yolo_model}")
            except Exception as e:
                print(f"Could not load YOLO: {e}")

        # Initialize SAM for segmentation
        if SAM_AVAILABLE and sam_checkpoint and os.path.exists(sam_checkpoint):
            try:
                sam = sam_model_registry["vit_h"](checkpoint=sam_checkpoint)
                self.sam_generator = SamAutomaticMaskGenerator(sam)
                print("SAM model loaded")
            except Exception as e:
                print(f"Could not load SAM: {e}")

    def extract_frames(self, video_path: str, sample_rate: int = 5) -> List[np.ndarray]:
        """
        Extract frames from video at regular intervals.

        Args:
            video_path: Path to video file
            sample_rate: Extract every Nth frame

        Returns:
            List of frames as numpy arrays
        """
        cap = cv2.VideoCapture(video_path)
        frames = []
        frame_idx = 0

        while cap.isOpened():
            ret, frame = cap.read()
            if not ret:
                break

            if frame_idx % sample_rate == 0:
                frames.append(frame)

            frame_idx += 1

        cap.release()
        return frames

    def detect_objects_yolo(self, frame: np.ndarray) -> List[Dict]:
        """
        Detect objects using YOLO.

        Args:
            frame: Input frame

        Returns:
            List of detected objects with bounding boxes and classes
        """
        if self.yolo_model is None:
            return self._detect_objects_opencv(frame)

        results = self.yolo_model(frame, verbose=False)[0]
        detections = []

        for box in results.boxes:
            cls_id = int(box.cls[0])
            cls_name = results.names[cls_id]
            conf = float(box.conf[0])
            x1, y1, x2, y2 = box.xyxy[0].tolist()

            detections.append({
                "class": cls_name,
                "confidence": conf,
                "bbox": [x1, y1, x2, y2],
                "center": [(x1 + x2) / 2, (y1 + y2) / 2],
                "area": (x2 - x1) * (y2 - y1)
            })

        return detections

    def _detect_objects_opencv(self, frame: np.ndarray) -> List[Dict]:
        """Fallback object detection using OpenCV."""
        # Convert to grayscale
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

        # Use simple contour detection
        blurred = cv2.GaussianBlur(gray, (5, 5), 0)
        edges = cv2.Canny(blurred, 50, 150)
        contours, _ = cv2.findContours(edges, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

        detections = []
        for contour in contours:
            area = cv2.contourArea(contour)
            if area > 1000:  # Filter small contours
                x, y, w, h = cv2.boundingRect(contour)
                detections.append({
                    "class": "object",
                    "confidence": 0.5,
                    "bbox": [x, y, x + w, y + h],
                    "center": [x + w/2, y + h/2],
                    "area": area
                })

        return detections

    def compute_optical_flow(self, frame1: np.ndarray, frame2: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """
        Compute optical flow between two frames.

        Args:
            frame1: Previous frame
            frame2: Current frame

        Returns:
            Tuple of (magnitude, angle) arrays
        """
        gray1 = cv2.cvtColor(frame1, cv2.COLOR_BGR2GRAY)
        gray2 = cv2.cvtColor(frame2, cv2.COLOR_BGR2GRAY)

        # Compute dense optical flow using Farneback method
        flow = cv2.calcOpticalFlowFarneback(
            gray1, gray2, None,
            pyr_scale=0.5, levels=3, winsize=15,
            iterations=3, poly_n=5, poly_sigma=1.2, flags=0
        )

        # Convert to magnitude and angle
        magnitude, angle = cv2.cartToPolar(flow[..., 0], flow[..., 1])

        return magnitude, angle

    def estimate_object_velocities(
        self,
        detections1: List[Dict],
        detections2: List[Dict],
        flow_magnitude: np.ndarray,
        frame_interval: float,
        pixels_per_meter: float = 50.0
    ) -> List[Dict]:
        """
        Estimate velocities of detected objects using optical flow.

        Args:
            detections1: Detections from previous frame
            detections2: Detections from current frame
            flow_magnitude: Optical flow magnitude
            frame_interval: Time between frames in seconds
            pixels_per_meter: Approximate scale factor

        Returns:
            List of objects with velocity estimates
        """
        velocities = []

        for det2 in detections2:
            x1, y1, x2, y2 = [int(v) for v in det2["bbox"]]

            # Get flow in bounding box region
            region_flow = flow_magnitude[y1:y2, x1:x2]
            if region_flow.size > 0:
                avg_flow = np.mean(region_flow)

                # Convert to velocity (meters per second)
                velocity_mps = (avg_flow / pixels_per_meter) / frame_interval
                velocity_kmph = velocity_mps * 3.6

                velocities.append({
                    **det2,
                    "velocity_kmph": round(velocity_kmph, 1),
                    "velocity_mps": round(velocity_mps, 2),
                    "motion_level": "stationary" if velocity_kmph < 5 else
                                   "slow" if velocity_kmph < 20 else
                                   "moderate" if velocity_kmph < 50 else "fast"
                })
            else:
                velocities.append({**det2, "velocity_kmph": 0, "motion_level": "unknown"})

        return velocities

    def segment_frame_sam(self, frame: np.ndarray) -> List[Dict]:
        """
        Segment frame using SAM.

        Args:
            frame: Input frame

        Returns:
            List of segments with masks
        """
        if self.sam_generator is None:
            return []

        masks = self.sam_generator.generate(frame)
        segments = []

        for mask in masks[:20]:  # Limit to top 20 segments
            segments.append({
                "area": int(mask["area"]),
                "bbox": mask["bbox"],
                "stability_score": float(mask["stability_score"]),
                "predicted_iou": float(mask["predicted_iou"])
            })

        return segments

    def analyze_scene_composition(self, frame: np.ndarray, detections: List[Dict]) -> Dict:
        """
        Analyze overall scene composition.

        Args:
            frame: Input frame
            detections: Detected objects

        Returns:
            Scene composition analysis
        """
        h, w = frame.shape[:2]

        # Categorize objects by region
        left_objects = []
        center_objects = []
        right_objects = []

        for det in detections:
            cx = det["center"][0]
            if cx < w / 3:
                left_objects.append(det["class"])
            elif cx < 2 * w / 3:
                center_objects.append(det["class"])
            else:
                right_objects.append(det["class"])

        # Count object types
        object_counts = {}
        for det in detections:
            cls = det["class"]
            object_counts[cls] = object_counts.get(cls, 0) + 1

        # Analyze crowding
        total_bbox_area = sum(det["area"] for det in detections)
        frame_area = h * w
        density = total_bbox_area / frame_area if frame_area > 0 else 0

        return {
            "total_objects": len(detections),
            "object_counts": object_counts,
            "left_region": left_objects,
            "center_region": center_objects,
            "right_region": right_objects,
            "scene_density": round(density, 3),
            "crowding_level": "sparse" if density < 0.1 else
                            "moderate" if density < 0.3 else "crowded"
        }

    def preprocess_video(
        self,
        video_path: str,
        output_path: str = None,
        sample_rate: int = 5,
        fps: float = 15.0
    ) -> Dict:
        """
        Full preprocessing pipeline for a video.

        Args:
            video_path: Path to video file
            output_path: Path to save preprocessing results
            sample_rate: Sample every Nth frame
            fps: Video FPS for timing calculations

        Returns:
            Preprocessing results dictionary
        """
        print(f"Preprocessing: {video_path}")

        # Extract frames
        frames = self.extract_frames(video_path, sample_rate)
        print(f"  Extracted {len(frames)} frames")

        if len(frames) < 2:
            return {"error": "Not enough frames"}

        frame_interval = sample_rate / fps

        # Process each frame
        frame_analyses = []
        prev_frame = None
        prev_detections = []

        for i, frame in enumerate(frames):
            timestamp = i * sample_rate / fps

            # Detect objects
            detections = self.detect_objects_yolo(frame)

            # Compute velocities if we have previous frame
            if prev_frame is not None:
                magnitude, angle = self.compute_optical_flow(prev_frame, frame)
                detections_with_velocity = self.estimate_object_velocities(
                    prev_detections, detections, magnitude, frame_interval
                )
            else:
                detections_with_velocity = [{**d, "velocity_kmph": 0, "motion_level": "unknown"} for d in detections]

            # Analyze scene
            scene = self.analyze_scene_composition(frame, detections)

            frame_analyses.append({
                "timestamp": round(timestamp, 2),
                "frame_index": i * sample_rate,
                "objects": detections_with_velocity,
                "scene": scene
            })

            prev_frame = frame
            prev_detections = detections

        # Aggregate analysis
        all_objects = []
        for fa in frame_analyses:
            for obj in fa["objects"]:
                all_objects.append(obj["class"])

        object_frequency = {}
        for obj in all_objects:
            object_frequency[obj] = object_frequency.get(obj, 0) + 1

        # Find key events (objects moving fast)
        key_events = []
        for fa in frame_analyses:
            for obj in fa["objects"]:
                if obj.get("velocity_kmph", 0) > 30:
                    key_events.append({
                        "timestamp": fa["timestamp"],
                        "object": obj["class"],
                        "velocity": obj["velocity_kmph"],
                        "motion": obj["motion_level"]
                    })

        result = {
            "video_path": video_path,
            "total_frames_analyzed": len(frames),
            "duration_analyzed": round(len(frames) * sample_rate / fps, 2),
            "object_frequency": object_frequency,
            "key_motion_events": key_events[:10],  # Top 10
            "frame_analyses": frame_analyses,
            "summary": {
                "unique_object_types": len(object_frequency),
                "total_detections": len(all_objects),
                "avg_objects_per_frame": round(len(all_objects) / len(frames), 1) if frames else 0,
                "high_velocity_events": len(key_events)
            }
        }

        # Save results
        if output_path:
            with open(output_path, 'w') as f:
                json.dump(result, f, indent=2)
            print(f"  Saved preprocessing to: {output_path}")

        return result

    def generate_gemini_prompt_context(self, preprocessing: Dict) -> str:
        """
        Generate context string for Gemini prompt from preprocessing results.

        Args:
            preprocessing: Preprocessing results

        Returns:
            Context string to prepend to Gemini prompt
        """
        ctx_parts = [
            "=== PREPROCESSING ANALYSIS (from object detection and motion estimation) ===",
            "",
            f"Video Duration: {preprocessing.get('duration_analyzed', 0)} seconds",
            f"Frames Analyzed: {preprocessing.get('total_frames_analyzed', 0)}",
            "",
            "DETECTED OBJECTS:",
        ]

        for obj_class, count in preprocessing.get("object_frequency", {}).items():
            ctx_parts.append(f"  - {obj_class}: {count} detections")

        ctx_parts.append("")
        ctx_parts.append("KEY MOTION EVENTS:")

        for event in preprocessing.get("key_motion_events", [])[:5]:
            ctx_parts.append(
                f"  - At {event['timestamp']}s: {event['object']} moving at {event['velocity']} km/h ({event['motion']})"
            )

        ctx_parts.append("")
        ctx_parts.append("FRAME-BY-FRAME SUMMARY:")

        for fa in preprocessing.get("frame_analyses", [])[:5]:  # First 5 frames
            obj_summary = ", ".join([f"{o['class']}({o.get('velocity_kmph', 0):.0f}km/h)"
                                    for o in fa.get("objects", [])[:3]])
            ctx_parts.append(f"  - {fa['timestamp']}s: {obj_summary}")

        ctx_parts.append("")
        ctx_parts.append("Use this preprocessing data to enhance your video analysis.")
        ctx_parts.append("=" * 70)
        ctx_parts.append("")

        return "\n".join(ctx_parts)


def preprocess_clip_directory(
    clips_dir: str,
    output_dir: str,
    yolo_model: str = "yolov8n.pt"
) -> Dict[str, str]:
    """
    Preprocess all clips in a directory.

    Args:
        clips_dir: Directory containing video clips
        output_dir: Directory to save preprocessing results
        yolo_model: YOLO model to use

    Returns:
        Mapping of clip_id to preprocessing file path
    """
    preprocessor = VideoPreprocessor(yolo_model=yolo_model)

    clips_path = Path(clips_dir)
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)

    clip_files = sorted(clips_path.glob("*.mp4"))
    print(f"Found {len(clip_files)} clips to preprocess")

    results = {}

    for clip_file in clip_files:
        clip_id = clip_file.stem
        output_file = output_path / f"{clip_id}_preprocessing.json"

        try:
            preprocessor.preprocess_video(str(clip_file), str(output_file))
            results[clip_id] = str(output_file)
        except Exception as e:
            print(f"  Error preprocessing {clip_id}: {e}")

    return results


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Preprocess video clips for Gemini")
    parser.add_argument("--clips_dir", required=True, help="Directory with video clips")
    parser.add_argument("--output_dir", required=True, help="Output directory for preprocessing")
    parser.add_argument("--yolo_model", default="yolov8n.pt", help="YOLO model to use")

    args = parser.parse_args()

    results = preprocess_clip_directory(
        clips_dir=args.clips_dir,
        output_dir=args.output_dir,
        yolo_model=args.yolo_model
    )

    print(f"\nPreprocessed {len(results)} clips")
