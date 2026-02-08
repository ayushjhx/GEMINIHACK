"""
Forensic Indexer for Delby AI
Uses Gemini to analyze video clips and generate reasoning-rich descriptions
Enhanced with preprocessing from object detection and velocity estimation
"""

import os
import json
import time
from pathlib import Path
from typing import List, Dict, Optional
import google.generativeai as genai
from google.generativeai.types import HarmCategory, HarmBlockThreshold


# Forensic analysis system prompt
FORENSIC_SYSTEM_PROMPT = """You are an expert traffic safety analyst specializing in Indian road conditions.
Your task is to analyze dashcam footage and provide detailed forensic analysis of traffic events.

For the video clip provided, analyze and output a JSON object with the following structure:

{
    "summary": "Brief 1-2 sentence overview of what happens in this clip",
    "traffic_flow": "Description of overall traffic conditions (light/moderate/heavy, organized/chaotic)",
    "events": [
        {
            "timestamp": "Approximate time in clip (e.g., '0:05-0:08')",
            "type": "Event type (overtaking, braking, lane_change, near_miss, jaywalking, obstruction, signal_violation, aggressive_driving, yielding, etc.)",
            "actors": ["List of involved vehicles/pedestrians (auto_rickshaw, motorbike, truck, car, pedestrian, cyclist, cow, dog, etc.)"],
            "action": "Detailed description of what happened",
            "reasoning": "Why this happened - intent analysis, cause-effect reasoning",
            "severity": "low/medium/high",
            "road_user_behavior": "Assessment of behavior (cautious, normal, aggressive, reckless)"
        }
    ],
    "hazards": [
        {
            "type": "Type of hazard (pothole, debris, animal, pedestrian_crossing, unmarked_speedbreaker, waterlogging, etc.)",
            "location": "Where in frame (left, center, right, road_edge)",
            "description": "Details about the hazard"
        }
    ],
    "driver_actions": [
        {
            "action": "What the ego vehicle driver did (braking, accelerating, swerving, honking_response, etc.)",
            "reason": "Inferred reason for the action",
            "appropriateness": "Was this the right response? (appropriate, excessive, insufficient)"
        }
    ],
    "road_conditions": {
        "surface": "Description of road surface quality",
        "markings": "Visibility of lane markings",
        "lighting": "Lighting conditions",
        "weather": "Weather observations if visible"
    },
    "safety_score": 1-10,
    "notable_indian_road_elements": ["List any India-specific elements: auto_rickshaws, cows, street_vendors, chai_stalls, unmarked_intersections, etc."]
}

Focus on:
1. REASONING - Explain WHY things happened, not just WHAT happened
2. INTENT - Was behavior aggressive, defensive, distracted?
3. CAUSATION - What triggered each event?
4. INDIAN CONTEXT - Recognize India-specific road users and situations

Be specific about timestamps and detailed in your analysis. This will be used for safety auditing.
"""


class ForensicIndexer:
    """Analyze video clips using Gemini and generate forensic descriptions."""

    def __init__(self, api_key: str, model_name: str = "gemini-3-flash-preview"):
        """
        Initialize the indexer.

        Args:
            api_key: Google AI API key
            model_name: Gemini model to use
        """
        genai.configure(api_key=api_key)

        # Configure safety settings to allow analysis of potentially concerning driving
        safety_settings = {
            HarmCategory.HARM_CATEGORY_HARASSMENT: HarmBlockThreshold.BLOCK_NONE,
            HarmCategory.HARM_CATEGORY_HATE_SPEECH: HarmBlockThreshold.BLOCK_NONE,
            HarmCategory.HARM_CATEGORY_SEXUALLY_EXPLICIT: HarmBlockThreshold.BLOCK_NONE,
            HarmCategory.HARM_CATEGORY_DANGEROUS_CONTENT: HarmBlockThreshold.BLOCK_NONE,
        }

        self.model = genai.GenerativeModel(
            model_name=model_name,
            safety_settings=safety_settings,
            system_instruction=FORENSIC_SYSTEM_PROMPT
        )

    def analyze_clip(self, video_path: str, clip_metadata: dict = None) -> dict:
        """
        Analyze a single video clip.

        Args:
            video_path: Path to the video clip
            clip_metadata: Optional metadata about the clip

        Returns:
            Analysis result dictionary
        """
        print(f"Analyzing: {video_path}")

        # Upload video to Gemini
        video_file = genai.upload_file(path=video_path)

        # Wait for processing
        while video_file.state.name == "PROCESSING":
            print("  Processing video...")
            time.sleep(2)
            video_file = genai.get_file(video_file.name)

        if video_file.state.name == "FAILED":
            raise ValueError(f"Video processing failed: {video_file.state.name}")

        # Generate analysis
        prompt = "Analyze this traffic dashcam footage and provide your forensic analysis in JSON format."

        response = self.model.generate_content(
            [video_file, prompt],
            generation_config=genai.types.GenerationConfig(
                temperature=0.2,
                response_mime_type="application/json"
            )
        )

        # Parse response
        try:
            analysis = json.loads(response.text)
        except json.JSONDecodeError:
            # Try to extract JSON from response
            text = response.text
            start = text.find('{')
            end = text.rfind('}') + 1
            if start >= 0 and end > start:
                analysis = json.loads(text[start:end])
            else:
                analysis = {"raw_response": text, "parse_error": True}

        # Add metadata
        result = {
            "clip_id": clip_metadata.get("clip_id") if clip_metadata else Path(video_path).stem,
            "video_path": video_path,
            "start_time": clip_metadata.get("start_time", 0) if clip_metadata else 0,
            "end_time": clip_metadata.get("end_time", 0) if clip_metadata else 0,
            "analysis": analysis
        }

        # Clean up uploaded file
        try:
            genai.delete_file(video_file.name)
        except Exception:
            pass

        return result

    def analyze_all_clips(
        self,
        clips_dir: str,
        output_path: str,
        metadata_path: str = None,
        max_clips: int = None
    ) -> List[dict]:
        """
        Analyze all clips in a directory.

        Args:
            clips_dir: Directory containing video clips
            output_path: Path to save analysis results
            metadata_path: Path to clips metadata JSON
            max_clips: Maximum number of clips to analyze

        Returns:
            List of analysis results
        """
        clips_path = Path(clips_dir)
        output = Path(output_path)

        # Load metadata if available
        metadata = {}
        if metadata_path and Path(metadata_path).exists():
            with open(metadata_path) as f:
                metadata_list = json.load(f)
                metadata = {m["clip_id"]: m for m in metadata_list}

        # Find all clips
        clip_files = sorted(clips_path.glob("*.mp4"))
        if max_clips:
            clip_files = clip_files[:max_clips]

        print(f"Found {len(clip_files)} clips to analyze")

        results = []
        for i, clip_file in enumerate(clip_files):
            clip_id = clip_file.stem
            clip_meta = metadata.get(clip_id, {})

            try:
                result = self.analyze_clip(str(clip_file), clip_meta)
                results.append(result)

                # Save incrementally
                with open(output, 'w') as f:
                    json.dump(results, f, indent=2)

                print(f"  [{i+1}/{len(clip_files)}] Completed: {clip_id}")

                # Rate limiting
                time.sleep(1)

            except Exception as e:
                print(f"  Error analyzing {clip_id}: {e}")
                results.append({
                    "clip_id": clip_id,
                    "video_path": str(clip_file),
                    "error": str(e)
                })

        print(f"\nAnalysis complete. Results saved to {output}")
        return results


def create_search_index(analysis_path: str, output_path: str):
    """
    Create a searchable text index from analysis results.

    Args:
        analysis_path: Path to analysis JSON
        output_path: Path to save search index
    """
    with open(analysis_path) as f:
        analyses = json.load(f)

    search_docs = []

    for item in analyses:
        if "error" in item:
            continue

        analysis = item.get("analysis", {})

        # Create searchable text document
        text_parts = []

        # Summary
        if "summary" in analysis:
            text_parts.append(f"Summary: {analysis['summary']}")

        # Traffic flow
        if "traffic_flow" in analysis:
            text_parts.append(f"Traffic: {analysis['traffic_flow']}")

        # Events
        for event in analysis.get("events", []):
            event_text = f"Event at {event.get('timestamp', 'unknown')}: "
            event_text += f"{event.get('type', 'unknown')} involving {', '.join(event.get('actors', []))}. "
            event_text += f"{event.get('action', '')} "
            event_text += f"Reason: {event.get('reasoning', '')} "
            event_text += f"Severity: {event.get('severity', 'unknown')}. "
            event_text += f"Behavior: {event.get('road_user_behavior', 'unknown')}."
            text_parts.append(event_text)

        # Hazards
        for hazard in analysis.get("hazards", []):
            hazard_text = f"Hazard: {hazard.get('type', 'unknown')} at {hazard.get('location', 'unknown')}. "
            hazard_text += hazard.get('description', '')
            text_parts.append(hazard_text)

        # Driver actions
        for action in analysis.get("driver_actions", []):
            action_text = f"Driver action: {action.get('action', '')} because {action.get('reason', '')}. "
            action_text += f"Response was {action.get('appropriateness', 'unknown')}."
            text_parts.append(action_text)

        # Notable elements
        notable = analysis.get("notable_indian_road_elements", [])
        if notable:
            text_parts.append(f"Notable elements: {', '.join(notable)}")

        search_doc = {
            "clip_id": item["clip_id"],
            "video_path": item["video_path"],
            "start_time": item.get("start_time", 0),
            "end_time": item.get("end_time", 0),
            "text": " ".join(text_parts),
            "summary": analysis.get("summary", ""),
            "safety_score": analysis.get("safety_score", 5),
            "events": analysis.get("events", []),
            "full_analysis": analysis
        }

        search_docs.append(search_doc)

    with open(output_path, 'w') as f:
        json.dump(search_docs, f, indent=2)

    print(f"Created search index with {len(search_docs)} documents at {output_path}")


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Forensic video analysis with Gemini")
    parser.add_argument("--api_key", required=True, help="Google AI API key")
    parser.add_argument("--clips_dir", required=True, help="Directory with video clips")
    parser.add_argument("--output", required=True, help="Output path for analysis")
    parser.add_argument("--metadata", help="Path to clips metadata JSON")
    parser.add_argument("--max_clips", type=int, help="Maximum clips to analyze")
    parser.add_argument("--create_index", action="store_true", help="Also create search index")

    args = parser.parse_args()

    indexer = ForensicIndexer(api_key=args.api_key)

    results = indexer.analyze_all_clips(
        clips_dir=args.clips_dir,
        output_path=args.output,
        metadata_path=args.metadata,
        max_clips=args.max_clips
    )

    if args.create_index:
        index_path = args.output.replace('.json', '_index.json')
        create_search_index(args.output, index_path)
