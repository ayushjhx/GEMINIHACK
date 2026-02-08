"""
Audio Processor — Transcribe trucker audio with Gemini, generate action labels + behavioral supplements.
"""

import os
import json
import time
import sys
from pathlib import Path

import google.generativeai as genai
from google.api_core import exceptions as google_exceptions

API_KEY = os.environ.get("GOOGLE_API_KEY", "")
DATA_DIR = Path(os.environ.get("DELBY_DATA_DIR", "./data/processed"))
SESSION = "rosbag2_2026_01_05-16_34_18"

AUDIO_MAP = {
    "000.m4a": "clip_0000",
    "001.m4a": "clip_0001",
    "002.m4a": "clip_0002",
}


def transcribe_audio(model, audio_path: str) -> dict:
    """Upload audio to Gemini and get transcription + translation."""
    print(f"  Uploading {audio_path}...")
    audio_file = genai.upload_file(audio_path, mime_type="audio/mp4")

    # Wait for processing
    while audio_file.state.name == "PROCESSING":
        time.sleep(2)
        audio_file = genai.get_file(audio_file.name)

    if audio_file.state.name == "FAILED":
        return {"error": f"Upload failed: {audio_file.state.name}"}

    prompt = """Listen to this audio clip from a truck driver on Indian roads.

1. Detect the language being spoken.
2. Transcribe the FULL audio in the original language.
3. Translate the FULL transcription to English.
4. Identify any driving actions, observations, or intentions mentioned (e.g., "turning left", "slowing down", "there's a pedestrian", "overtaking", "honking", "stopping for signal").
5. Identify the emotional state / urgency level (calm, alert, stressed, urgent).

Return ONLY valid JSON:
{
    "language": "<detected language>",
    "original_transcript": "<full transcript in original language>",
    "english_transcript": "<full English translation>",
    "driving_actions": [
        {"timestamp_approx": "<early/mid/late in clip>", "action": "<action described>", "context": "<surrounding context>"}
    ],
    "emotional_state": "<calm/alert/stressed/urgent>",
    "urgency_level": "<low/medium/high>",
    "key_observations": ["<observation1>", "<observation2>"]
}"""

    for attempt in range(3):
        try:
            response = model.generate_content(
                [audio_file, prompt],
                generation_config=genai.GenerationConfig(temperature=0.2, max_output_tokens=2000),
            )
            text = response.text.strip()
            if "```json" in text:
                text = text.split("```json")[1].split("```")[0]
            elif "```" in text:
                text = text.split("```")[1].split("```")[0]
            return json.loads(text.strip())
        except google_exceptions.ResourceExhausted:
            wait = (attempt + 1) * 30
            print(f"  Rate limited, waiting {wait}s...")
            time.sleep(wait)
        except json.JSONDecodeError:
            print(f"  JSON parse error, raw: {response.text[:200]}")
            return {"english_transcript": response.text, "language": "unknown", "driving_actions": [], "error": "parse_error"}
        except Exception as e:
            print(f"  Error: {e}")
            if attempt < 2:
                time.sleep(15)
            else:
                return {"error": str(e)}
    return {"error": "max retries exceeded"}


def generate_action_labels(model, transcript_data: dict, clip_id: str, ego_reasoning: list) -> dict:
    """Use Gemini to generate enriched action labels."""
    ego_text = ""
    for e in ego_reasoning[:5]:
        ego_text += f"  t={e.get('t',0):.1f}s: {e.get('reasoning','')}\n"

    prompt = f"""You are analyzing clip {clip_id} from an autonomous truck on Indian roads.

## TRUCKER AUDIO (translated to English)
Language: {transcript_data.get('language', 'unknown')}
Transcript: {transcript_data.get('english_transcript', 'N/A')}
Actions mentioned: {json.dumps(transcript_data.get('driving_actions', []))}
Emotional state: {transcript_data.get('emotional_state', 'unknown')}

## PERCEPTION SYSTEM EGO REASONING
{ego_text}

## TASK
Combine the trucker's verbal account with the perception system's reasoning to produce:
1. A timeline of labeled actions (what the driver is doing and why)
2. Behavioral annotations that enrich the perception model
3. Any discrepancies between what the driver says and what the system observes

Return ONLY valid JSON:
{{
    "action_timeline": [
        {{"time": "early/mid/late", "action": "<action>", "source": "audio/perception/both", "confidence": "high/medium/low", "description": "<detailed description>"}}
    ],
    "behavioral_enrichment": {{
        "driving_style": "<description of driving style from audio context>",
        "intent_signals": ["<signal1>", "<signal2>"],
        "risk_factors_from_audio": ["<factor1>", "<factor2>"],
        "audio_perception_alignment": "<how well audio matches perception, any discrepancies>"
    }},
    "supplemented_reasoning": "<2-3 sentence enriched reasoning combining both sources>"
}}"""

    try:
        response = model.generate_content(
            prompt,
            generation_config=genai.GenerationConfig(temperature=0.3, max_output_tokens=1500),
        )
        text = response.text.strip()
        if "```json" in text:
            text = text.split("```json")[1].split("```")[0]
        elif "```" in text:
            text = text.split("```")[1].split("```")[0]
        return json.loads(text.strip())
    except json.JSONDecodeError:
        return {"supplemented_reasoning": text, "action_timeline": [], "error": "parse_error"}
    except Exception as e:
        print(f"  Gemini error: {e}")
        return {"error": str(e)}


def main():
    if not API_KEY:
        print("ERROR: Set GOOGLE_API_KEY environment variable")
        sys.exit(1)

    genai.configure(api_key=API_KEY)
    model = genai.GenerativeModel("gemini-3-flash-preview")

    base = DATA_DIR / SESSION / "perception"
    results = {}

    for audio_file, clip_id in AUDIO_MAP.items():
        audio_path = base / audio_file
        if not audio_path.exists():
            print(f"SKIP: {audio_path} not found")
            continue

        print(f"\n{'='*60}")
        print(f"Processing {audio_file} → {clip_id}")
        print(f"{'='*60}")

        # Step 1: Transcribe
        print(f"Step 1: Transcribing audio...")
        transcript = transcribe_audio(model, str(audio_path))
        print(f"  Language: {transcript.get('language', '?')}")
        print(f"  Transcript: {transcript.get('english_transcript', '?')[:100]}...")

        # Save transcript
        out_path = base / f"{clip_id}_audio_transcript.json"
        with open(out_path, "w") as f:
            json.dump(transcript, f, indent=2, ensure_ascii=False)
        print(f"  Saved: {out_path}")

        time.sleep(10)

        # Step 2: Load ego reasoning
        ego_path = base / f"{clip_id}_ego_reasoning.json"
        ego_reasoning = []
        if ego_path.exists():
            with open(ego_path) as f:
                ego_reasoning = json.load(f)

        # Step 3: Generate action labels
        print(f"Step 2: Generating action labels + behavioral enrichment...")
        labels = generate_action_labels(model, transcript, clip_id, ego_reasoning)
        print(f"  Actions: {len(labels.get('action_timeline', []))}")
        print(f"  Reasoning: {labels.get('supplemented_reasoning', '?')[:100]}...")

        # Save labels
        label_path = base / f"{clip_id}_audio_labels.json"
        with open(label_path, "w") as f:
            json.dump(labels, f, indent=2, ensure_ascii=False)
        print(f"  Saved: {label_path}")

        results[clip_id] = {
            "audio_file": audio_file,
            "transcript": transcript,
            "labels": labels,
        }

        time.sleep(15)

    # Save combined summary
    summary_path = base / "audio_analysis_summary.json"
    with open(summary_path, "w") as f:
        json.dump(results, f, indent=2, ensure_ascii=False)
    print(f"\nAll done! Summary: {summary_path}")


if __name__ == "__main__":
    main()
