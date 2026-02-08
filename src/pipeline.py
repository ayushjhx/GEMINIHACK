#!/usr/bin/env python3
"""
Delby AI - Complete Processing Pipeline
Orchestrates the end-to-end data processing workflow
"""

import os
import sys
import json
import argparse
from pathlib import Path
from datetime import datetime
import subprocess
import cv2
from typing import List, Dict

from rosbag_extractor import RosBagExtractor
from forensic_indexer import ForensicIndexer, create_search_index
from vector_store import DelbyVectorStore


def log(message: str):
    """Print timestamped log message."""
    timestamp = datetime.now().strftime("%H:%M:%S")
    print(f"[{timestamp}] {message}")


def create_video_clips(
    frames_dir: str,
    output_dir: str,
    fps: float = 15.0,
    clip_duration: int = 30,
    overlap: int = 5
) -> List[Dict]:
    """
    Create video clips from extracted frames.

    Args:
        frames_dir: Directory containing frame images
        output_dir: Directory to save video clips
        fps: Frames per second for output videos
        clip_duration: Duration of each clip in seconds
        overlap: Overlap between consecutive clips in seconds

    Returns:
        List of clip metadata dictionaries
    """
    frames_path = Path(frames_dir)
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)

    # Find all frame files
    frame_files = sorted(frames_path.glob("*.png")) + sorted(frames_path.glob("*.jpg"))

    if not frame_files:
        log("No frame files found")
        return []

    # Read first frame to get dimensions
    first_frame = cv2.imread(str(frame_files[0]))
    if first_frame is None:
        log("Could not read first frame")
        return []

    height, width = first_frame.shape[:2]
    frames_per_clip = int(clip_duration * fps)
    overlap_frames = int(overlap * fps)
    step = frames_per_clip - overlap_frames

    clips_metadata = []
    clip_idx = 0

    i = 0
    while i < len(frame_files):
        end_idx = min(i + frames_per_clip, len(frame_files))
        clip_frames = frame_files[i:end_idx]

        if len(clip_frames) < fps:  # Skip clips shorter than 1 second
            break

        # Create video file
        clip_name = f"clip_{clip_idx:04d}.mp4"
        clip_path = output_path / clip_name

        fourcc = cv2.VideoWriter_fourcc(*'mp4v')
        writer = cv2.VideoWriter(str(clip_path), fourcc, fps, (width, height))

        for frame_file in clip_frames:
            frame = cv2.imread(str(frame_file))
            if frame is not None:
                writer.write(frame)

        writer.release()

        # Calculate timestamps
        start_frame_idx = i
        end_frame_idx = end_idx - 1
        start_time = start_frame_idx / fps
        end_time = end_frame_idx / fps

        metadata = {
            "clip_id": f"clip_{clip_idx:04d}",
            "filename": clip_name,
            "path": str(clip_path),
            "start_frame": start_frame_idx,
            "end_frame": end_frame_idx,
            "frame_count": len(clip_frames),
            "start_time": start_time,
            "end_time": end_time,
            "duration": end_time - start_time,
            "fps": fps,
            "width": width,
            "height": height
        }

        clips_metadata.append(metadata)
        log(f"Created {clip_name} ({len(clip_frames)} frames, {metadata['duration']:.1f}s)")

        clip_idx += 1
        i += step

    # Save metadata
    metadata_path = output_path / "clips_metadata.json"
    with open(metadata_path, 'w') as f:
        json.dump(clips_metadata, f, indent=2)

    return clips_metadata


def run_pipeline(
    bag_dir: str,
    output_dir: str,
    api_key: str,
    camera_topic: str = "/front_camera/image_raw",
    max_frames: int = None,
    max_clips: int = None,
    clip_duration: int = 30,
    fps: float = 15.0,
    skip_extraction: bool = False,
    skip_video_creation: bool = False,
    skip_analysis: bool = False,
    skip_indexing: bool = False
):
    """
    Run the complete Delby AI pipeline.

    Args:
        bag_dir: Path to ROS2 bag directory
        output_dir: Base output directory
        api_key: Google AI API key
        camera_topic: Camera topic to extract
        max_frames: Maximum frames to extract
        max_clips: Maximum clips to analyze
        clip_duration: Duration of each clip in seconds
        fps: Frames per second
        skip_*: Skip specific pipeline stages
    """
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)

    # Define output directories
    frames_dir = output_path / "frames"
    clips_dir = output_path / "clips"
    analysis_dir = output_path / "analysis"
    db_dir = output_path / "chroma_db"

    analysis_dir.mkdir(parents=True, exist_ok=True)

    # Stage 1: Extract frames from ROS2 bag
    if not skip_extraction:
        log("=" * 50)
        log("STAGE 1: Extracting frames from ROS2 bag")
        log("=" * 50)

        extractor = RosBagExtractor(
            bag_path=bag_dir,
            output_dir=str(frames_dir),
            camera_topic=camera_topic
        )

        frame_count = extractor.extract_frames(max_frames=max_frames)
        log(f"Extracted {frame_count} frames")
    else:
        log("Skipping frame extraction")

    # Stage 2: Create video clips
    if not skip_video_creation:
        log("=" * 50)
        log("STAGE 2: Creating video clips")
        log("=" * 50)

        clips_metadata = create_video_clips(
            frames_dir=str(frames_dir),
            output_dir=str(clips_dir),
            fps=fps,
            clip_duration=clip_duration,
            overlap=5
        )
        log(f"Created {len(clips_metadata)} clips")
    else:
        log("Skipping video creation")

    # Stage 3: Analyze clips with Gemini
    if not skip_analysis:
        log("=" * 50)
        log("STAGE 3: Analyzing clips with Gemini")
        log("=" * 50)

        indexer = ForensicIndexer(api_key=api_key)

        metadata_path = clips_dir / "clips_metadata.json"
        analysis_path = analysis_dir / "forensic_analysis.json"

        results = indexer.analyze_all_clips(
            clips_dir=str(clips_dir),
            output_path=str(analysis_path),
            metadata_path=str(metadata_path) if metadata_path.exists() else None,
            max_clips=max_clips
        )

        log(f"Analyzed {len(results)} clips")

        # Create search index
        log("Creating search index...")
        search_index_path = analysis_dir / "search_index.json"
        create_search_index(str(analysis_path), str(search_index_path))
    else:
        log("Skipping analysis")

    # Stage 4: Build vector store
    if not skip_indexing:
        log("=" * 50)
        log("STAGE 4: Building vector store")
        log("=" * 50)

        search_index_path = analysis_dir / "search_index.json"

        if not search_index_path.exists():
            log("Error: Search index not found. Run analysis first.")
            return

        store = DelbyVectorStore(
            persist_dir=str(db_dir),
            api_key=api_key
        )

        store.add_documents(str(search_index_path))

        stats = store.get_stats()
        log(f"Indexed {stats['document_count']} documents")
    else:
        log("Skipping vector indexing")

    log("=" * 50)
    log("PIPELINE COMPLETE")
    log("=" * 50)
    log(f"Output directory: {output_path}")
    log(f"Frames: {frames_dir}")
    log(f"Clips: {clips_dir}")
    log(f"Analysis: {analysis_dir}")
    log(f"Vector DB: {db_dir}")
    log("")
    log("To start the Streamlit app:")
    log(f"  cd {output_path.parent}")
    log(f"  streamlit run src/app.py")


def download_and_extract_data(s3_path: str, local_dir: str, session_limit: int = None):
    """
    Download and extract data from S3.

    Args:
        s3_path: S3 path to data archive
        local_dir: Local directory to extract to
        session_limit: Number of sessions to process (None for all)
    """
    local_path = Path(local_dir)
    local_path.mkdir(parents=True, exist_ok=True)

    archive_path = local_path / "delby.tar.zst"

    # Download from S3
    if not archive_path.exists():
        log(f"Downloading from S3: {s3_path}")
        subprocess.run([
            "aws", "s3", "cp", s3_path, str(archive_path)
        ], check=True)
    else:
        log("Archive already downloaded")

    # Extract
    extracted_dir = local_path / "delby"
    if not extracted_dir.exists():
        log("Extracting archive...")
        subprocess.run([
            "tar", "--use-compress-program=zstd", "-xf",
            str(archive_path), "-C", str(local_path)
        ], check=True)
    else:
        log("Archive already extracted")

    # Find bag directories
    bag_dirs = sorted([
        d for d in extracted_dir.iterdir()
        if d.is_dir() and (d / "metadata.yaml").exists()
    ])

    if session_limit:
        bag_dirs = bag_dirs[:session_limit]

    log(f"Found {len(bag_dirs)} ROS2 bag sessions")

    return bag_dirs


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Delby AI Processing Pipeline",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # Process a single bag session
  python pipeline.py --bag_dir /path/to/bag --output_dir ./output --api_key YOUR_KEY

  # Download from S3 and process (EC2)
  python pipeline.py --s3_path s3://delbydrivedata/delby.tar.zst --output_dir ./output --api_key YOUR_KEY --session_limit 3

  # Resume from analysis stage
  python pipeline.py --bag_dir /path/to/bag --output_dir ./output --api_key YOUR_KEY --skip_extraction --skip_video_creation
        """
    )

    parser.add_argument("--bag_dir", help="Path to ROS2 bag directory")
    parser.add_argument("--s3_path", help="S3 path to download data from")
    parser.add_argument("--output_dir", required=True, help="Output directory")
    parser.add_argument("--api_key", required=True, help="Google AI API key")

    parser.add_argument("--camera_topic", default="/front_camera/image_raw",
                        help="Camera topic to extract")
    parser.add_argument("--max_frames", type=int, help="Maximum frames to extract")
    parser.add_argument("--max_clips", type=int, help="Maximum clips to analyze")
    parser.add_argument("--clip_duration", type=int, default=30,
                        help="Clip duration in seconds")
    parser.add_argument("--fps", type=float, default=15.0,
                        help="Frames per second")
    parser.add_argument("--session_limit", type=int,
                        help="Number of bag sessions to process")

    parser.add_argument("--skip_extraction", action="store_true",
                        help="Skip frame extraction")
    parser.add_argument("--skip_video_creation", action="store_true",
                        help="Skip video creation")
    parser.add_argument("--skip_analysis", action="store_true",
                        help="Skip Gemini analysis")
    parser.add_argument("--skip_indexing", action="store_true",
                        help="Skip vector indexing")

    args = parser.parse_args()

    # Validate arguments
    if not args.bag_dir and not args.s3_path:
        parser.error("Either --bag_dir or --s3_path is required")

    # Download from S3 if specified
    if args.s3_path:
        bag_dirs = download_and_extract_data(
            args.s3_path,
            args.output_dir,
            args.session_limit
        )

        # Process each bag session
        for bag_dir in bag_dirs:
            session_name = bag_dir.name
            session_output = Path(args.output_dir) / "processed" / session_name

            log(f"\nProcessing session: {session_name}")

            run_pipeline(
                bag_dir=str(bag_dir),
                output_dir=str(session_output),
                api_key=args.api_key,
                camera_topic=args.camera_topic,
                max_frames=args.max_frames,
                max_clips=args.max_clips,
                clip_duration=args.clip_duration,
                fps=args.fps,
                skip_extraction=args.skip_extraction,
                skip_video_creation=args.skip_video_creation,
                skip_analysis=args.skip_analysis,
                skip_indexing=args.skip_indexing
            )
    else:
        # Process single bag directory
        run_pipeline(
            bag_dir=args.bag_dir,
            output_dir=args.output_dir,
            api_key=args.api_key,
            camera_topic=args.camera_topic,
            max_frames=args.max_frames,
            max_clips=args.max_clips,
            clip_duration=args.clip_duration,
            fps=args.fps,
            skip_extraction=args.skip_extraction,
            skip_video_creation=args.skip_video_creation,
            skip_analysis=args.skip_analysis,
            skip_indexing=args.skip_indexing
        )
