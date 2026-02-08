"""
ROS2 Bag Frame Extractor for Delby AI
Extracts camera frames from ROS2 bag files (.db3)
Compatible with rosbags >= 0.10
"""

import os
import cv2
import numpy as np
from pathlib import Path
from typing import Generator, Tuple

# Using rosbags library for ROS2 bag parsing
from rosbags.rosbag2 import Reader
from rosbags.typesys import Stores, get_typestore


class RosBagExtractor:
    """Extract camera frames from ROS2 bag files."""

    # Camera topics from Delby dataset
    CAMERA_TOPICS = [
        '/front_camera/image_raw',
        '/back_camera/image_raw',
        '/left_camera/image_raw',
        '/right_camera/image_raw',
        '/front_left_camera/image_raw',
        '/front_right_camera/image_raw',
        '/backleft_camera/image_raw',
        '/backright_camera/image_raw'
    ]

    def __init__(self, bag_path: str, output_dir: str, camera_topic: str = '/front_camera/image_raw'):
        """
        Initialize the extractor.

        Args:
            bag_path: Path to the ROS2 bag directory
            output_dir: Directory to save extracted frames
            camera_topic: Camera topic to extract (default: front camera)
        """
        self.bag_path = Path(bag_path)
        self.output_dir = Path(output_dir)
        self.camera_topic = camera_topic
        self.output_dir.mkdir(parents=True, exist_ok=True)

        # Create typestore for deserialization
        self.typestore = get_typestore(Stores.ROS2_HUMBLE)

    def extract_frames(self, max_frames: int = None) -> int:
        """
        Extract frames from the bag file.

        Args:
            max_frames: Maximum number of frames to extract (None for all)

        Returns:
            Number of frames extracted
        """
        frame_count = 0

        with Reader(self.bag_path) as reader:
            # Find the connection for our camera topic
            connections = [c for c in reader.connections if c.topic == self.camera_topic]

            if not connections:
                print(f"Topic {self.camera_topic} not found in bag.")
                print(f"Available topics: {[c.topic for c in reader.connections]}")

                # Try to find any camera topic
                camera_connections = [c for c in reader.connections if 'camera' in c.topic.lower()]
                if camera_connections:
                    print(f"Found camera topics: {[c.topic for c in camera_connections]}")
                    connections = [camera_connections[0]]
                    print(f"Using: {connections[0].topic}")
                else:
                    return 0

            conn = connections[0]
            print(f"Extracting from topic: {conn.topic}")
            print(f"Message type: {conn.msgtype}")

            for connection, timestamp, rawdata in reader.messages(connections=connections):
                if max_frames and frame_count >= max_frames:
                    break

                # Deserialize the image message using typestore
                msg = self.typestore.deserialize_cdr(rawdata, connection.msgtype)

                # Convert to numpy array
                frame = self._msg_to_cv2(msg)

                if frame is not None:
                    # Save frame
                    frame_path = self.output_dir / f"frame_{frame_count:06d}.jpg"
                    cv2.imwrite(str(frame_path), frame)
                    frame_count += 1

                    if frame_count % 100 == 0:
                        print(f"Extracted {frame_count} frames...")

        print(f"Total frames extracted: {frame_count}")
        return frame_count

    def _msg_to_cv2(self, msg) -> np.ndarray:
        """Convert ROS Image message to OpenCV format."""
        try:
            # Get image dimensions
            height = msg.height
            width = msg.width
            encoding = msg.encoding

            # Convert based on encoding
            if encoding in ['rgb8', 'bgr8']:
                img = np.frombuffer(msg.data, dtype=np.uint8).reshape(height, width, 3)
                if encoding == 'rgb8':
                    img = cv2.cvtColor(img, cv2.COLOR_RGB2BGR)
            elif encoding == 'mono8':
                img = np.frombuffer(msg.data, dtype=np.uint8).reshape(height, width)
            elif encoding in ['bayer_rggb8', 'bayer_gbrg8', 'bayer_grbg8', 'bayer_bggr8']:
                img = np.frombuffer(msg.data, dtype=np.uint8).reshape(height, width)
                # Convert Bayer to BGR
                if encoding == 'bayer_rggb8':
                    img = cv2.cvtColor(img, cv2.COLOR_BAYER_RG2BGR)
                elif encoding == 'bayer_gbrg8':
                    img = cv2.cvtColor(img, cv2.COLOR_BAYER_GB2BGR)
                elif encoding == 'bayer_grbg8':
                    img = cv2.cvtColor(img, cv2.COLOR_BAYER_GR2BGR)
                elif encoding == 'bayer_bggr8':
                    img = cv2.cvtColor(img, cv2.COLOR_BAYER_BG2BGR)
            else:
                # Try raw conversion
                data = np.array(msg.data, dtype=np.uint8)
                channels = len(data) // (height * width)
                if channels == 3:
                    img = data.reshape(height, width, 3)
                elif channels == 4:
                    img = data.reshape(height, width, 4)
                    img = cv2.cvtColor(img, cv2.COLOR_RGBA2BGR)
                else:
                    img = data.reshape(height, width)

            return img
        except Exception as e:
            print(f"Error converting image: {e}")
            return None

    def get_frame_iterator(self) -> Generator[Tuple[int, np.ndarray, float], None, None]:
        """
        Iterate over frames without saving to disk.

        Yields:
            Tuple of (frame_index, frame_array, timestamp_seconds)
        """
        with Reader(self.bag_path) as reader:
            connections = [c for c in reader.connections if c.topic == self.camera_topic]

            if not connections:
                # Try any camera topic
                connections = [c for c in reader.connections if 'camera' in c.topic.lower()][:1]
                if not connections:
                    return

            frame_idx = 0
            for connection, timestamp, rawdata in reader.messages(connections=connections):
                msg = self.typestore.deserialize_cdr(rawdata, connection.msgtype)
                frame = self._msg_to_cv2(msg)

                if frame is not None:
                    # Convert nanoseconds to seconds
                    timestamp_sec = timestamp / 1e9
                    yield frame_idx, frame, timestamp_sec
                    frame_idx += 1


def extract_all_sessions(data_dir: str, output_base: str, max_frames_per_session: int = 1000):
    """
    Extract frames from all ROS2 bag sessions.

    Args:
        data_dir: Directory containing bag session folders
        output_base: Base output directory
        max_frames_per_session: Max frames to extract per session
    """
    data_path = Path(data_dir)
    output_path = Path(output_base)

    # Find all bag directories
    bag_dirs = [d for d in data_path.iterdir() if d.is_dir() and (d / 'metadata.yaml').exists()]

    print(f"Found {len(bag_dirs)} bag sessions")

    for bag_dir in sorted(bag_dirs):
        session_name = bag_dir.name
        session_output = output_path / session_name

        print(f"\nProcessing session: {session_name}")

        extractor = RosBagExtractor(
            bag_path=str(bag_dir),
            output_dir=str(session_output)
        )

        extractor.extract_frames(max_frames=max_frames_per_session)


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Extract frames from ROS2 bags")
    parser.add_argument("--bag_path", required=True, help="Path to ROS2 bag directory")
    parser.add_argument("--output_dir", required=True, help="Output directory for frames")
    parser.add_argument("--topic", default="/front_camera/image_raw", help="Camera topic")
    parser.add_argument("--max_frames", type=int, default=None, help="Max frames to extract")

    args = parser.parse_args()

    extractor = RosBagExtractor(
        bag_path=args.bag_path,
        output_dir=args.output_dir,
        camera_topic=args.topic
    )

    extractor.extract_frames(max_frames=args.max_frames)
