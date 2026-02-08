"""
Sensor Data Extractor for Delby Cortex
Extracts IMU, LiDAR, and Odometry data from ROS2 bag files.
Computes IMU-compensated velocities and LiDAR depth for objects.

Topics:
  - /novatel/oem7/imu/data (sensor_msgs/msg/Imu) — 19k msgs
  - /novatel/oem7/odom (nav_msgs/msg/Odometry) — 19k msgs
  - /rslidar_points (sensor_msgs/msg/PointCloud2) — 1.9k msgs
"""

import os
import json
import struct
import math
import numpy as np
from pathlib import Path
from typing import Dict, List, Tuple, Optional, Any
from dataclasses import dataclass, asdict
from collections import defaultdict

from rosbags.rosbag2 import Reader
from rosbags.typesys import Stores, get_typestore


# ── Data Classes ──────────────────────────────────────────────

@dataclass
class IMUReading:
    timestamp: float  # seconds
    linear_acceleration: Tuple[float, float, float]  # x, y, z (m/s^2)
    angular_velocity: Tuple[float, float, float]  # x, y, z (rad/s)
    orientation: Tuple[float, float, float, float]  # quaternion (x,y,z,w)


@dataclass
class OdometryReading:
    timestamp: float
    position: Tuple[float, float, float]  # x, y, z (meters)
    orientation: Tuple[float, float, float, float]  # quaternion
    linear_velocity: Tuple[float, float, float]  # m/s
    angular_velocity: Tuple[float, float, float]  # rad/s


@dataclass
class LiDARFrame:
    timestamp: float
    num_points: int
    min_forward_distance: float  # meters, forward cone
    mean_forward_distance: float
    nearest_object_distance: float  # closest point overall
    forward_cone_points: int  # number of points in forward cone
    depth_histogram: Dict[str, int]  # distance band counts


# ── Sensor Extractor ─────────────────────────────────────────

class SensorExtractor:
    """Extract IMU, Odometry, and LiDAR data from ROS2 bags."""

    IMU_TOPIC = '/novatel/oem7/imu/data'
    ODOM_TOPIC = '/novatel/oem7/odom'
    LIDAR_TOPIC = '/rslidar_points'

    def __init__(self, bag_path: str):
        self.bag_path = Path(bag_path)
        self.typestore = get_typestore(Stores.ROS2_HUMBLE)

    def list_topics(self) -> Dict[str, int]:
        """List all topics and message counts in the bag."""
        topics = {}
        with Reader(self.bag_path) as reader:
            for conn in reader.connections:
                topics[conn.topic] = {
                    'msgtype': conn.msgtype,
                    'count': conn.msgcount if hasattr(conn, 'msgcount') else 0,
                }
        return topics

    # ── IMU Extraction ─────────────────────────────────────

    def extract_imu(
        self,
        time_range: Optional[Tuple[float, float]] = None,
        max_messages: Optional[int] = None,
    ) -> List[IMUReading]:
        """
        Extract IMU data from the bag.

        Args:
            time_range: (start_sec, end_sec) relative to bag start. None = all.
            max_messages: Cap on number of messages.

        Returns:
            List of IMUReading sorted by timestamp.
        """
        readings: List[IMUReading] = []
        bag_start_ns = None

        with Reader(self.bag_path) as reader:
            connections = [c for c in reader.connections if c.topic == self.IMU_TOPIC]
            if not connections:
                # Try partial match
                connections = [c for c in reader.connections
                               if 'imu' in c.topic.lower()]
            if not connections:
                print(f"IMU topic not found. Available: "
                      f"{[c.topic for c in reader.connections]}")
                return readings

            print(f"Extracting IMU from: {connections[0].topic} "
                  f"({connections[0].msgtype})")

            for connection, timestamp, rawdata in reader.messages(connections=connections):
                if bag_start_ns is None:
                    bag_start_ns = timestamp

                t_sec = (timestamp - bag_start_ns) / 1e9

                if time_range:
                    if t_sec < time_range[0]:
                        continue
                    if t_sec > time_range[1]:
                        break

                msg = self.typestore.deserialize_cdr(rawdata, connection.msgtype)

                readings.append(IMUReading(
                    timestamp=round(t_sec, 6),
                    linear_acceleration=(
                        float(msg.linear_acceleration.x),
                        float(msg.linear_acceleration.y),
                        float(msg.linear_acceleration.z),
                    ),
                    angular_velocity=(
                        float(msg.angular_velocity.x),
                        float(msg.angular_velocity.y),
                        float(msg.angular_velocity.z),
                    ),
                    orientation=(
                        float(msg.orientation.x),
                        float(msg.orientation.y),
                        float(msg.orientation.z),
                        float(msg.orientation.w),
                    ),
                ))

                if max_messages and len(readings) >= max_messages:
                    break

        print(f"  Extracted {len(readings)} IMU readings")
        return readings

    # ── Odometry Extraction ────────────────────────────────

    def extract_odometry(
        self,
        time_range: Optional[Tuple[float, float]] = None,
        max_messages: Optional[int] = None,
    ) -> List[OdometryReading]:
        """Extract odometry (ego velocity) data."""
        readings: List[OdometryReading] = []
        bag_start_ns = None

        with Reader(self.bag_path) as reader:
            connections = [c for c in reader.connections if c.topic == self.ODOM_TOPIC]
            if not connections:
                connections = [c for c in reader.connections
                               if 'odom' in c.topic.lower()]
            if not connections:
                print(f"Odometry topic not found.")
                return readings

            print(f"Extracting odometry from: {connections[0].topic}")

            for connection, timestamp, rawdata in reader.messages(connections=connections):
                if bag_start_ns is None:
                    bag_start_ns = timestamp

                t_sec = (timestamp - bag_start_ns) / 1e9

                if time_range:
                    if t_sec < time_range[0]:
                        continue
                    if t_sec > time_range[1]:
                        break

                msg = self.typestore.deserialize_cdr(rawdata, connection.msgtype)

                readings.append(OdometryReading(
                    timestamp=round(t_sec, 6),
                    position=(
                        float(msg.pose.pose.position.x),
                        float(msg.pose.pose.position.y),
                        float(msg.pose.pose.position.z),
                    ),
                    orientation=(
                        float(msg.pose.pose.orientation.x),
                        float(msg.pose.pose.orientation.y),
                        float(msg.pose.pose.orientation.z),
                        float(msg.pose.pose.orientation.w),
                    ),
                    linear_velocity=(
                        float(msg.twist.twist.linear.x),
                        float(msg.twist.twist.linear.y),
                        float(msg.twist.twist.linear.z),
                    ),
                    angular_velocity=(
                        float(msg.twist.twist.angular.x),
                        float(msg.twist.twist.angular.y),
                        float(msg.twist.twist.angular.z),
                    ),
                ))

                if max_messages and len(readings) >= max_messages:
                    break

        print(f"  Extracted {len(readings)} odometry readings")
        return readings

    # ── LiDAR Extraction ───────────────────────────────────

    def extract_lidar(
        self,
        time_range: Optional[Tuple[float, float]] = None,
        max_messages: Optional[int] = None,
        forward_cone_angle: float = 30.0,
    ) -> List[LiDARFrame]:
        """
        Extract LiDAR point cloud summaries (one frame at a time for memory).

        Args:
            time_range: (start_sec, end_sec) relative to bag start.
            max_messages: Cap.
            forward_cone_angle: Half-angle of forward cone in degrees.

        Returns:
            List of LiDARFrame summaries.
        """
        lidar_frames: List[LiDARFrame] = []
        bag_start_ns = None
        cone_rad = math.radians(forward_cone_angle)

        with Reader(self.bag_path) as reader:
            connections = [c for c in reader.connections if c.topic == self.LIDAR_TOPIC]
            if not connections:
                connections = [c for c in reader.connections
                               if 'lidar' in c.topic.lower() or 'point' in c.topic.lower()]
            if not connections:
                print(f"LiDAR topic not found.")
                return lidar_frames

            print(f"Extracting LiDAR from: {connections[0].topic} "
                  f"({connections[0].msgtype})")

            for connection, timestamp, rawdata in reader.messages(connections=connections):
                if bag_start_ns is None:
                    bag_start_ns = timestamp

                t_sec = (timestamp - bag_start_ns) / 1e9

                if time_range:
                    if t_sec < time_range[0]:
                        continue
                    if t_sec > time_range[1]:
                        break

                msg = self.typestore.deserialize_cdr(rawdata, connection.msgtype)

                # Parse PointCloud2 into numpy
                points = self._parse_pointcloud2(msg)
                if points is None or len(points) == 0:
                    continue

                x = points[:, 0]
                y = points[:, 1]
                z = points[:, 2]

                # Distances
                dists = np.sqrt(x**2 + y**2 + z**2)

                # Forward cone: points roughly ahead (positive x, within cone angle)
                angles = np.abs(np.arctan2(y, x))
                forward_mask = (x > 0.5) & (angles < cone_rad)
                forward_dists = dists[forward_mask]

                # Depth histogram (bands: 0-5, 5-10, 10-20, 20-50, 50+)
                hist = {
                    "0-5m": int(np.sum((dists >= 0) & (dists < 5))),
                    "5-10m": int(np.sum((dists >= 5) & (dists < 10))),
                    "10-20m": int(np.sum((dists >= 10) & (dists < 20))),
                    "20-50m": int(np.sum((dists >= 20) & (dists < 50))),
                    "50m+": int(np.sum(dists >= 50)),
                }

                lidar_frames.append(LiDARFrame(
                    timestamp=round(t_sec, 6),
                    num_points=len(points),
                    min_forward_distance=round(float(np.min(forward_dists)), 2) if len(forward_dists) > 0 else 999.0,
                    mean_forward_distance=round(float(np.mean(forward_dists)), 2) if len(forward_dists) > 0 else 999.0,
                    nearest_object_distance=round(float(np.min(dists[dists > 0.3])), 2) if np.any(dists > 0.3) else 999.0,
                    forward_cone_points=int(np.sum(forward_mask)),
                    depth_histogram=hist,
                ))

                if max_messages and len(lidar_frames) >= max_messages:
                    break

        print(f"  Extracted {len(lidar_frames)} LiDAR frames")
        return lidar_frames

    def _parse_pointcloud2(self, msg) -> Optional[np.ndarray]:
        """Parse PointCloud2 message into Nx4 numpy array (x,y,z,intensity)."""
        try:
            # Get field offsets
            fields = {f.name: (f.offset, f.datatype) for f in msg.fields}

            if 'x' not in fields or 'y' not in fields or 'z' not in fields:
                return None

            point_step = msg.point_step
            data = np.frombuffer(msg.data, dtype=np.uint8)

            n_points = msg.width * msg.height
            if n_points == 0 or len(data) < point_step:
                return None

            # Extract x, y, z as float32
            x_off = fields['x'][0]
            y_off = fields['y'][0]
            z_off = fields['z'][0]

            points = np.zeros((n_points, 4), dtype=np.float32)

            for i in range(n_points):
                base = i * point_step
                if base + z_off + 4 > len(data):
                    break
                points[i, 0] = struct.unpack_from('f', data, base + x_off)[0]
                points[i, 1] = struct.unpack_from('f', data, base + y_off)[0]
                points[i, 2] = struct.unpack_from('f', data, base + z_off)[0]

                if 'intensity' in fields:
                    i_off = fields['intensity'][0]
                    if base + i_off + 4 <= len(data):
                        points[i, 3] = struct.unpack_from('f', data, base + i_off)[0]

            # Remove NaN / inf points
            valid = np.isfinite(points[:, 0]) & np.isfinite(points[:, 1]) & np.isfinite(points[:, 2])
            return points[valid]

        except Exception as e:
            print(f"  Error parsing PointCloud2: {e}")
            return None

    # ── IMU-Compensated Velocity ───────────────────────────

    def compute_imu_compensated_velocities(
        self,
        optical_flow_velocities: List[Dict],
        imu_readings: List[IMUReading],
        odom_readings: List[OdometryReading],
    ) -> List[Dict]:
        """
        Compensate optical-flow velocities using IMU data.

        The ego vehicle's yaw rate induces apparent optical flow on static objects.
        Subtracting this ego-induced component gives true object-relative velocity.

        Args:
            optical_flow_velocities: List of dicts with 'timestamp', 'velocity_kmph',
                                     'bbox', 'class', etc.
            imu_readings: IMU data for ego yaw rate.
            odom_readings: Odometry data for ego speed reference.

        Returns:
            Updated velocity dicts with 'compensated_velocity_kmph' and
            'ego_velocity_kmph' fields added.
        """
        if not imu_readings or not odom_readings:
            print("  No IMU/odometry data — returning uncompensated velocities")
            for v in optical_flow_velocities:
                v['compensated_velocity_kmph'] = v.get('velocity_kmph', 0)
                v['ego_velocity_kmph'] = 0
                v['compensation_method'] = 'none'
            return optical_flow_velocities

        # Build lookup arrays
        imu_times = np.array([r.timestamp for r in imu_readings])
        imu_yaw_rates = np.array([r.angular_velocity[2] for r in imu_readings])

        odom_times = np.array([r.timestamp for r in odom_readings])
        odom_speeds = np.array([
            math.sqrt(r.linear_velocity[0]**2 + r.linear_velocity[1]**2)
            for r in odom_readings
        ])

        for v in optical_flow_velocities:
            t = v.get('timestamp', 0)

            # Nearest IMU reading
            imu_idx = np.argmin(np.abs(imu_times - t))
            yaw_rate = abs(imu_yaw_rates[imu_idx])  # rad/s

            # Nearest odometry reading
            odom_idx = np.argmin(np.abs(odom_times - t))
            ego_speed_ms = odom_speeds[odom_idx]
            ego_speed_kmph = ego_speed_ms * 3.6

            # Ego-induced optical flow contribution (approximate):
            # In the image plane, a yaw rate of omega causes apparent pixel velocity
            # proportional to omega * focal_length. We approximate this as a velocity
            # offset that scales with the ego's speed and yaw rate.
            # For small yaw rates, the apparent velocity in km/h is approximately:
            #   ego_apparent = ego_speed * sin(yaw_rate * dt) ≈ ego_speed * yaw_rate * dt
            # Since optical flow is computed over frame_interval ≈ 0.2s:
            frame_dt = 0.2  # sample_rate=3 at 15fps
            ego_flow_component = ego_speed_kmph * yaw_rate * frame_dt

            # Also, forward ego motion causes radial expansion flow.
            # Objects near image center have lower flow; edges have higher.
            # Approximate: subtract ego speed scaled by position factor.
            bbox = v.get('bbox', [0, 0, 0, 0])
            if bbox[2] > bbox[0]:
                cx = (bbox[0] + bbox[2]) / 2
                # Assume 1920 width frame; center = 960
                off_center = abs(cx - 960) / 960  # 0 = center, 1 = edge
                ego_radial_component = ego_speed_kmph * off_center * 0.3
            else:
                ego_radial_component = 0

            raw_vel = v.get('velocity_kmph', 0)
            compensation = ego_flow_component + ego_radial_component
            compensated = max(0, raw_vel - compensation)

            v['compensated_velocity_kmph'] = round(compensated, 1)
            v['ego_velocity_kmph'] = round(ego_speed_kmph, 1)
            v['ego_yaw_rate'] = round(float(yaw_rate), 4)
            v['compensation_applied'] = round(compensation, 1)
            v['compensation_method'] = 'imu_odom'

        return optical_flow_velocities

    # ── LiDAR Depth for Objects ────────────────────────────

    def compute_lidar_depths_for_objects(
        self,
        frame_detections: List[Dict],
        lidar_frames: List[LiDARFrame],
        frame_timestamp: float,
    ) -> List[Dict]:
        """
        Add LiDAR distance to each detected object.

        Without camera-LiDAR calibration, we use aggregate forward distance
        and estimate per-object distance from relative vertical position
        in the image (lower = closer).

        Args:
            frame_detections: List of detection dicts with 'bbox'.
            lidar_frames: LiDAR frame summaries.
            frame_timestamp: Timestamp of the camera frame.

        Returns:
            Updated detections with 'lidar_distance_m' field.
        """
        if not lidar_frames:
            for d in frame_detections:
                d['lidar_distance_m'] = None
            return frame_detections

        # Find nearest LiDAR frame
        lidar_times = np.array([f.timestamp for f in lidar_frames])
        idx = np.argmin(np.abs(lidar_times - frame_timestamp))
        lf = lidar_frames[idx]

        # Use forward cone distance as reference
        ref_dist = lf.mean_forward_distance
        min_dist = lf.min_forward_distance

        for d in frame_detections:
            bbox = d.get('bbox', [0, 0, 0, 0])
            # Estimate depth from vertical position (higher bbox bottom = closer)
            # Assume image height = 1080; objects at bottom ≈ min_dist,
            # objects at top ≈ ref_dist
            y_bottom = bbox[3]
            image_h = 1080.0
            # Normalized: 0 = top (far), 1 = bottom (close)
            depth_ratio = y_bottom / image_h
            # Map to distance: close objects at bottom, far at top
            # depth_ratio=1 → min_dist, depth_ratio=0 → ref_dist
            estimated_dist = ref_dist - (ref_dist - min_dist) * depth_ratio
            estimated_dist = max(min_dist * 0.5, estimated_dist)

            d['lidar_distance_m'] = round(float(estimated_dist), 1)
            d['lidar_ref_forward_m'] = round(float(ref_dist), 1)
            d['lidar_min_forward_m'] = round(float(min_dist), 1)

        return frame_detections

    # ── Full Extraction Pipeline ───────────────────────────

    def extract_all(
        self,
        time_range: Optional[Tuple[float, float]] = None,
        output_path: Optional[str] = None,
    ) -> Dict[str, Any]:
        """
        Extract all sensor data and save to JSON.

        Args:
            time_range: (start_sec, end_sec) for clip_0002 (50-80s).
            output_path: Where to save JSON output.
        """
        print(f"Extracting sensor data from: {self.bag_path}")

        # Extract raw sensor data
        imu_data = self.extract_imu(time_range=time_range)
        odom_data = self.extract_odometry(time_range=time_range)
        lidar_data = self.extract_lidar(time_range=time_range)

        # Compute ego velocity statistics
        if odom_data:
            speeds = [math.sqrt(o.linear_velocity[0]**2 + o.linear_velocity[1]**2) * 3.6
                      for o in odom_data]
            ego_stats = {
                "min_speed_kmph": round(min(speeds), 1),
                "max_speed_kmph": round(max(speeds), 1),
                "avg_speed_kmph": round(float(np.mean(speeds)), 1),
                "samples": len(speeds),
            }
        else:
            ego_stats = {"min_speed_kmph": 0, "max_speed_kmph": 0,
                         "avg_speed_kmph": 0, "samples": 0}

        # Compute IMU statistics
        if imu_data:
            yaw_rates = [abs(r.angular_velocity[2]) for r in imu_data]
            accel_x = [r.linear_acceleration[0] for r in imu_data]
            imu_stats = {
                "avg_yaw_rate_rads": round(float(np.mean(yaw_rates)), 4),
                "max_yaw_rate_rads": round(float(max(yaw_rates)), 4),
                "avg_longitudinal_accel_ms2": round(float(np.mean(accel_x)), 2),
                "max_longitudinal_accel_ms2": round(float(max(np.abs(accel_x))), 2),
                "samples": len(imu_data),
            }
        else:
            imu_stats = {"avg_yaw_rate_rads": 0, "max_yaw_rate_rads": 0,
                         "avg_longitudinal_accel_ms2": 0,
                         "max_longitudinal_accel_ms2": 0, "samples": 0}

        # Compute LiDAR statistics
        if lidar_data:
            fwd_dists = [f.min_forward_distance for f in lidar_data if f.min_forward_distance < 900]
            lidar_stats = {
                "avg_forward_distance_m": round(float(np.mean(fwd_dists)), 1) if fwd_dists else 0,
                "min_forward_distance_m": round(float(min(fwd_dists)), 1) if fwd_dists else 0,
                "frames": len(lidar_data),
            }
        else:
            lidar_stats = {"avg_forward_distance_m": 0, "min_forward_distance_m": 0,
                           "frames": 0}

        result = {
            "bag_path": str(self.bag_path),
            "time_range": list(time_range) if time_range else None,
            "ego_velocity": ego_stats,
            "imu_statistics": imu_stats,
            "lidar_statistics": lidar_stats,
            "imu_readings": [asdict(r) for r in imu_data[:500]],  # cap for JSON size
            "odometry_readings": [asdict(r) for r in odom_data[:500]],
            "lidar_frames": [asdict(f) for f in lidar_data],
        }

        if output_path:
            os.makedirs(os.path.dirname(output_path) or '.', exist_ok=True)
            with open(output_path, 'w') as f:
                json.dump(result, f, indent=2)
            print(f"  Saved sensor data to: {output_path}")

        return result


# ── CLI ──────────────────────────────────────────────────────

if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Extract sensor data from ROS2 bags")
    parser.add_argument("--bag_path", required=True, help="Path to ROS2 bag directory")
    parser.add_argument("--output", required=True, help="Output JSON path")
    parser.add_argument("--start", type=float, default=None, help="Start time (seconds)")
    parser.add_argument("--end", type=float, default=None, help="End time (seconds)")

    args = parser.parse_args()

    time_range = None
    if args.start is not None and args.end is not None:
        time_range = (args.start, args.end)

    extractor = SensorExtractor(args.bag_path)
    extractor.extract_all(time_range=time_range, output_path=args.output)
