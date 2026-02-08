"""
DELBY STUDIO - Multi-Sensor Data Extractor
Extracts synchronized camera, LiDAR, IMU, odometry, and GPS data from rosbags.

Usage:
    python src/studio_extractor.py \
        --bag_dir data/raw/delby/rosbag2_2026_01_05-16_34_18 \
        --output_dir data/processed/rosbag2_2026_01_05-16_34_18/studio
"""

import argparse
import json
import math
import os
import struct
import sys
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

from rosbags.rosbag2 import Reader
from rosbags.typesys import Stores, get_typestore


CAMERA_TOPICS = [
    "/front_camera/image_raw",
    "/frontleft_camera/image_raw",
    "/frontright_camera/image_raw",
    "/back_camera/image_raw",
    "/backleft_camera/image_raw",
    "/backright_camera/image_raw",
]

CAMERA_SHORT = {
    "/front_camera/image_raw": "front",
    "/frontleft_camera/image_raw": "front_left",
    "/frontright_camera/image_raw": "front_right",
    "/back_camera/image_raw": "back",
    "/backleft_camera/image_raw": "back_left",
    "/backright_camera/image_raw": "back_right",
}


def extract_studio_data(bag_dir: str, output_dir: str, camera_interval_s: float = 2.0):
    os.makedirs(output_dir, exist_ok=True)
    typestore = get_typestore(Stores.ROS2_HUMBLE)

    with Reader(bag_dir) as reader:
        conn_map = {c.topic: c for c in reader.connections}

        # Determine bag time range
        first_ts = None
        for conn, ts, _ in reader.messages():
            first_ts = ts
            break

        # ===== PASS 1: Extract IMU, Odometry, GPS (fast, small data) =====
        print("=== Extracting IMU data ===")
        imu_data = []
        imu_conn = conn_map.get("/novatel/oem7/imu/data")
        if imu_conn:
            for conn, ts, data in reader.messages(connections=[imu_conn]):
                msg = typestore.deserialize_cdr(data, conn.msgtype)
                t = (ts - first_ts) / 1e9
                imu_data.append({
                    "t": round(t, 4),
                    "ax": round(float(msg.linear_acceleration.x), 4),
                    "ay": round(float(msg.linear_acceleration.y), 4),
                    "az": round(float(msg.linear_acceleration.z), 4),
                    "gx": round(float(msg.angular_velocity.x), 5),
                    "gy": round(float(msg.angular_velocity.y), 5),
                    "gz": round(float(msg.angular_velocity.z), 5),
                })
        # Subsample to ~10 Hz for manageable size
        step = max(1, len(imu_data) // 3300)
        imu_sampled = imu_data[::step]
        with open(os.path.join(output_dir, "imu_data.json"), "w") as f:
            json.dump(imu_sampled, f)
        print(f"  {len(imu_data)} raw → {len(imu_sampled)} sampled IMU readings")

        print("=== Extracting Odometry data ===")
        odom_data = []
        odom_conn = conn_map.get("/novatel/oem7/odom")
        if odom_conn:
            for conn, ts, data in reader.messages(connections=[odom_conn]):
                msg = typestore.deserialize_cdr(data, conn.msgtype)
                t = (ts - first_ts) / 1e9
                vx = float(msg.twist.twist.linear.x)
                vy = float(msg.twist.twist.linear.y)
                speed = math.sqrt(vx ** 2 + vy ** 2) * 3.6
                odom_data.append({
                    "t": round(t, 4),
                    "speed_kmph": round(speed, 2),
                    "vx": round(vx, 3),
                    "vy": round(vy, 3),
                    "px": round(float(msg.pose.pose.position.x), 2),
                    "py": round(float(msg.pose.pose.position.y), 2),
                })
        step = max(1, len(odom_data) // 3300)
        odom_sampled = odom_data[::step]
        with open(os.path.join(output_dir, "odom_data.json"), "w") as f:
            json.dump(odom_sampled, f)
        print(f"  {len(odom_data)} raw → {len(odom_sampled)} sampled odometry readings")

        print("=== Extracting GPS data ===")
        gps_data = []
        gps_conn = conn_map.get("/novatel/oem7/fix")
        if gps_conn:
            for conn, ts, data in reader.messages(connections=[gps_conn]):
                msg = typestore.deserialize_cdr(data, conn.msgtype)
                t = (ts - first_ts) / 1e9
                gps_data.append({
                    "t": round(t, 4),
                    "lat": float(msg.latitude),
                    "lon": float(msg.longitude),
                })
        step = max(1, len(gps_data) // 1650)
        gps_sampled = gps_data[::step]
        with open(os.path.join(output_dir, "gps_data.json"), "w") as f:
            json.dump(gps_sampled, f)
        print(f"  {len(gps_data)} raw → {len(gps_sampled)} sampled GPS readings")

        # ===== PASS 2: Extract LiDAR bird's-eye views =====
        print("=== Extracting LiDAR bird's-eye views ===")
        lidar_dir = os.path.join(output_dir, "lidar")
        os.makedirs(lidar_dir, exist_ok=True)
        lidar_conn = conn_map.get("/rslidar_points")
        lidar_times = []
        lidar_idx = 0

        if lidar_conn:
            # Sample every 5th LiDAR frame (~1 Hz from 5.7 Hz)
            frame_count = 0
            for conn, ts, data in reader.messages(connections=[lidar_conn]):
                frame_count += 1
                if frame_count % 5 != 0:
                    continue
                t = (ts - first_ts) / 1e9
                msg = typestore.deserialize_cdr(data, conn.msgtype)

                # Parse point cloud: extract x, y, z from raw bytes
                point_step = int(msg.point_step)
                n_points = int(msg.width) * int(msg.height)
                raw = bytes(msg.data)

                if len(raw) < n_points * point_step:
                    continue

                # Extract x, y, z as float32
                points = np.frombuffer(raw[:n_points * point_step],
                                       dtype=np.uint8).reshape(n_points, point_step)
                x = np.frombuffer(points[:, 0:4].tobytes(), dtype=np.float32)
                y = np.frombuffer(points[:, 4:8].tobytes(), dtype=np.float32)
                z = np.frombuffer(points[:, 8:12].tobytes(), dtype=np.float32)

                # Filter valid points
                valid = np.isfinite(x) & np.isfinite(y) & np.isfinite(z)
                valid &= (np.abs(x) < 80) & (np.abs(y) < 80) & (np.abs(z) < 10)
                x, y, z = x[valid], y[valid], z[valid]

                if len(x) < 100:
                    continue

                # Render bird's-eye view (400x400, 0.4m per pixel, range ±80m)
                bev = np.zeros((400, 400, 3), dtype=np.uint8)
                bev[:] = (15, 15, 20)  # Dark background

                # Map x,y to pixel coords (x=forward, y=left)
                px = (200 + (y / 0.4)).astype(np.int32)  # lateral → horizontal
                py = (400 - (x / 0.4)).astype(np.int32)  # forward → vertical (from bottom)

                in_bounds = (px >= 0) & (px < 400) & (py >= 0) & (py < 400)
                px, py, z_valid = px[in_bounds], py[in_bounds], z[in_bounds]

                # Color by height: blue (low) → cyan → green → yellow → red (high)
                z_norm = np.clip((z_valid + 2) / 5, 0, 1)  # Normalize -2m to +3m
                r = (z_norm * 255).astype(np.uint8)
                g = ((1 - np.abs(z_norm - 0.5) * 2) * 255).astype(np.uint8)
                b = ((1 - z_norm) * 255).astype(np.uint8)

                for i in range(len(px)):
                    bev[py[i], px[i]] = (int(b[i]), int(g[i]), int(r[i]))

                # Draw ego vehicle marker at center-bottom
                cv2.circle(bev, (200, 380), 5, (0, 255, 128), -1)
                cv2.putText(bev, "EGO", (185, 397), cv2.FONT_HERSHEY_SIMPLEX,
                            0.35, (0, 255, 128), 1)

                # Save
                path = os.path.join(lidar_dir, f"bev_{lidar_idx:04d}.jpg")
                cv2.imwrite(path, bev, [cv2.IMWRITE_JPEG_QUALITY, 85])
                lidar_times.append({"idx": lidar_idx, "t": round(t, 4)})
                lidar_idx += 1

        with open(os.path.join(output_dir, "lidar_index.json"), "w") as f:
            json.dump(lidar_times, f)
        print(f"  {lidar_idx} bird's-eye view images saved")

        # ===== PASS 3: Extract multi-camera frames =====
        print("=== Extracting multi-camera frames ===")
        cam_dirs = {}
        for topic in CAMERA_TOPICS:
            short = CAMERA_SHORT[topic]
            d = os.path.join(output_dir, "cameras", short)
            os.makedirs(d, exist_ok=True)
            cam_dirs[topic] = d

        camera_index = {}  # {topic_short: [{idx, t}, ...]}
        for topic in CAMERA_TOPICS:
            short = CAMERA_SHORT[topic]
            camera_index[short] = []

        for topic in CAMERA_TOPICS:
            cam_conn = conn_map.get(topic)
            if not cam_conn:
                print(f"  WARNING: {topic} not found in bag")
                continue

            short = CAMERA_SHORT[topic]
            idx = 0
            last_saved_t = -camera_interval_s
            frame_count = 0

            for conn, ts, data in reader.messages(connections=[cam_conn]):
                t = (ts - first_ts) / 1e9
                frame_count += 1

                if t - last_saved_t < camera_interval_s:
                    continue

                msg = typestore.deserialize_cdr(data, conn.msgtype)
                h, w = int(msg.height), int(msg.width)
                encoding = msg.encoding

                raw = bytes(msg.data)
                if len(raw) < h * w * 3:
                    continue

                img = np.frombuffer(raw, dtype=np.uint8).reshape(h, w, 3)
                if encoding == "rgb8":
                    img = cv2.cvtColor(img, cv2.COLOR_RGB2BGR)

                # Resize to 640x360 for storage efficiency
                img_small = cv2.resize(img, (640, 360))
                path = os.path.join(cam_dirs[topic], f"frame_{idx:04d}.jpg")
                cv2.imwrite(path, img_small, [cv2.IMWRITE_JPEG_QUALITY, 80])

                camera_index[short].append({"idx": idx, "t": round(t, 4)})
                idx += 1
                last_saved_t = t

            print(f"  {short}: {idx} frames extracted (from {frame_count} total)")

        with open(os.path.join(output_dir, "camera_index.json"), "w") as f:
            json.dump(camera_index, f)

        # ===== Build sync index =====
        print("=== Building sync index ===")
        # Use front camera timestamps as the master timeline
        master = camera_index.get("front", [])
        if not master:
            master = next(iter(camera_index.values()))

        sync = []
        for entry in master:
            t = entry["t"]
            point = {"t": t, "cameras": {}}

            # Find nearest camera frame for each camera
            for short, frames in camera_index.items():
                if not frames:
                    continue
                nearest = min(frames, key=lambda f: abs(f["t"] - t))
                if abs(nearest["t"] - t) < camera_interval_s:
                    point["cameras"][short] = nearest["idx"]

            # Find nearest LiDAR
            if lidar_times:
                nearest_l = min(lidar_times, key=lambda f: abs(f["t"] - t))
                if abs(nearest_l["t"] - t) < 3.0:
                    point["lidar_idx"] = nearest_l["idx"]

            sync.append(point)

        with open(os.path.join(output_dir, "sync_index.json"), "w") as f:
            json.dump(sync, f, indent=1)
        print(f"  {len(sync)} synchronized time steps")

    # Summary
    print("\n" + "=" * 50)
    print("STUDIO EXTRACTION COMPLETE")
    print("=" * 50)
    print(f"Output: {output_dir}")
    print(f"Camera frames: {sum(len(v) for v in camera_index.values())} across {len(camera_index)} cameras")
    print(f"LiDAR BEV frames: {lidar_idx}")
    print(f"IMU samples: {len(imu_sampled)}")
    print(f"Odometry samples: {len(odom_sampled)}")
    print(f"GPS samples: {len(gps_sampled)}")
    print(f"Sync time steps: {len(sync)}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Delby Studio - Multi-Sensor Extractor")
    parser.add_argument("--bag_dir", required=True)
    parser.add_argument("--output_dir", required=True)
    parser.add_argument("--camera_interval", type=float, default=2.0,
                        help="Seconds between camera frame captures")
    args = parser.parse_args()
    extract_studio_data(args.bag_dir, args.output_dir, args.camera_interval)
