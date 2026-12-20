import argparse
import csv
from collections import deque
from pathlib import Path

import cv2
import numpy as np
from ultralytics import YOLO


def estimate_speed(tracks, vehicle_id, frame_number, x, y, fps):
    interval = max(1, round(fps / 2))

    if vehicle_id not in tracks or tracks[vehicle_id]["frame"] != frame_number - 1:
        tracks[vehicle_id] = {"positions": deque(maxlen=interval + 1), "speeds": deque(maxlen=interval)}

    track = tracks[vehicle_id]
    track["frame"] = frame_number
    positions = track["positions"]
    speeds = track["speeds"]
    positions.append((x, y))
    if len(positions) <= interval:
        return None

    old_x, old_y = positions[0]
    distance = np.hypot(x - old_x, y - old_y)
    seconds = interval / fps
    speeds.append(distance / seconds * 3.6)
    return round(float(np.mean(speeds)), 1)


def track_vehicles(video_path, fps=None, csv_only=False):
    video = cv2.VideoCapture(str(video_path))
    if not video.isOpened():
        raise ValueError(f"Cannot open {video_path}")

    tracks = {}
    width = int(video.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(video.get(cv2.CAP_PROP_FRAME_HEIGHT))
    calibration = video_path.with_suffix(".npz")
    homography = None
    if calibration.exists():
        with np.load(calibration) as data:
            area = data["pixels"]
            homography = data["homography"]
            if fps is None and "fps" in data:
                fps = float(data["fps"])

    if fps is None:
        fps = video.get(cv2.CAP_PROP_FPS)
    video.release()
    if not np.isfinite(fps) or fps <= 0:
        raise ValueError("Invalid frame rate. Set --fps.")

    model = YOLO("yolov8s.pt")

    name = video_path.stem
    if name == "video" and video_path.parent.name.startswith("session"):
        name = video_path.parent.name
    folder = Path("results")
    folder.mkdir(exist_ok=True)
    output = None
    if not csv_only:
        output = cv2.VideoWriter(
            str(folder / f"{name}_tracked.mp4"),
            cv2.VideoWriter_fourcc(*"avc1"), fps, (width, height)
        )
        if not output.isOpened():
            raise RuntimeError("Cannot start H.264 encoder. Use --csv-only to skip video.")

    with open(folder / f"{name}.csv", "w", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(["frame", "time_s", "vehicle_id", "x_px", "y_px", "vehicle_type",
                         "x_m", "y_m", "speed_kmh"])
        # classes: car (2), bus (5), truck (7)
        results = model.track(str(video_path), stream=True, batch=32, classes=[2, 5, 7],
                              tracker="bytetrack.yaml", agnostic_nms=True, persist=True, verbose=False)
        for frame_number, result in enumerate(results):
            frame = result.orig_img
            boxes = result.boxes.xyxy.tolist()

            for box, (x1, y1, x2, y2) in zip(result.boxes, boxes):
                if box.id is None:
                    continue

                vehicle_id = int(box.id.item())
                vehicle_type = result.names[int(box.cls.item())]

                x = (x1 + x2) / 2
                y = y2

                x_m, y_m = "", ""
                speed = None
                if homography is not None and cv2.pointPolygonTest(area, (x, y), False) >= 0:
                    point = np.float32([[[x, y]]])
                    x_m, y_m = cv2.perspectiveTransform(point, homography)[0, 0]

                    # y equals the bottom of this vehicle's box, so y < bottom excludes it
                    hidden = any(left < x < right and top < y < bottom
                                 for left, top, right, bottom in boxes)
                    if not hidden and y < 0.98 * height:
                        speed = estimate_speed(tracks, vehicle_id, frame_number, x_m, y_m, fps)

                writer.writerow([frame_number, frame_number / fps, vehicle_id, x, y, vehicle_type,
                                 x_m, y_m, speed])

                if csv_only:
                    continue

                label = f"{vehicle_type} {vehicle_id}"
                if speed is not None:
                    label += f" | {speed} km/h"
                position = (int(x1), max(36, int(y1) - 8))
                cv2.rectangle(frame, (int(x1), int(y1)), (int(x2), int(y2)), (0, 255, 0), 3)
                cv2.putText(frame, label, position, cv2.FONT_HERSHEY_SIMPLEX, 1.2, (0, 255, 0), 3)
                cv2.circle(frame, (int(x), int(y)), 5, (0, 0, 255), -1)

            if output is not None:
                if homography is not None:
                    cv2.polylines(frame, [area.astype(int)], True, (0, 255, 255), 3)
                output.write(frame)

    if output is not None:
        output.release()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("video", type=Path)
    parser.add_argument("--fps", type=float, help="Override frame rate")
    parser.add_argument("--csv-only", action="store_true", help="Skip annotated video export")
    args = parser.parse_args()
    track_vehicles(args.video, args.fps, args.csv_only)
