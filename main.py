import argparse
import csv
from collections import deque
from pathlib import Path

import cv2
import numpy as np
from ultralytics import YOLO


def estimate_speed(tracks, vehicle_id, frame_number, x, y, fps):
    interval = max(1, round(fps / 2))
    min_span = max(1, round(fps * 0.3))
    max_gap = max(1, round(fps * 0.2))

    track = tracks.get(vehicle_id)
    if track is None or not 0 < frame_number - track["positions"][-1][0] <= max_gap:
        track = {"positions": deque(), "speeds": deque(maxlen=interval)}
        tracks[vehicle_id] = track

    positions = track["positions"]
    positions.append((frame_number, x, y))
    while frame_number - positions[0][0] > interval:
        positions.popleft()

    first_frame, old_x, old_y = positions[0]
    elapsed = frame_number - first_frame
    if elapsed < min_span or len(positions) < min(4, min_span + 1):
        return None

    # Use the actual elapsed time even if a detection was missed.
    speed = np.hypot(x - old_x, y - old_y) * fps / elapsed * 3.6
    # Keep short-window estimates out of the half-second moving average.
    if elapsed < interval:
        return round(float(speed), 1)
    track["speeds"].append(speed)
    return round(float(np.mean(track["speeds"])), 1)


def track_vehicles(video_path, fps=None, start=0, duration=None, stride=1, csv_only=False,
                   *, weights="yolov8s.pt", tracker=None, results_dir=Path("results"), contact_offset=0.0):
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
    if not np.isfinite(fps) or fps <= 0:
        video.release()
        raise ValueError("Provide a positive frame rate with --fps.")
    if (stride < 1 or not np.isfinite(start) or start < 0
            or (duration is not None and (not np.isfinite(duration) or duration <= 0))):
        video.release()
        raise ValueError("Check start time, duration and frame stride.")

    if start:
        # Some AVI files report double the true frame rate. Seek early and use timestamps.
        video.set(cv2.CAP_PROP_POS_MSEC, max(0, start - 1) * 1000)
        while video.grab():
            if video.get(cv2.CAP_PROP_POS_MSEC) >= start * 1000 - 500 / fps:
                break
        else:
            video.release()
            raise ValueError("Start time exceeds video duration.")
    fps /= stride
    name = video_path.stem
    if name == "video" and video_path.parent.name.startswith("session"):
        name = video_path.parent.name
    if start or duration is not None or stride > 1:
        name += f"_{start:g}s_{fps:g}fps"
    if not start and duration is None and stride > 1:
        name += "_full"
    model = YOLO(weights)
    if tracker is None:
        tracker = str(Path(__file__).with_name("road_bytetrack.yaml")) if fps <= 15 else "bytetrack.yaml"

    folder = Path(results_dir)
    folder.mkdir(parents=True, exist_ok=True)
    output = None
    if not csv_only:
        output = cv2.VideoWriter(
            str(folder / f"{name}_tracked.mp4"),
            cv2.VideoWriter_fourcc(*"avc1"), fps, (width, height)
        )
        if not output.isOpened():
            raise RuntimeError("OpenCV could not start the H.264 video encoder.")

    with open(folder / f"{name}.csv", "w", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(["frame", "time_s", "vehicle_id", "x_px", "y_px", "vehicle_type",
                         "x_m", "y_m", "speed_kmh"])
        frame_number = 0

        while duration is None or frame_number < round(duration * fps):
            if frame_number > 0:
                for _ in range(stride - 1):
                    video.grab()
            success, frame = video.retrieve() if start and frame_number == 0 else video.read()
            if not success:
                break

            # classes: car (2), bus (5), truck (7)
            result = model.track(frame, classes=[2, 5, 7], tracker=tracker,
                                 persist=True, verbose=False)[0]
            boxes = result.boxes.xyxy.tolist()

            for index, (box, (x1, y1, x2, y2)) in enumerate(zip(result.boxes, boxes)):
                if box.id is None:
                    continue

                vehicle_id = int(box.id.item())
                vehicle_type = result.names[int(box.cls.item())]

                # bottom centre is approximately the vehicle's position on the road
                x = (x1 + x2) / 2
                y = y2 + contact_offset * (y2 - y1)

                # only measure positions inside the calibrated area
                x_m, y_m = "", ""
                speed = None
                if homography is not None and cv2.pointPolygonTest(area, (x, y), False) >= 0:
                    point = np.float32([[[x, y]]])
                    x_m, y_m = cv2.perspectiveTransform(point, homography)[0, 0]

                    hidden = any(other != index and left < x < right and top < y < bottom
                                 for other, (left, top, right, bottom) in enumerate(boxes))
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

            if output is not None and homography is not None:
                cv2.polylines(frame, [area.astype(int)], True, (0, 255, 255), 3)
            if output is not None:
                output.write(frame)
            frame_number += 1

    video.release()
    if output is not None:
        output.release()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("video", type=Path)
    parser.add_argument("--fps", type=float, help="Override the frame rate reported by OpenCV")
    parser.add_argument("--start", type=float, default=0, help="Start time in seconds")
    parser.add_argument("--duration", type=float, help="Number of seconds to process")
    parser.add_argument("--stride", type=int, default=1, help="Process every Nth frame")
    parser.add_argument("--csv-only", action="store_true", help="Skip annotated video export")
    parser.add_argument("--model", default="yolov8s.pt", help="YOLO weights")
    parser.add_argument("--tracker", help="Override the tracker YAML for all frame rates")
    parser.add_argument("--results-dir", type=Path, default=Path("results"))
    parser.add_argument("--contact-offset", type=float, default=0.0,
                        help="Shift the contact point by a fraction of box height (positive down)")
    args = parser.parse_args()
    if not np.isfinite(args.contact_offset):
        parser.error("--contact-offset must be finite")
    track_vehicles(args.video, args.fps, args.start, args.duration, args.stride, args.csv_only,
                   weights=args.model, tracker=args.tracker, results_dir=args.results_dir,
                   contact_offset=args.contact_offset)
