import argparse
import csv
from pathlib import Path

import cv2
import numpy as np
from ultralytics import YOLO


def track_vehicles(video_path):
    video = cv2.VideoCapture(str(video_path))
    if not video.isOpened():
        raise ValueError(f"Cannot open {video_path}")

    fps = video.get(cv2.CAP_PROP_FPS)
    width = int(video.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(video.get(cv2.CAP_PROP_FRAME_HEIGHT))
    calibration = video_path.with_suffix(".npz")
    homography = None
    if calibration.exists():
        with np.load(calibration) as data:
            area = data["pixels"]
            homography = data["homography"]

    model = YOLO("yolov8s.pt")

    folder = Path("results")
    folder.mkdir(exist_ok=True)
    output = cv2.VideoWriter(
        str(folder / f"{video_path.stem}_tracked.mp4"),
        cv2.VideoWriter_fourcc(*"avc1"), fps, (width, height)
    )
    if not output.isOpened():
        raise RuntimeError("OpenCV could not start the H.264 video encoder.")

    with open(folder / f"{video_path.stem}.csv", "w", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(["frame", "time_s", "vehicle_id", "x_px", "y_px", "vehicle_type", "x_m", "y_m"])
        frame_number = 0

        while True:
            success, frame = video.read()
            if not success:
                break

            # classes: car (2), bus (5), truck (7)
            result = model.track(frame, classes=[2, 5, 7], tracker="bytetrack.yaml",
                                 persist=True, verbose=False)[0]

            for box in result.boxes:
                if box.id is None:
                    continue

                vehicle_id = int(box.id.item())
                vehicle_type = result.names[int(box.cls.item())]
                x1, y1, x2, y2 = box.xyxy[0].tolist()

                # bottom centre is approximately the vehicle's position on the road
                x = (x1 + x2) / 2
                y = y2
                # only measure positions inside the calibrated area
                x_m, y_m = "", ""
                if homography is not None and cv2.pointPolygonTest(area, (x, y), False) >= 0:
                    point = np.float32([[[x, y]]])
                    x_m, y_m = cv2.perspectiveTransform(point, homography)[0, 0]
                writer.writerow([frame_number, frame_number / fps, vehicle_id, x, y, vehicle_type, x_m, y_m])

                label = f"{vehicle_type} {vehicle_id}"
                position = (int(x1), max(36, int(y1) - 8))
                cv2.rectangle(frame, (int(x1), int(y1)), (int(x2), int(y2)), (0, 255, 0), 3)
                cv2.putText(frame, label, position, cv2.FONT_HERSHEY_SIMPLEX, 1.2, (0, 255, 0), 3)
                cv2.circle(frame, (int(x), int(y)), 5, (0, 0, 255), -1)

            if homography is not None:
                cv2.polylines(frame, [area.astype(int)], True, (0, 255, 255), 3)
            output.write(frame)
            frame_number += 1

    video.release()
    output.release()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("video", type=Path)
    track_vehicles(parser.parse_args().video)
