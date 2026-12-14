# Car Speed Camera — POVa

This first stage tracks cars, trucks and buses in a fixed-camera video. Positions are still in pixels.
Camera calibration and speed estimation will come next.

## Run

Use Python 3.11 and a constant frame rate video. From the project folder run

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python main.py road.mp4
```

Replace `road.mp4` with the path to your video. Ultralytics downloads the
pretrained YOLOv8s weights on the first run.

For a demo, save [Roboflow's highway video](https://media.roboflow.com/supervision/video-examples/vehicles.mp4)
as `data/vehicles.mp4` and run `python main.py data/vehicles.mp4`.

## Output

- `results/road_tracked.mp4` uses H.264 and shows each tracked vehicle with a green box, its type and its ID. Wait for the program to finish before opening it.
- `results/road.csv` stores one row per tracked vehicle per frame, including its `vehicle_id` and predicted `vehicle_type`. Running again with the same video name replaces both files.

[YOLOv8](https://docs.ultralytics.com/models/yolov8/) detects cars, trucks and buses.
[ByteTrack](https://arxiv.org/abs/2110.06864) links detections across frames.
Rows with the same ID form a trajectory. The label and CSV show the class
predicted in each frame, so the type can change for the same ID.
Frame numbers start at zero and
time in seconds is the frame number divided by the video FPS.

The red dot marks the bottom centre of the box. We use this point to approximate
where the vehicle touches the road and save its pixel coordinates as `x_px` and `y_px`.
