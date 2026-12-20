# Car Speed Camera

**Course:** POVa – Computer Vision

**Team:** João Cruz (`xcruzjo00`), Tiago Santos (`xsantot00`), Guilherme Rosmaninho (`xrosmag00`)

## Task and scope

We estimate vehicle speeds on a straight road using video from a single stationary camera.
The main challenge is perspective: a car travelling the same distance covers fewer pixels
when it is farther from the camera. We use a homography to convert image coordinates
to distances in metres on the road plane.

## Method

1. **Detection and tracking.** A pretrained [YOLOv8s](https://docs.ultralytics.com/models/yolov8/)
   model detects cars, trucks and buses. Class-agnostic NMS suppresses duplicate boxes
   across classes. YOLO processes 32 frames at a time. [ByteTrack](https://arxiv.org/abs/2110.06864)
   links detections in chronological order without skipping frames.
2. **Camera calibration.** We identify four corners of a rectangle on the road and use
   its measured width and length to compute the homography. The bottom centre of each
   bounding box approximates where the vehicle touches the road.
3. **Speed estimation.** We project that point onto the road plane and measure how far
   it moves over 0.5 s of consecutive valid observations. We divide the distance by the
   elapsed time, convert m/s to km/h and apply a 0.5 s moving average to reduce jitter.

We use Python, OpenCV, NumPy and Ultralytics YOLO with PyTorch. Our work covers road
calibration, coordinate projection, speed estimation, smoothing and evaluation. We use
the pretrained detector without retraining it.

## Evaluation plan

BrnoCompSpeed provides recordings from several roads in Brno and independent speed
measurements from roadside sensors. We use the annotated road distances and frame rate
for calibration. Reference speeds are used only for evaluation.

We match each vehicle to at most one reference in the same lane, with a crossing time
difference of less than 0.2 s. We compare the median speed of each matched track with
its reference speed and report:

- **Mean absolute error (km/h):** average absolute difference between estimated and reference speeds.
- **Mean absolute relative error (%):** average absolute error as a percentage of each vehicle's reference speed.
- **Coverage (%):** proportion of valid reference vehicles matched to a track with a speed estimate.

The proposal sets a target of **2–3 km/h mean absolute error** on daylight footage,
based on the calibration and homography methods considered for the project.
We also plan to record a straight road in Coimbra, measure distances on site and test
the same method on our own footage.

## Running the project

Use Python 3.11 and constant frame rate video.

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

On Windows PowerShell, activate the environment with `.\.venv\Scripts\Activate.ps1`
instead of `source`. Ultralytics downloads the weights on the first run.

For a demo, save [Roboflow's highway video](https://media.roboflow.com/supervision/video-examples/vehicles.mp4)
as `data/vehicles.mp4` and run `python main.py data/vehicles.mp4`.

### Your own video

Replace `WIDTH` and `LENGTH` with the dimensions of the road rectangle in metres.
Click the corners in the order shown and press Enter to save `road.npz` beside the video.

```bash
python calibrate.py road.mp4 WIDTH LENGTH
python main.py road.mp4
```

The program writes `results/road.csv` and `results/road_tracked.mp4`. The CSV contains
one row per tracked vehicle per frame. Missing measurements are blank. Use `--csv-only`
to skip the annotated video. Without calibration, the program only tracks vehicles in pixels.

### BrnoCompSpeed

For BrnoCompSpeed sessions 0, 1, 2 and 4, use the matching camera's official
annotations. Only load trusted pickle files. Example for a complete recording:

```bash
python calibrate.py session2_center/video.avi --trusted-gt session2_center/gt_data.pkl
python main.py session2_center/video.avi --csv-only
python evaluate.py results/session2_center.csv --trusted-gt session2_center/gt_data.pkl
```

For `session*/video.avi`, output names use the session folder. The frame rate comes
from `--fps`, then the calibration file, then the video metadata, in that order.
For session 2, pass `--fps 50` if the calibration has no frame rate.
