import argparse
import csv
import math
import pickle
from bisect import bisect_left, bisect_right
from collections import defaultdict
from pathlib import Path
from statistics import mean, median


def side(line, x, y):
    a, b, c = line
    return a * x + b * y + c


def lane_at(lines, x, y):
    for index, (left, right) in enumerate(zip(lines, lines[1:])):
        alignment = left[0] * right[0] + left[1] * right[1]
        if side(left, x, y) * side(right, x, y) * alignment <= 0:
            return index
    return None


def read_predictions(file, ground_truth):
    # BrnoCompSpeed pairs measurementLines[0] with intersections[-1].
    line = ground_truth["measurementLines"][0]
    previous = {}
    crossings = {}
    speeds = defaultdict(list)
    for row in csv.DictReader(file):
        vehicle = row["vehicle_id"]
        t, x, y = (float(row[key]) for key in ("time_s", "x_px", "y_px"))
        if row["speed_kmh"]:
            speed = float(row["speed_kmh"])
            if math.isfinite(speed) and speed >= 0:
                speeds[vehicle].append(speed)

        if vehicle in previous and vehicle not in crossings:
            t0, x0, y0 = previous[vehicle]
            d0, d1 = side(line, x0, y0), side(line, x, y)
            if d0 != d1 and d0 * d1 <= 0 and 0 < t - t0 <= 0.2:
                fraction = d0 / (d0 - d1)
                lane = lane_at(ground_truth["laneDivLines"], x0 + fraction * (x - x0),
                               y0 + fraction * (y - y0))
                if lane is not None and lane not in ground_truth.get("invalidLanes", []):
                    crossings[vehicle] = (t0 + fraction * (t - t0), lane)
        previous[vehicle] = (t, x, y)

    return sorted((t, lane, vehicle, median(speeds[vehicle]))
                  for vehicle, (t, lane) in crossings.items() if vehicle in speeds)


def match_speeds(predictions, cars):
    times = [p[0] for p in predictions]
    candidates = []
    for index, car in enumerate(cars):
        t = car["intersections"][-1]["videoTime"]
        for pos in range(bisect_right(times, t - 0.2), bisect_left(times, t + 0.2)):
            time, lane, vehicle, speed = predictions[pos]
            if lane in car["laneIndex"]:
                candidates.append((abs(time - t), index, vehicle, speed))

    # Prefer the closest crossing and count each vehicle only once.
    matched = set()
    used = set()
    for _, index, vehicle, speed in sorted(candidates):
        if index not in matched and vehicle not in used:
            matched.add(index)
            used.add(vehicle)
            yield speed, cars[index]["speed"]


def evaluate(file, ground_truth):
    predictions = read_predictions(file, ground_truth)
    cars = [car for car in ground_truth["cars"] if car["valid"] and car["speed"] > 0]
    matches = list(match_speeds(predictions, cars))
    print(f"Tracks with speed at crossing: {len(predictions)}")
    print(f"Matched vehicles: {len(matches)}/{len(cars)} valid references")
    if not matches:
        raise SystemExit("No matches. Check calibration, camera, video start time and CSV speeds.")

    errors = [abs(speed - reference) for speed, reference in matches]
    relative = [abs(speed - reference) / reference for speed, reference in matches]
    print(f"MAE: {mean(errors):.2f} km/h")
    print(f"Mean absolute relative error: {100 * mean(relative):.2f}%")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Evaluate per-vehicle median speeds on BrnoCompSpeed.")
    parser.add_argument("csv", type=Path, help="main.py CSV for a full recording starting at frame 0")
    parser.add_argument("--trusted-gt", required=True, type=Path,
                        help="Official gt_data.pkl for the same camera. Only load trusted pickle files.")
    args = parser.parse_args()
    with args.trusted_gt.open("rb") as file:
        ground_truth = pickle.load(file, encoding="latin1")
    with args.csv.open(newline="") as file:
        evaluate(file, ground_truth)
