import argparse
import csv
import math
import pickle
from bisect import bisect_left, bisect_right
from collections import Counter, defaultdict, deque
from pathlib import Path
from statistics import mean, median

import numpy as np


def side(line, x, y):
    a, b, c = line
    return a * x + b * y + c


def lane_at(lines, x, y):
    for index, (left, right) in enumerate(zip(lines, lines[1:])):
        alignment = left[0] * right[0] + left[1] * right[1]
        if side(left, x, y) * side(right, x, y) * alignment <= 0:
            return index
    return None


def project_crossing(points, line):
    # Only extend a consistent approach by at most one frame.
    if len(points) != 3:
        return None
    (ta, xa, ya), (tb, xb, yb), (tc, xc, yc) = points
    dt = tc - tb
    if not (0 < dt <= 0.12 and abs(tb - ta - dt) < 1e-6):
        return None
    da, db, dc = side(line, xa, ya), side(line, xb, yb), side(line, xc, yc)
    if not (da * dc > 0 and db * dc > 0 and abs(da) > abs(db) > abs(dc)):
        return None
    ratio = (db - dc) / (da - db)
    fraction = dc / (db - dc)
    if not 0.5 <= ratio <= 2 or not 0 < fraction <= 1:
        return None
    return tc + fraction * dt, xc + fraction * (xc - xb), yc + fraction * (yc - yb)


def stable_lane(points, lines, fallback):
    votes = [lane_at(lines, x, y) for _, x, y in points]
    votes = [lane for lane in votes if lane is not None]
    if len(votes) >= 3:
        lane, count = Counter(votes).most_common(1)[0]
        if count >= 0.75 * len(votes):
            return lane
    return fallback


def road_motion(points, homography):
    if len(points) < 4:
        return None
    samples = np.asarray(points, dtype=float)
    t = samples[:, 0] - samples[-1, 0]
    if -t[0] < 0.3 - 1e-8 or np.max(np.diff(t)) > 0.2 + 1e-8 or np.min(np.diff(t)) <= 0:
        return None
    road = np.column_stack((samples[:, 1:], np.ones(len(samples)))) @ homography.T
    if not np.isfinite(road).all():
        return None
    if np.min(np.abs(road[:, 2])) < 1e-8:
        return None
    xy = road[:, :2] / road[:, 2:]
    centered = t - t.mean()
    velocity = centered @ xy / (centered @ centered)
    position = xy.mean(axis=0) - t.mean() * velocity
    residuals = np.linalg.norm(xy - position - t[:, None] * velocity, axis=1)
    if np.max(residuals) > 0.20 or abs(velocity[0]) > 0.20 * abs(velocity[1]):
        return None
    return position, velocity, float(np.linalg.norm(velocity) * 3.6), float(np.max(residuals))


def road_crossing(points, motion, inverse, line):
    # Intersect a straight ground-plane trajectory with the measurement line.
    position, velocity = motion[:2]
    point = inverse @ [*position, 1]
    direction = inverse @ [*velocity, 0]
    slope = line @ direction
    if abs(slope) < 1e-9:
        return None
    dt = -(line @ point) / slope
    if not 0 < dt <= 0.2:
        return None
    hit = point + dt * direction
    if abs(hit[2]) < 1e-9:
        return None
    return points[-1][0] + dt, hit[0] / hit[2], hit[1] / hit[2]


def read_predictions(file, ground_truth, *, projected=None, homography=None, recovered=None):
    if homography is not None:
        inverse = np.linalg.inv(homography)
    recent = defaultdict(deque)
    candidates = {}
    seen = set()
    # BrnoCompSpeed pairs measurementLines[0] with intersections[-1].
    line = ground_truth["measurementLines"][0]
    history = defaultdict(lambda: deque(maxlen=3))
    crossings = {}
    speeds = defaultdict(list)
    for row in csv.DictReader(file):
        vehicle = row["vehicle_id"]
        t, x, y = (float(row[key]) for key in ("time_s", "x_px", "y_px"))
        if row["speed_kmh"]:
            speed = float(row["speed_kmh"])
            if math.isfinite(speed) and speed >= 0:
                speeds[vehicle].append(speed)

        if homography is not None:
            segment = recent[vehicle]
            while segment and t - segment[0][0] > 0.6 + 1e-8:
                segment.popleft()
            if row["x_m"] and row["y_m"]:
                segment.append((t, x, y))
        points = history[vehicle]
        if points and vehicle not in crossings:
            t0, x0, y0 = points[-1]
            d0, d1 = side(line, x0, y0), side(line, x, y)
            if d0 != d1 and d0 * d1 <= 0 and 0 < t - t0 <= 0.2 + 1e-9:
                fraction = d0 / (d0 - d1)
                lane = lane_at(ground_truth["laneDivLines"], x0 + fraction * (x - x0),
                               y0 + fraction * (y - y0))
                if homography is not None:
                    seen.add(vehicle)
                    lane = stable_lane(segment, ground_truth["laneDivLines"], lane)
                if lane is not None and lane not in ground_truth.get("invalidLanes", []):
                    crossings[vehicle] = (t0 + fraction * (t - t0), lane)
                    if homography is not None and not speeds.get(vehicle):
                        candidates[vehicle] = list(segment)
        points.append((t, x, y))

    if recovered is not None and homography is not None:
        for vehicle, segment in candidates.items():
            if speeds.get(vehicle) or len(segment) < 5:
                continue
            motion = road_motion(segment, homography)
            if motion is not None and abs(motion[1][0]) <= 1.0 and motion[3] <= 0.12:
                t, lane = crossings[vehicle]
                recovered.append((t, lane, vehicle, motion[2]))
        recovered.sort()

    if projected is not None:
        for vehicle in speeds.keys() - crossings.keys():
            point = project_crossing(history[vehicle], line)
            if homography is not None:
                if vehicle in seen:
                    continue
                segment = recent[vehicle]
                if point is None and segment and segment[-1][0] == history[vehicle][-1][0]:
                    motion = road_motion(segment, homography)
                    if motion and abs(motion[2] - median(speeds[vehicle])) < 5:
                        point = road_crossing(segment, motion, inverse, line)
            if point is None:
                continue
            t, x, y = point
            lane = lane_at(ground_truth["laneDivLines"], x, y)
            if homography is not None:
                lane = stable_lane(segment, ground_truth["laneDivLines"], lane)
            if lane is not None and lane not in ground_truth.get("invalidLanes", []):
                projected.append((t, lane, vehicle, median(speeds[vehicle])))
        projected.sort()

    return sorted((t, lane, vehicle, median(speeds[vehicle]))
                  for vehicle, (t, lane) in crossings.items() if vehicle in speeds)


def match_speeds(predictions, cars, *, matched=None):
    times = [p[0] for p in predictions]
    candidates = []
    for index, car in enumerate(cars):
        t = car["intersections"][-1]["videoTime"]
        for pos in range(bisect_right(times, t - 0.2), bisect_left(times, t + 0.2)):
            time, lane, vehicle, speed = predictions[pos]
            if lane in car["laneIndex"]:
                candidates.append((abs(time - t), index, vehicle, speed))

    # Prefer the closest crossing and count each vehicle only once.
    if matched is None:
        matched = set()
    used = set()
    for _, index, vehicle, speed in sorted(candidates):
        if index not in matched and vehicle not in used:
            matched.add(index)
            used.add(vehicle)
            yield speed, cars[index]["speed"]


def evaluate(file, ground_truth, start=0.0, duration=None, estimate_crossings=False, homography=None):
    projected = [] if estimate_crossings or homography is not None else None
    recovered = [] if homography is not None else None
    predictions = read_predictions(file, ground_truth, projected=projected,
                                   homography=homography, recovered=recovered)
    end = start + duration if duration is not None else math.inf
    predictions = [(t + start, lane, vehicle, speed)
                   for t, lane, vehicle, speed in predictions if t + start < end]
    cars = [car for car in ground_truth["cars"]
            if car["valid"] and car["speed"] > 0
            and start <= car["intersections"][-1]["videoTime"] < end]
    matched = set()
    matches = list(match_speeds(predictions, cars, matched=matched))
    print(f"Tracks with speed at crossing: {len(predictions)}")
    print(f"Observed matches: {len(matches)}/{len(cars)}")
    if recovered is not None:
        fitted = [(t + start, lane, vehicle, speed)
                  for t, lane, vehicle, speed in recovered if t + start < end]
        inferred = list(match_speeds(fitted, cars, matched=matched))
        print(f"Additional matches with fitted speeds: {len(inferred)}")
        matches.extend(inferred)
    if projected:
        extra = [(t + start, lane, vehicle, speed)
                 for t, lane, vehicle, speed in projected if t + start < end]
        inferred = list(match_speeds(extra, cars, matched=matched))
        print(f"Additional matches with projected crossings: {len(inferred)}")
        matches.extend(inferred)
    print(f"Matched vehicles: {len(matches)}/{len(cars)} valid references")
    if cars:
        print(f"Coverage: {100 * len(matches) / len(cars):.2f}%")
    if not matches:
        raise SystemExit("No matches. Check calibration, camera, video start time and CSV speeds.")

    errors = [abs(speed - reference) for speed, reference in matches]
    relative = [abs(speed - reference) / reference for speed, reference in matches]
    print(f"MAE: {mean(errors):.2f} km/h")
    print(f"Mean absolute relative error: {100 * mean(relative):.2f}%")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Evaluate per-vehicle median speeds on BrnoCompSpeed.")
    parser.add_argument("csv", type=Path, help="CSV produced by main.py")
    parser.add_argument("--trusted-gt", required=True, type=Path,
                        help="Official gt_data.pkl for the same camera. Only load trusted pickle files.")
    parser.add_argument("--start", type=float, default=0.0, help="Clip start in the original video (s)")
    parser.add_argument("--duration", type=float, help="Clip duration (s), defaults to the full remainder")
    parser.add_argument("--estimate-crossings", action="store_true",
                        help="Also evaluate tracks ending up to one frame before the line")
    parser.add_argument("--recover-with", type=Path, metavar="CALIBRATION.npz",
                        help="Use the same camera calibration to stabilise lanes, fit missing speeds "
                             "and project short tracks up to 0.2 s ahead (includes --estimate-crossings)")
    args = parser.parse_args()
    homography = None
    if args.recover_with:
        with np.load(args.recover_with) as data:
            homography = data["homography"]
        if (homography.shape != (3, 3) or not np.isfinite(homography).all()
                or np.linalg.matrix_rank(homography) != 3):
            parser.error("Expected a finite, invertible 3x3 homography")
    if not math.isfinite(args.start) or args.start < 0:
        parser.error("--start must be finite and non-negative")
    if args.duration is not None and (not math.isfinite(args.duration) or args.duration <= 0):
        parser.error("--duration must be finite and positive")
    with args.trusted_gt.open("rb") as file:
        ground_truth = pickle.load(file, encoding="latin1")
    with args.csv.open(newline="") as file:
        evaluate(file, ground_truth, args.start, args.duration, args.estimate_crossings, homography)
