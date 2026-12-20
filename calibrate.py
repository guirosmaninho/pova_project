import argparse
import pickle
from pathlib import Path

import cv2
import matplotlib.pyplot as plt
import numpy as np


def select_points(frame):
    fig, ax = plt.subplots(figsize=(12, 7))
    fig.canvas.manager.set_window_title("Road calibration")
    ax.imshow(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
    ax.axis("off")
    points = []
    corners = ["far left", "far right", "near right", "near left"]
    line, = ax.plot([], [], "ro-", linewidth=2)
    ax.set_title("Click far left | R to reset | Esc to cancel")

    def click(event):
        if event.inaxes != ax or event.button != 1 or ax.get_navigate_mode() or len(points) == 4:
            return

        points.append((event.xdata, event.ydata))
        n = len(points)
        ax.text(event.xdata, event.ydata, str(n), color="white", backgroundcolor="black")
        outline = points + points[:1] if n == 4 else points
        line.set_data(*zip(*outline))
        hint = f"Click {corners[n]}" if n < 4 else "Enter to save"
        ax.set_title(f"{hint} | R to reset | Esc to cancel")
        fig.canvas.draw_idle()

    def key(event):
        if event.key == "r":
            points.clear()
            for label in list(ax.texts):
                label.remove()
            line.set_data([], [])
            ax.set_title("Click far left | R to reset | Esc to cancel")
            fig.canvas.draw_idle()
        elif event.key == "escape":
            plt.close(fig)
        elif event.key == "enter" and len(points) == 4:
            if cv2.isContourConvex(np.float32(points)):
                selected.extend(points)
                plt.close(fig)
            else:
                ax.set_title("Invalid corners. Press R to reset")
                fig.canvas.draw_idle()

    selected = []
    fig.canvas.mpl_connect("button_press_event", click)
    fig.canvas.mpl_connect("key_press_event", key)
    plt.show(block=True)
    if selected:
        return np.float32(selected)


def calibrate(video_path, width, length):
    video = cv2.VideoCapture(str(video_path))
    success, frame = video.read()
    video.release()
    if not success or width <= 0 or length <= 0:
        raise ValueError("Check the video and use positive distances in metres.")

    pixels = select_points(frame)
    if pixels is None:
        return

    save_calibration(video_path, pixels, width, length)


def calibrate_brno(video_path, gt_path):
    with gt_path.open("rb") as file:
        data = pickle.load(file, encoding="latin1")
    along = [d for d in data["distanceMeasurement"] if d["toVP1"]]
    across = [d for d in data["distanceMeasurement"] if not d["toVP1"]]
    session = gt_path.parent.name.split("_")[0]

    if session == "session0" and len(across) == 6 and len(along) in (4, 8):
        # The two road edges are annotated in opposite directions.
        mid = len(along) // 2
        corners = [along[0]["p1"], along[-1]["p2"], along[mid]["p1"], along[mid - 1]["p2"]]
    elif session in ("session1", "session2", "session4") and len(across) == 2:
        far, near = sorted(across, key=lambda d: d["p1"][1])
        corners = [far["p2"], far["p1"], near["p1"], near["p2"]]
    else:
        raise ValueError("Unsupported measurement layout. Use manual calibration.")

    pixels = np.float32([point[:2] for point in corners])
    width = sum(d["distance"] for d in across) / 2
    length = sum(d["distance"] for d in along) / 2
    if session == "session2":
        # The right edge is measured in one segment between the two cross sections.
        length = along[-1]["distance"]
    if not cv2.isContourConvex(pixels) or min(width, length, data["fps"]) <= 0:
        raise ValueError("Invalid calibration measurements.")
    save_calibration(video_path, pixels, width, length, fps=data["fps"])


def save_calibration(video_path, pixels, width, length, **metadata):
    metres = np.float32([[0, 0], [width, 0], [width, length], [0, length]])
    homography = cv2.getPerspectiveTransform(pixels, metres)
    path = video_path.with_suffix(".npz")
    np.savez(path, pixels=pixels, homography=homography, **metadata)
    print(f"Saved calibration to {path}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("video", type=Path)
    parser.add_argument("width", type=float, nargs="?", help="rectangle width in metres")
    parser.add_argument("length", type=float, nargs="?", help="rectangle length in metres")
    parser.add_argument("--trusted-gt", type=Path,
                        help="Trusted BrnoCompSpeed gt_data.pkl for this camera (sessions 0, 1, 2, 4)")
    args = parser.parse_args()
    if args.trusted_gt:
        if args.width is not None or args.length is not None:
            parser.error("Use either manual dimensions or --trusted-gt.")
        calibrate_brno(args.video, args.trusted_gt)
    elif args.width is not None and args.length is not None:
        calibrate(args.video, args.width, args.length)
    else:
        parser.error("Provide width and length, or --trusted-gt.")
