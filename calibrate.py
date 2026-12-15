import argparse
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

    # same corners on the road in metres
    metres = np.float32([[0, 0], [width, 0], [width, length], [0, length]])
    homography = cv2.getPerspectiveTransform(pixels, metres)
    path = video_path.with_suffix(".npz")
    np.savez(path, pixels=pixels, homography=homography)
    print(f"Saved calibration to {path}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("video", type=Path)
    parser.add_argument("width", type=float, help="rectangle width in metres")
    parser.add_argument("length", type=float, help="rectangle length in metres")
    args = parser.parse_args()
    calibrate(args.video, args.width, args.length)
