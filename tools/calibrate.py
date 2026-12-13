"""Calibrate one camera: map its pixels to floor positions in metres.

Before you start: tape 4 to 8 marks on the floor that this camera can see. Spread them
over the area where people walk, and never put 3 of them in one line. Measure each
mark's (x, y) from the floor origin with a tape measure.

    python tools/calibrate.py --camera A1
        1. A snapshot opens. Left-click each tape mark. Right-click undoes. Enter = done.
        2. In this terminal, type the floor "x y" (metres) of each numbered point.
        3. A 1 m floor grid is drawn over the image to check the result. Hover the mouse
           to read floor coordinates. If the grid lines do not sit on the floor, redo it.

    python tools/calibrate.py --camera A1 --check        # look at a saved calibration
    python tools/calibrate.py --camera A1 --image snap.jpg \\
        --image-points "102,411;530,405;498,250;140,247" --floor-points "0,0;4,0;4,3;0,3"
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from fogsight import homography  # noqa: E402
from fogsight.camera import CameraReader  # noqa: E402
from fogsight.common import CALIBRATION_DIR, cameras, load_config  # noqa: E402
from fogsight.homography import CameraCalibration  # noqa: E402


SHOTS_DIR = Path(__file__).resolve().parent.parent / "runs" / "presentation"
SHOT_NAME = "camera"   # set in main(): screenshots are saved as <camera>_1_points.jpg, _2_grid.jpg


def save_shot(img: np.ndarray, part: str) -> None:
    """Save a copy of what the window shows, for the presentation slides."""
    SHOTS_DIR.mkdir(parents=True, exist_ok=True)
    path = SHOTS_DIR / f"{SHOT_NAME}_{part}.jpg"
    cv2.imwrite(str(path), img)
    print(f"  screenshot saved: {path}")


def parse_pairs(text: str) -> list[tuple[float, float]]:
    return [tuple(float(v) for v in p.replace(" ", "").split(",")) for p in text.split(";") if p.strip()]


def grab_frame(url: str) -> np.ndarray:
    r = CameraReader("calib", url)
    r.start()
    t0 = time.time()
    frame = None
    while time.time() - t0 < 10:
        frame, _, seq = r.latest()
        if frame is not None and seq > 5:  # skip the first frames (auto exposure)
            break
        time.sleep(0.05)
    r.stop()
    if frame is None:
        raise SystemExit(f"no frame from {url}; run tools/camera_check.py first")
    return frame


def click_points(img: np.ndarray, title: str) -> list[tuple[float, float]]:
    pts: list[tuple[float, float]] = []

    def on_mouse(ev, x, y, flags, param):
        if ev == cv2.EVENT_LBUTTONDOWN:
            pts.append((float(x), float(y)))
        elif ev == cv2.EVENT_RBUTTONDOWN and pts:
            pts.pop()

    cv2.namedWindow(title, cv2.WINDOW_NORMAL)
    cv2.setMouseCallback(title, on_mouse)
    while True:
        view = img.copy()
        for i, (x, y) in enumerate(pts, 1):
            cv2.circle(view, (int(x), int(y)), 6, (0, 0, 255), -1)
            cv2.putText(view, str(i), (int(x) + 8, int(y) - 8), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 255), 2)
        cv2.putText(view, f"{len(pts)} points  | left click: add  right click: undo  Enter: done  Esc: quit",
                    (10, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 2)
        cv2.imshow(title, view)
        k = cv2.waitKey(20) & 0xFF
        if k in (13, 10, 32):
            if len(pts) >= 4:
                save_shot(view, "1_points")
                break
            print("need at least 4 points")
        if k == 27:
            raise SystemExit("aborted")
    cv2.destroyWindow(title)
    return pts


def ask_floor_points(img_pts) -> list[tuple[float, float]]:
    out = []
    print("\nType the floor position of each point, in metres, as:  x y")
    for i, (u, v) in enumerate(img_pts, 1):
        while True:
            s = input(f"  point {i} (pixel {u:.0f},{v:.0f}) -> x y: ").replace(",", " ").split()
            try:
                out.append((float(s[0]), float(s[1])))
                break
            except (ValueError, IndexError):
                print("    two numbers please, e.g.  2.5 1.0")
    return out


def check_view(img: np.ndarray, cal: CameraCalibration, rect, title: str, pts=None) -> None:
    """Draw the floor grid through the inverse homography and show coordinates under the mouse."""
    Hinv = np.linalg.inv(cal.H)
    h, w = img.shape[:2]
    sx, sy = w / cal.image_size[0], h / cal.image_size[1]
    base = img.copy()
    x0, y0, x1, y1 = rect
    x0, y0, x1, y1 = int(np.floor(x0)) - 1, int(np.floor(y0)) - 1, int(np.ceil(x1)) + 1, int(np.ceil(y1)) + 1

    # H is only defined up to scale, so the sign of "in front of the camera" is taken from a
    # pixel that surely shows the floor: the bottom middle of the calibration image.
    cw, ch = cal.image_size
    f0 = cal.H @ np.array([cw / 2, ch * 0.95, 1.0])
    front = np.sign(Hinv[2] @ (f0 / f0[2]))

    def to_px(fx, fy):
        q = cv2.perspectiveTransform(np.array([[[fx, fy]]], dtype=np.float64), Hinv)[0, 0]
        d = Hinv[2] @ np.array([fx, fy, 1.0])
        return (q[0] * sx, q[1] * sy), d * front > 0  # other sign: point is behind the camera

    def line(a, b, color):
        n = 40
        prev = None
        for i in range(n + 1):
            f = i / n
            p, ok = to_px(a[0] + f * (b[0] - a[0]), a[1] + f * (b[1] - a[1]))
            if ok and -w < p[0] < 2 * w and -h < p[1] < 2 * h:
                if prev is not None:
                    cv2.line(base, (int(prev[0]), int(prev[1])), (int(p[0]), int(p[1])), color, 1, cv2.LINE_AA)
                prev = p
            else:
                prev = None

    for x in range(x0, x1 + 1):
        line((x, y0), (x, y1), (0, 255, 255) if x == 0 else (0, 200, 0))
    for y in range(y0, y1 + 1):
        line((x0, y), (x1, y), (0, 255, 255) if y == 0 else (0, 200, 0))
    for x in range(x0, x1 + 1):
        for y in range(y0, y1 + 1):
            p, ok = to_px(x, y)
            if ok and 0 <= p[0] < w and 0 <= p[1] < h:
                cv2.putText(base, f"{x},{y}", (int(p[0]) + 3, int(p[1]) - 3), cv2.FONT_HERSHEY_SIMPLEX,
                            0.4, (0, 255, 0), 1)
    if pts:
        for u, v in pts:
            cv2.circle(base, (int(u * sx), int(v * sy)), 5, (0, 0, 255), -1)

    save_shot(base, "2_grid")
    mouse = [None]
    cv2.namedWindow(title, cv2.WINDOW_NORMAL)
    cv2.setMouseCallback(title, lambda ev, x, y, f, p: mouse.__setitem__(0, (x, y)))
    print("\nCheck: green lines = 1 m floor grid, yellow = x=0 / y=0. Hover to read positions. Any key closes.")
    while True:
        view = base.copy()
        if mouse[0]:
            fx, fy = cal.to_floor(np.array([mouse[0]]), (w, h))[0]
            cv2.putText(view, f"floor ({fx:.2f}, {fy:.2f}) m", (10, h - 15), cv2.FONT_HERSHEY_SIMPLEX,
                        0.7, (255, 255, 255), 2)
        cv2.imshow(title, view)
        if cv2.waitKey(30) != -1:
            break
    cv2.destroyAllWindows()


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config")
    ap.add_argument("--camera", required=True)
    ap.add_argument("--source", help="camera source instead of the URL in floorplan.yaml: "
                    "webcam index (Iriun: 0 or 1) or a stream URL")
    ap.add_argument("--image", help="use this image instead of grabbing from the camera")
    ap.add_argument("--image-points", help='"u,v;u,v;..." pixel points (skips clicking)')
    ap.add_argument("--floor-points", help='"x,y;x,y;..." floor points in metres (skips typing)')
    ap.add_argument("--check", action="store_true", help="only show the saved calibration")
    ap.add_argument("--no-gui", action="store_true", help="do not open the check window")
    a = ap.parse_args()
    global SHOT_NAME
    SHOT_NAME = a.camera

    cfg = load_config(a.config)
    cam = cameras(cfg)[a.camera]
    rect = cfg["zones"][cam["zone"]]["rect"]
    snap = CALIBRATION_DIR / f"{a.camera}.jpg"

    if a.image:
        img = cv2.imread(a.image)
        if img is None:
            raise SystemExit(f"cannot read {a.image}")
    elif a.check and snap.exists():
        img = cv2.imread(str(snap))
    else:
        src = a.source or cam["url"]
        print(f"grabbing a frame from {src} ...")
        img = grab_frame(src)
    CALIBRATION_DIR.mkdir(parents=True, exist_ok=True)
    if not a.check:
        cv2.imwrite(str(snap), img)

    if a.check:
        cal = CameraCalibration.load(a.camera)
        if cal is None:
            raise SystemExit(f"no calibration for {a.camera} yet")
        print(f"{a.camera}: RMSE {cal.rmse_m * 100:.1f} cm at {cal.image_size[0]}x{cal.image_size[1]}")
        check_view(img, cal, rect, f"{a.camera} calibration check")
        return

    img_pts = parse_pairs(a.image_points) if a.image_points else click_points(img, f"{a.camera}: click the floor marks")
    floor_pts = parse_pairs(a.floor_points) if a.floor_points else ask_floor_points(img_pts)
    H, rmse = homography.compute(img_pts, floor_pts)
    proj = homography.apply(H, np.array(img_pts))
    print("\n  point   measured (m)     mapped (m)     error (cm)")
    for i, ((fx, fy), (px, py)) in enumerate(zip(floor_pts, proj), 1):
        print(f"  {i:>5}   ({fx:5.2f}, {fy:5.2f})   ({px:5.2f}, {py:5.2f})   {np.hypot(px - fx, py - fy) * 100:6.1f}")
    print(f"\nRMSE: {rmse * 100:.1f} cm", "(good)" if rmse < 0.1 else "(check your measurements)" if rmse < 0.25 else
          "(BAD: a point is wrong, or marks are not on the floor)")
    size = (img.shape[1], img.shape[0])
    p = CameraCalibration.save(a.camera, H, size, rmse, img_pts, floor_pts)
    print(f"saved {p}")
    if not a.no_gui:
        check_view(img, CameraCalibration.load(a.camera), rect, f"{a.camera} calibration check", img_pts)


if __name__ == "__main__":
    main()
