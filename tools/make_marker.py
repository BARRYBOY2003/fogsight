"""Make a printable ArUco marker for a helmet.

    python tools/make_marker.py --helmet H1        # -> markers/helmet-H1-id7.png

Print it 12-15 cm wide on matte paper, stick it flat on TOP of the helmet
(the cameras are mounted high and look down). Keep the white border.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from fogsight.common import ROOT, load_config  # noqa: E402


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config")
    ap.add_argument("--helmet", default="H1")
    ap.add_argument("--pixels", type=int, default=800)
    a = ap.parse_args()
    cfg = load_config(a.config)
    mid = int(cfg["helmets"][a.helmet]["aruco_id"])
    d = cv2.aruco.getPredefinedDictionary(getattr(cv2.aruco, cfg["settings"]["aruco_dict"]))
    m = cv2.aruco.generateImageMarker(d, mid, a.pixels)
    pad = a.pixels // 6
    img = np.full((a.pixels + 2 * pad + 60, a.pixels + 2 * pad), 255, np.uint8)
    img[pad:pad + a.pixels, pad:pad + a.pixels] = m
    cv2.putText(img, f"FogSight helmet {a.helmet}  |  ArUco {cfg['settings']['aruco_dict']} id {mid}",
                (pad, a.pixels + pad + 45), cv2.FONT_HERSHEY_SIMPLEX, 0.8, 0, 2)
    out = ROOT / "markers" / f"helmet-{a.helmet}-id{mid}.png"
    out.parent.mkdir(exist_ok=True)
    cv2.imwrite(str(out), img)
    print(f"saved {out}  (print 12-15 cm wide, keep the white border)")


if __name__ == "__main__":
    main()
