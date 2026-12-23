"""Lightweight macOS Cocoa live preview window for offscreen simulations (e.g. LIBERO).

Watches an atomically updated JPEG frame file (e.g. `/tmp/fulcrum_libero_live.jpg`) and
displays it in real time at ~30 FPS without ever interfering with the MCP server's stdio stream.
"""

from __future__ import annotations

import argparse
from pathlib import Path
import time

import cv2
import numpy as np


def main() -> int:
    parser = argparse.ArgumentParser(description="Live desktop preview window for Fulcrum/LIBERO frames")
    parser.add_argument("--frame-path", default="/tmp/fulcrum_libero_live.jpg")
    parser.add_argument("--title", default="Fulcrum Live Robot View")
    args = parser.parse_args()

    path = Path(args.frame_path)
    cv2.namedWindow(args.title, cv2.WINDOW_NORMAL)
    cv2.resizeWindow(args.title, 820, 460)

    placeholder = np.full((420, 770, 3), 20, dtype=np.uint8)
    cv2.putText(
        placeholder,
        "Fulcrum Live View - waiting for active robot task...",
        (55, 215),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.75,
        (220, 230, 240),
        2,
        cv2.LINE_AA,
    )
    cv2.imshow(args.title, placeholder)

    last_mtime = 0.0
    try:
        while True:
            if path.is_file():
                try:
                    mtime = path.stat().st_mtime
                    if mtime != last_mtime:
                        img = cv2.imread(str(path))
                        if img is not None:
                            cv2.imshow(args.title, img)
                            last_mtime = mtime
                except OSError:
                    pass
            key = cv2.waitKey(33) & 0xFF
            if key in (27, ord("q")):
                break
            time.sleep(0.005)
    finally:
        cv2.destroyAllWindows()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
