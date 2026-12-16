"""Optional hand-fixed RGB views. No depth, scene labels or object transforms."""

import cv2
import numpy as np

SIDES = ("left", "right")


def capture(renderer, data):
    views = []
    for side in SIDES:
        renderer.update_scene(data, camera=f"{side}_wrist_rgb")
        views.append(cv2.cvtColor(renderer.render(), cv2.COLOR_RGB2BGR))
    return views


def local_motion(previous, current):
    """Track texture near the jaw tips in image coordinates, including camera motion."""
    if previous is None:
        return None
    h, w = current.shape
    mask = np.zeros_like(previous)
    # This mount projects the gap to image centre. Exclude the pad silhouettes
    # below it and leave room for the optical flow window.
    y0, y1 = h // 8, 3 * h // 8
    x0, x1 = w // 4, 3 * w // 4
    mask[y0:y1, x0:x1] = 255
    start = cv2.goodFeaturesToTrack(previous, 48, 0.03, 5, mask=mask)
    if start is None or len(start) < 4:
        return None
    end, ok, _ = cv2.calcOpticalFlowPyrLK(previous, current, start, None)
    back, found, _ = cv2.calcOpticalFlowPyrLK(current, previous, end, None)
    valid = (ok & found).ravel().astype(bool)
    valid &= np.linalg.norm(back - start, axis=2).ravel() < 1.0
    x, y = end.reshape(-1, 2).T
    valid &= (x >= x0) & (x < x1) & (y >= y0) & (y < y1)
    delta = (end - start).reshape(-1, 2)[valid]
    if len(delta) < 4:
        return None
    return dict(points=len(delta), median_px=np.median(delta, axis=0).tolist())


class WristViews:
    """Sample both wrists on the same physics tick as the 20 Hz video."""

    def __init__(self, renderer):
        self.renderer = renderer
        self.previous = [None, None]

    def observe(self, data):
        images = capture(self.renderer, data)
        flow = {}
        for i, (side, image) in enumerate(zip(SIDES, images)):
            gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
            flow[side] = local_motion(self.previous[i], gray)
            self.previous[i] = gray
            cv2.putText(
                image,
                side.upper() + " WRIST",
                (12, 26),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.55,
                (235, 245, 250),
                1,
                cv2.LINE_AA,
            )
        return np.hstack(images), flow
