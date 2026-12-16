"""Encode frames from MuJoCo at simulation time."""

import subprocess
import cv2


class Movie:
    def __init__(self, folder, task):
        self.task = task
        self.encoder = subprocess.Popen(
            [
                "ffmpeg",
                "-loglevel",
                "error",
                "-f",
                "rawvideo",
                "-pix_fmt",
                "bgr24",
                "-s",
                "896x640",
                "-r",
                "25",
                "-i",
                "-",
                "-vcodec",
                "libx264",
                "-crf",
                "17",
                "-pix_fmt",
                "yuv420p",
                "-movflags",
                "+faststart",
                str(folder / f"{task}.mp4"),
            ],
            stdin=subprocess.PIPE,
        )

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.encoder.stdin.close()
        if self.encoder.wait() and not exc[0]:
            raise RuntimeError("encoding failed")

    def write(self, frame, r, badge=""):
        title, detail = {
            "egg": (
                "EGG LIFT   /   rigid shell proxy",
                f"lift   {r['height'] * 1000:5.1f} mm     pad   {max(r['loads']):.2f} N",
            ),
            "bottle": (
                "CAP TURN   /   pre-engaged guide",
                f"turn   {r['angle'] * 57.2958:5.1f} deg     torque   {abs(r['torque']) * 1000:.1f} mNm",
            ),
            "cloth": (
                "TOWEL FOLD   /   clipped corners",
                f"edge   {r['edge'][0] * 1000:5.1f} mm     height   {r['edge'][1] * 1000:.1f} mm",
            ),
        }["cloth" if self.task == "shirt" else self.task]
        if self.task == "shirt":
            title = "SHIRT FOLD   /   clipped hem"
        img = cv2.copyMakeBorder(
            frame, 48, 48, 0, 0, cv2.BORDER_CONSTANT, value=(33, 24, 17)
        )
        for pos, text, color in [
            ((19, 31), "FULCRUM    /    SIM     " + title, (236, 245, 248)),
            ((20, 623), f"{r['t']:.2f} s    {r['phase'].upper()}", (193, 241, 93)),
            ((340, 623), detail, (236, 245, 248)),
            ((772, 31), badge, (193, 241, 93)),
        ]:
            cv2.putText(
                img, text, pos, cv2.FONT_HERSHEY_SIMPLEX, 0.59, color, 1, cv2.LINE_AA
            )
        self.encoder.stdin.write(img.tobytes())

    def finish(self, img, row, passed):
        for _ in range(25):
            self.write(img, row, "PASS" if passed else "FAIL")
