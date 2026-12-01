"""Live hand-sign typing: hold a sign steady and it's typed into the text box.

Keys:
  SPACE      add a space          BACKSPACE  delete last character
  C          copy text            X          clear text
  S          save to output.txt   Q / ESC    quit
"""

from __future__ import annotations

import argparse
import pickle
import subprocess
import sys
import time
from collections import Counter, deque

import cv2
import numpy as np

from common import (
    CLASSIFIER_PATH,
    DELETE,
    ROOT,
    SPACE,
    HandTracker,
    draw_hand,
    landmarks_to_features,
    open_camera,
    put_text,
)

WINDOW = "Hand Sign Typing"
PANEL_H = 220
BG = (32, 28, 26)
BOX = (245, 245, 245)
INK = (30, 30, 30)
ACCENT = (0, 200, 120)


class SignTyper:
    """Turns a stream of per-frame predictions into typed characters.

    A sign is typed once it has been the (smoothed) prediction for `hold`
    seconds. To type the same letter twice, drop your hand or change sign in
    between.
    """

    def __init__(self, hold: float, min_conf: float, window: int = 7):
        self.hold = hold
        self.min_conf = min_conf
        self.recent: deque[str | None] = deque(maxlen=window)
        self.current: str | None = None
        self.since = 0.0
        self.fired = False
        self.text = ""

    def update(self, label: str | None, conf: float, now: float) -> str | None:
        self.recent.append(label if conf >= self.min_conf else None)
        voted, n = Counter(self.recent).most_common(1)[0]
        stable = voted if n > len(self.recent) // 2 else None

        if stable != self.current:
            self.current, self.since, self.fired = stable, now, False
            return None
        if stable is None or self.fired or now - self.since < self.hold:
            return None
        self.fired = True
        self.apply(stable)
        return stable

    def apply(self, label: str):
        if label == SPACE:
            self.text += " "
        elif label == DELETE:
            self.text = self.text[:-1]
        else:
            self.text += label.upper()

    def progress(self, now: float) -> float:
        if self.current is None or self.fired:
            return 0.0
        return min(1.0, (now - self.since) / self.hold)


def wrap(text: str, max_w: int, scale: float, thick: int) -> list[str]:
    """Word-wrap text to fit max_w pixels (very long words are split)."""
    def width(s):
        return cv2.getTextSize(s, cv2.FONT_HERSHEY_SIMPLEX, scale, thick)[0][0]

    lines, line = [], ""
    for word in text.split(" "):
        trial = f"{line} {word}" if line else word
        if width(trial) <= max_w:
            line = trial
            continue
        if line:
            lines.append(line)
        line = ""
        for ch in word:  # word longer than a line: break it
            if width(line + ch) > max_w and line:
                lines.append(line)
                line = ""
            line += ch
    lines.append(line)
    return lines


def draw_panel(canvas, y0, typer: SignTyper, status: str):
    h, w = canvas.shape[:2]
    canvas[y0:] = BG
    pad = 16
    x1, y1, x2, y2 = pad, y0 + pad, w - pad, h - 40
    cv2.rectangle(canvas, (x1, y1), (x2, y2), BOX, -1)
    cv2.rectangle(canvas, (x1, y1), (x2, y2), ACCENT, 2)

    scale, thick, line_h = 1.0, 2, 38
    max_lines = max(1, (y2 - y1 - 16) // line_h)
    cursor = "|" if int(time.time() * 2) % 2 == 0 else ""
    lines = wrap(typer.text + cursor, x2 - x1 - 24, scale, thick)[-max_lines:]
    for i, line in enumerate(lines):
        cv2.putText(canvas, line, (x1 + 12, y1 + 34 + i * line_h), cv2.FONT_HERSHEY_SIMPLEX,
                    scale, INK, thick, cv2.LINE_AA)

    help_ = "SPACE space | BKSP delete | C copy | X clear | S save | Q quit"
    cv2.putText(canvas, help_, (pad, h - 14), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (190, 190, 190), 1, cv2.LINE_AA)
    if status:
        (sw, _), _ = cv2.getTextSize(status, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)
        cv2.putText(canvas, status, (w - pad - sw, h - 14), cv2.FONT_HERSHEY_SIMPLEX, 0.5, ACCENT, 1, cv2.LINE_AA)


def draw_prediction(frame, label, conf, progress, min_conf):
    if label is None:
        put_text(frame, "No hand", (20, 50), 1.0, (180, 180, 180))
        return
    shown = {SPACE: "SPACE", DELETE: "DEL"}.get(label, label.upper())
    color = ACCENT if conf >= min_conf else (0, 165, 255)
    put_text(frame, shown, (20, 80), 2.6, color, 5)
    put_text(frame, f"{conf * 100:.0f}%", (24, 115), 0.8, color)
    # hold-to-type progress bar
    x, y, bw, bh = 20, 130, 200, 12
    cv2.rectangle(frame, (x, y), (x + bw, y + bh), (60, 60, 60), -1)
    cv2.rectangle(frame, (x, y), (x + int(bw * progress), y + bh), ACCENT, -1)
    cv2.rectangle(frame, (x, y), (x + bw, y + bh), (230, 230, 230), 1)


def copy_to_clipboard(text: str) -> bool:
    cmd = {"darwin": ["pbcopy"], "win32": ["clip"]}.get(sys.platform, ["xclip", "-selection", "clipboard"])
    try:
        subprocess.run(cmd, input=text.encode(), check=True)
        return True
    except (OSError, subprocess.CalledProcessError):
        return False


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--hold", type=float, default=0.8, help="seconds to hold a sign before it's typed")
    ap.add_argument("--min-conf", type=float, default=0.7, help="minimum confidence to accept a sign (0-1)")
    ap.add_argument("--camera", type=int, default=0)
    args = ap.parse_args()

    if not CLASSIFIER_PATH.exists():
        raise SystemExit("No trained model yet. Run: python collect.py  then  python train.py")
    # Safe: this file is produced locally by train.py. Never load a .pkl from someone you don't trust.
    with CLASSIFIER_PATH.open("rb") as f:
        model = pickle.load(f)
    classes = model.classes_

    print("Loading hand tracker...", flush=True)
    tracker = HandTracker()
    print(f"Opening camera {args.camera}... (if macOS asks for camera access, click Allow;"
          " the popup may be on your other screen)", flush=True)
    cap = open_camera(args.camera)
    typer = SignTyper(args.hold, args.min_conf)
    status, status_until = "", 0.0

    cv2.namedWindow(WINDOW, cv2.WINDOW_NORMAL)
    first_frame = True
    while True:
        ok, frame = cap.read()
        if not ok:
            print("Camera stopped sending frames.")
            break
        if first_frame:
            print(f"Camera is on. Look for the '{WINDOW}' window (press Q in it to quit).", flush=True)
        frame = cv2.flip(frame, 1)
        now = time.monotonic()

        lm, hand = tracker.detect(frame)
        label, conf = None, 0.0
        if lm is not None:
            draw_hand(frame, lm)
            feats = landmarks_to_features(lm, hand, aspect=frame.shape[1] / frame.shape[0])
            probs = model.predict_proba(feats.reshape(1, -1))[0]
            i = int(np.argmax(probs))
            label, conf = str(classes[i]), float(probs[i])

        if typer.update(label, conf, now):
            status, status_until = f"typed {label}", now + 1.0

        draw_prediction(frame, label, conf, typer.progress(now), args.min_conf)

        fh, fw = frame.shape[:2]
        canvas = np.zeros((fh + PANEL_H, fw, 3), dtype=np.uint8)
        canvas[:fh] = frame
        draw_panel(canvas, fh, typer, status if now < status_until else "")
        cv2.imshow(WINDOW, canvas)
        if first_frame:  # pop the window in front of VS Code once, then let it behave normally
            cv2.setWindowProperty(WINDOW, cv2.WND_PROP_TOPMOST, 1)
            cv2.waitKey(1)
            cv2.setWindowProperty(WINDOW, cv2.WND_PROP_TOPMOST, 0)
            first_frame = False

        key = cv2.waitKey(1) & 0xFF
        if key in (27, ord("q"), ord("Q")):
            break
        elif key == 32:
            typer.apply(SPACE)
        elif key in (8, 127):
            typer.apply(DELETE)
        elif key in (ord("x"), ord("X")):
            typer.text = ""
        elif key in (ord("c"), ord("C")):
            ok = copy_to_clipboard(typer.text)
            status, status_until = ("copied to clipboard" if ok else "copy failed"), now + 1.5
        elif key in (ord("s"), ord("S")):
            out = ROOT / "output.txt"
            out.write_text(typer.text)
            status, status_until = f"saved {out.name}", now + 1.5

        if cv2.getWindowProperty(WINDOW, cv2.WND_PROP_VISIBLE) < 1:
            break

    cap.release()
    tracker.close()
    cv2.destroyAllWindows()
    if typer.text:
        print("Typed text:", typer.text)


if __name__ == "__main__":
    main()
