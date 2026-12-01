"""Record training samples of your hand signs.

Show a sign to the camera, then press its key:
  a-z / 0-9    record that letter or digit
  SPACE        record your "space" gesture
  BACKSPACE    record your "delete" gesture
  ESC          save and quit

Each press records a burst of samples. Record each sign 2-3 times, moving your
hand a little (angle, distance, position) so the model learns variations.
"""

from __future__ import annotations

import argparse
import csv
import time
from collections import Counter

import cv2

from common import (
    DATA_DIR,
    DATA_PATH,
    DELETE,
    SPACE,
    HandTracker,
    draw_hand,
    open_camera,
    put_text,
)

WINDOW = "Collect hand signs  (ESC to quit)"


def key_to_label(key: int) -> str | None:
    if key == 32:
        return SPACE
    if key in (8, 127):
        return DELETE
    ch = chr(key).lower() if 0 <= key < 256 else ""
    if ch.isalnum() and ch.isascii():
        return ch
    return None


def load_counts() -> Counter:
    counts: Counter = Counter()
    if DATA_PATH.exists():
        with DATA_PATH.open() as f:
            for row in csv.reader(f):
                if row:
                    counts[row[0]] += 1
    return counts


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--samples", type=int, default=120, help="samples per key press (default 120)")
    ap.add_argument("--delay", type=float, default=1.0, help="seconds to get ready after pressing a key")
    ap.add_argument("--camera", type=int, default=0)
    args = ap.parse_args()

    DATA_DIR.mkdir(parents=True, exist_ok=True)
    counts = load_counts()
    tracker = HandTracker()
    cap = open_camera(args.camera)

    label, start_at, taken = None, 0.0, 0
    with DATA_PATH.open("a", newline="") as f:
        writer = csv.writer(f)
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            frame = cv2.flip(frame, 1)  # mirror, like a selfie
            lm, hand = tracker.detect(frame)
            if lm is not None:
                draw_hand(frame, lm)

            now = time.monotonic()
            if label is not None:
                if now < start_at:
                    put_text(frame, f"Get ready: '{label}' in {start_at - now:.1f}s", (20, 40), 0.9, (0, 200, 255))
                elif lm is None:
                    put_text(frame, f"Recording '{label}' - no hand visible!", (20, 40), 0.9, (0, 0, 255))
                else:
                    aspect = frame.shape[1] / frame.shape[0]
                    writer.writerow([label, hand, f"{aspect:.4f}", *(f"{v:.5f}" for v in lm.flatten())])
                    taken += 1
                    counts[label] += 1
                    put_text(frame, f"Recording '{label}'  {taken}/{args.samples}", (20, 40), 0.9, (0, 0, 255))
                    if taken >= args.samples:
                        f.flush()
                        label = None
            else:
                put_text(frame, "Show a sign, then press its key (a-z, 0-9, SPACE, BACKSPACE)", (20, 40), 0.65)

            summary = "  ".join(f"{k}:{v}" for k, v in sorted(counts.items()))
            y = frame.shape[0] - 20
            for i in range(0, len(summary), 90):  # wrap long summaries
                put_text(frame, summary[i : i + 90], (20, y), 0.5)
                y -= 22

            cv2.imshow(WINDOW, frame)
            key = cv2.waitKey(1) & 0xFF
            if key == 27:  # ESC
                break
            if key != 255 and label is None:
                new_label = key_to_label(key)
                if new_label:
                    label, start_at, taken = new_label, now + args.delay, 0

    cap.release()
    tracker.close()
    cv2.destroyAllWindows()
    print(f"Saved samples to {DATA_PATH}")
    print("Counts:", dict(sorted(counts.items())))
    print("Next: python train.py")


if __name__ == "__main__":
    main()
