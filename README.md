# Hand Sign Recognition

Show your hand to the MacBook camera and it recognizes ASL fingerspelling letters
(A–Z), typing them into a text box in the app.

How it works: MediaPipe finds 21 points on your hand each frame, and a small
neural network decides which letter they make. Hold a sign steady for about a
second and it gets typed.

The model comes pre-trained on the open
[ASLNow! fingerspelling dataset](https://huggingface.co/datasets/sid220/asl-now-fingerspelling)
(MIT license, ~2,100 samples from several people). You can add your own
samples on top to make it more accurate for your hand.

## Setup

Needs Python 3.12 (MediaPipe doesn't support every newer Python yet) and a webcam.

```bash
git clone https://github.com/pianphatikul-pho/Hand-Sign-Recognition.git
cd Hand-Sign-Recognition
python3.12 -m venv .venv
.venv/bin/pip install -r requirements.txt

# get the open ASL dataset (~10 MB) and train the model (a few seconds)
git clone --depth 1 https://huggingface.co/datasets/sid220/asl-now-fingerspelling datasets/asl-now
.venv/bin/python import_dataset.py
.venv/bin/python train.py
```

The first run also downloads MediaPipe's hand model (~8 MB) into `models/`.

## Run

```bash
.venv/bin/python app.py
```

- Hold a sign until the green bar fills, and it's typed.
- To type the same letter twice (`LL`), drop your hand or change sign between them.
- Keyboard: `SPACE` space, `BACKSPACE` delete, `C` copy text, `X` clear,
  `S` save to `output.txt`, `Q`/`ESC` quit. Click the camera window first so it
  receives your keys.

Options: `--hold 0.6` types faster, `--min-conf 0.8` is stricter, and `--camera 1`
picks another camera. Use that last one if your iPhone (Continuity Camera) opens
instead of the MacBook camera.

**Camera permission:** macOS asks whether your terminal app (VS Code, Terminal…)
can use the camera. Allow it. If nothing happens, turn it on in System Settings →
Privacy & Security → Camera, then fully quit and reopen that app.

## Improve accuracy with your own samples (optional)

If some letters are often wrong, or you want "space" / "delete" gestures:

```bash
.venv/bin/python collect.py
```

Make a sign with one hand and press its key with the other:

| Key | Records |
|---|---|
| `a`–`z`, `0`–`9` | that letter / digit |
| `SPACE` | your "space" gesture (e.g. open flat palm) |
| `BACKSPACE` | your "delete" gesture (e.g. thumbs down) |
| `ESC` | save and quit |

Each press records 120 samples (~4 seconds). Record a sign 2–3 times, moving your
hand a little. Then retrain (takes a few seconds):

```bash
.venv/bin/python train.py
```

Training uses every file in `data/`: `asl_now.csv` (the dataset) plus
`my_signs.csv` (your samples).

## Files

| File | What it does |
|---|---|
| `app.py` | live camera + typing window |
| `collect.py` | records your own sign samples |
| `import_dataset.py` | converts the ASLNow! dataset into `data/asl_now.csv` |
| `train.py` | trains the classifier into `models/sign_classifier.pkl` |
| `common.py` | shared hand tracking and feature code |

## Notes

- ASL `J` and `Z` use movement. This app sees still poses, so it learned the
  final position of those letters.
- Held-out accuracy on the dataset is about 95%. It'll likely be lower on your
  hand at first. Recording a few samples of the letters it gets wrong fixes that.
- Dataset credit: ASLNow! by sid220, MIT License. Hand tracking:
  [MediaPipe](https://github.com/google-ai-edge/mediapipe) by Google, Apache 2.0.

## License

MIT, see [LICENSE](LICENSE).
