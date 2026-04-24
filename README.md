# Hand Gesture Recognition

This repository contains scripts for collecting hand landmark data, training a gesture classifier, and running a realtime gesture recognizer using MediaPipe and scikit-learn.

Prerequisites
- macOS (camera permissions may be required)
- Python 3.10+ (this project uses a virtualenv `venv_stable` included)

Recommended quick setup (from project root):

```bash
# activate the bundled venv (optional)
source ./venv_stable/bin/activate

# install dependencies
pip install -r requirements.txt

# collect data (edit CURRENT_LABEL in data_collector.py before recording)
python data_collector.py

# train model (creates gesture_classifier.pkl)
python train_model.py

# run realtime recognizer (will open camera window)
python realtime_recognizer.py
```

Files
- `data_collector.py` — collect landmark coordinates and save to `coords_data.csv` (press `s` to save a frame)
- `train_model.py` — trains a RandomForest classifier and saves `gesture_classifier.pkl`
- `realtime_recognizer.py` — loads the model and runs realtime inference with MediaPipe; optional keyboard control via `pynput`

Notes
- If `pynput` is not installed, keyboard control actions will be skipped; install `pynput` to enable media key actions.
- On macOS you may need to allow camera access and Accessibility permissions for media key control.
- If you change preprocessing in training, make sure `format_landmarks` in `realtime_recognizer.py` matches.

Contact
If you want, I can run the recognizer now to verify everything works, or create a `requirements.txt` with pinned versions.
