# Submission Artifacts

This file lists the artifacts included for the technical submission and instructions to reproduce results.

Included files
- Source code (editable): `data_collector.py`, `train_model.py`, `realtime_recognizer.py`, `hand_tracker.py`, `image.py`
- Requirements: `requirements.txt` (pinned versions matching the virtualenv)
- Trained model weights: `gesture_classifier.pkl` (RandomForest model saved with pickle)
- Dataset: `coords_data.csv` (collected landmark coordinates used for training)
- Documentation: `README.md` and this `SUBMISSION.md`

Reproducibility instructions
1. (Optional) Activate the included virtualenv:

```bash
source ./venv_stable/bin/activate
```

2. Install dependencies (if not using the included venv):

```bash
pip install -r requirements.txt
```

3. Train the model (will produce `gesture_classifier.pkl`):

```bash
python train_model.py
```

4. Run the realtime recognizer (opens camera):

```bash
python realtime_recognizer.py
```

Notes
- The trained model `gesture_classifier.pkl` is a scikit-learn RandomForest classifier — no large binary deep-learning weights are used. The file is included in the repository root.
- The dataset `coords_data.csv` contains rows in the format: `label, x0, y0, x1, y1, ..., x20, y20` and is included in the repo.
- If you need model weights in another format (e.g., saved as joblib or converted), tell me and I will export them.

Dataset access
- The dataset is included as `coords_data.csv` in this repository. If you used an external dataset to collect samples, provide the link here and I will add instructions.

Contact
- If you want, I can also prepare a single ZIP with all submission files and a short `run.sh` wrapper to reproduce the experiment.
