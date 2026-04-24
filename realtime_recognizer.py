import cv2
import numpy as np
import pickle
import time
import os

# Try to import MediaPipe legacy `solutions`; if unavailable, use the
# MediaPipe Tasks API (v0.10+) and download a small model bundle if needed.
USE_TASKS = False
try:
    import mediapipe as mp
    mp_drawing = mp.solutions.drawing_utils
    mp_hands = mp.solutions.hands
except Exception:
    USE_TASKS = True
    import mediapipe as mp  # mediapipe package root still exposes Tasks
    from mediapipe.tasks.python import vision
    import importlib
    mp_tasks = importlib.import_module('mediapipe.tasks.python')
    from mediapipe import Image, ImageFormat
    # model bundle URL (official MediaPipe model hosting)
    _MODEL_URL = "https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/1/hand_landmarker.task"
    _MODEL_FILE = "hand_landmarker.task"
    if not os.path.exists(_MODEL_FILE):
        try:
            import urllib.request
            print(f"Downloading MediaPipe hand landmarker model to '{_MODEL_FILE}'...")
            urllib.request.urlretrieve(_MODEL_URL, _MODEL_FILE)
            print("Model downloaded.")
        except Exception as e:
            print("Failed to download hand_landmarker.task:", e)
            print("Please download the model manually from MediaPipe and place it in the project root as 'hand_landmarker.task'.")
            raise
    # Create the HandLandmarker instance for video mode
    base_options = mp_tasks.BaseOptions(model_asset_path=_MODEL_FILE)
    hand_options = vision.HandLandmarkerOptions(
        base_options=base_options,
        running_mode=vision.RunningMode.VIDEO,
        num_hands=1,
        min_hand_detection_confidence=0.5,
        min_hand_presence_confidence=0.5,
        min_tracking_confidence=0.5,
    )
    hand_landmarker = vision.HandLandmarker.create_from_options(hand_options)
    # helper for drawing via simple circles (works for both APIs)

# Try importing pynput — if unavailable, continue without keyboard control
try:
    from pynput.keyboard import Key, Controller
    keyboard = Controller()
except Exception:
    Key = None
    keyboard = None

# --- Settings ---
MODEL_SAVE_PATH = 'gesture_classifier.pkl' 

GESTURE_LABELS = {
    0: "KULAK",
    1: "DVOYKA",
    2: "TROYKA",
    3: "CHETVERKA",
    4: "LADON'"
}
# --- End settings ---

# 1. Load model
if not os.path.exists(MODEL_SAVE_PATH):
    print(f"Error: model '{MODEL_SAVE_PATH}' not found. Run 'train_model.py' to create it.")
    exit(1)

try:
    with open(MODEL_SAVE_PATH, 'rb') as f:
        model = pickle.load(f)
except Exception as e:
    print(f"Error loading model: {e}")
    exit(1)

# 2. Initialize MediaPipe (legacy `solutions` objects only when available)
if not USE_TASKS:
    mp_drawing = mp.solutions.drawing_utils
    mp_hands = mp.solutions.hands

# --- IMPORTANT: Preprocessing function (same as used in training) ---
def format_landmarks(hand_landmarks):
    landmarks_list = []
    # Support both: legacy `solutions` (object with .landmark list) and
    # Tasks API (a plain list of NormalizedLandmark objects).
    if hasattr(hand_landmarks, 'landmark'):
        landmarks_iter = hand_landmarks.landmark
    else:
        landmarks_iter = hand_landmarks
    for landmark in landmarks_iter:
        landmarks_list.extend([landmark.x, landmark.y])
        
    row = np.array(landmarks_list)
    
    # Extract X and Y
    X_coords = row[0::2]
    Y_coords = row[1::2]
    
    
    X_centered = X_coords - X_coords[0]
    Y_centered = Y_coords - Y_coords[0]
    
    # 2. Scaling (relative to middle finger base - point 9)
    distance = np.sqrt(X_centered[9]**2 + Y_centered[9]**2)
    if distance == 0: distance = 1e-6
        
    X_scaled = X_centered / distance
    Y_scaled = Y_centered / distance
    
    # Reconstruct into 1x42
    final_row = []
    for i in range(len(X_scaled)):
        final_row.extend([X_scaled[i], Y_scaled[i]])
        
    return np.array([final_row])
# -------------------------------------------------------------

if not USE_TASKS:
    with mp_hands.Hands(static_image_mode=False, max_num_hands=1, min_detection_confidence=0.5) as hands:
        cap = cv2.VideoCapture(0)

        while cap.isOpened():
            success, image = cap.read()
            if not success:
                continue

            image = cv2.flip(image, 1)
            image_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
            results = hands.process(image_rgb)
            image = cv2.cvtColor(image_rgb, cv2.COLOR_RGB2BGR)

            predicted_gesture = "Hand not found"

            if results.multi_hand_landmarks:
                for hand_landmarks in results.multi_hand_landmarks:
                    mp_drawing.draw_landmarks(image, hand_landmarks, mp_hands.HAND_CONNECTIONS)
                    X_input = format_landmarks(hand_landmarks)
                    prediction = model.predict(X_input)
                    gesture_id = prediction[0]
                    predicted_gesture = GESTURE_LABELS.get(gesture_id, "UNKNOWN GESTURE")
                    print(f"DEBUG: Model sees ID: {gesture_id}")

                    if keyboard is not None:
                        if predicted_gesture == "KULAK":
                            keyboard.press(Key.media_volume_up)
                            keyboard.release(Key.media_volume_up)
                            time.sleep(0.2)
                        elif predicted_gesture == "LADON'":
                            keyboard.press(Key.media_volume_down)
                            keyboard.release(Key.media_volume_down)
                            time.sleep(0.2)

            cv2.putText(image, f"GESTURE: {predicted_gesture}", (10, 50), 
                        cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)

            cv2.imshow('Gesture Controller V2', image)

            if cv2.waitKey(5) & 0xFF == ord('q'):
                break

        cap.release()
        cv2.destroyAllWindows()
else:
    cap = cv2.VideoCapture(0)
    try:
        while cap.isOpened():
            success, image = cap.read()
            if not success:
                continue

            image = cv2.flip(image, 1)
            image_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
            mp_image = Image(ImageFormat.SRGB, image_rgb)
            timestamp_ms = int(time.time() * 1000)
            results = hand_landmarker.detect_for_video(mp_image, timestamp_ms)
            image = cv2.cvtColor(image_rgb, cv2.COLOR_RGB2BGR)

            predicted_gesture = "Hand not found"
            if getattr(results, 'hand_landmarks', None):
                for hand_landmarks in results.hand_landmarks:
                    # draw simple landmarks
                    h, w, _ = image.shape
                    for lm in hand_landmarks:
                        x_px = int(lm.x * w)
                        y_px = int(lm.y * h)
                        cv2.circle(image, (x_px, y_px), 3, (0, 255, 0), -1)

                    X_input = format_landmarks(hand_landmarks)
                    prediction = model.predict(X_input)
                    gesture_id = prediction[0]
                    predicted_gesture = GESTURE_LABELS.get(gesture_id, "UNKNOWN GESTURE")
                    print(f"DEBUG: Model sees ID: {gesture_id}")

                    if keyboard is not None:
                        if predicted_gesture == "KULAK":
                            keyboard.press(Key.media_volume_up)
                            keyboard.release(Key.media_volume_up)
                            time.sleep(0.2)
                        elif predicted_gesture == "LADON'":
                            keyboard.press(Key.media_volume_down)
                            keyboard.release(Key.media_volume_down)
                            time.sleep(0.2)

            cv2.putText(image, f"GESTURE: {predicted_gesture}", (10, 50), 
                        cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
            cv2.imshow('Gesture Controller V2', image)

            if cv2.waitKey(5) & 0xFF == ord('q'):
                break
    finally:
        cap.release()
        cv2.destroyAllWindows()