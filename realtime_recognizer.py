import cv2
import mediapipe as mp
import numpy as np
import pickle
import time
from pynput.keyboard import Key, Controller

keyboard = Controller()

MODEL_SAVE_PATH = 'gesture_classifier.pkl'

GESTURE_LABELS = {
    0: "FIST",
    1: "HAND",
    2: "TWO FINGERS",
    3: "THREE FINGERS",
    4: "FOUR FINGERS"
}

GESTURE_ACTIONS = {
    "FIST":          "Alt+Tab  (Switch Window)",
    "HAND":          "Shutdown PC",
    "TWO FINGERS":   "Volume UP",
    "THREE FINGERS": "Volume DOWN",
    "FOUR FINGERS":  "Play / Pause"
}

SHUTDOWN_HOLD_FRAMES = 60
shutdown_counter = 0
COOLDOWN = 0.5
last_action_time = 0

with open(MODEL_SAVE_PATH, 'rb') as f:
    model = pickle.load(f)

mp_drawing = mp.solutions.drawing_utils
mp_hands = mp.solutions.hands

def format_landmarks(hand_landmarks):
    landmarks_list = []
    for landmark in hand_landmarks.landmark:
        landmarks_list.extend([landmark.x, landmark.y])
    row = np.array(landmarks_list)
    X_coords = row[0::2]
    Y_coords = row[1::2]
    X_centered = X_coords - X_coords[0]
    Y_centered = Y_coords - Y_coords[0]
    distance = np.sqrt(X_centered[9]**2 + Y_centered[9]**2)
    if distance == 0:
        distance = 1e-6
    X_scaled = X_centered / distance
    Y_scaled = Y_centered / distance
    final_row = []
    for i in range(len(X_scaled)):
        final_row.extend([X_scaled[i], Y_scaled[i]])
    return np.array([final_row])

def execute_command(gesture, now):
    global last_action_time, shutdown_counter
    if gesture == "FIST":
        if now - last_action_time > COOLDOWN:
            keyboard.press(Key.alt)
            keyboard.press(Key.tab)
            time.sleep(0.1)
            keyboard.release(Key.tab)
            keyboard.release(Key.alt)
            last_action_time = now
    elif gesture == "TWO FINGERS":
        if now - last_action_time > COOLDOWN:
            keyboard.press(Key.media_volume_up)
            keyboard.release(Key.media_volume_up)
            last_action_time = now
    elif gesture == "THREE FINGERS":
        if now - last_action_time > COOLDOWN:
            keyboard.press(Key.media_volume_down)
            keyboard.release(Key.media_volume_down)
            last_action_time = now
    elif gesture == "FOUR FINGERS":
        if now - last_action_time > COOLDOWN:
            keyboard.press(Key.media_play_pause)
            keyboard.release(Key.media_play_pause)
            last_action_time = now
    elif gesture == "HAND":
        shutdown_counter += 1
        if shutdown_counter >= SHUTDOWN_HOLD_FRAMES:
            import subprocess, platform
            if platform.system() == "Darwin":
                subprocess.run(["shutdown", "-h", "now"])
        return
    if gesture != "HAND":
        shutdown_counter = 0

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
        predicted_gesture = None
        display_text = "Ruka ne naidena"
        if results.multi_hand_landmarks:
            for hand_landmarks in results.multi_hand_landmarks:
                mp_drawing.draw_landmarks(image, hand_landmarks, mp_hands.HAND_CONNECTIONS)
                X_input = format_landmarks(hand_landmarks)
                prediction = model.predict(X_input)
                gesture_id = prediction[0]
                predicted_gesture = GESTURE_LABELS.get(gesture_id, "UNKNOWN")
                execute_command(predicted_gesture, time.time())
                if predicted_gesture != "HAND":
                    shutdown_counter = 0
                action_desc = GESTURE_ACTIONS.get(predicted_gesture, "")
                display_text = f"{predicted_gesture}: {action_desc}"
        else:
            shutdown_counter = 0
        cv2.rectangle(image, (0, 0), (640, 70), (0, 0, 0), -1)
        cv2.putText(image, display_text, (10, 45), cv2.FONT_HERSHEY_SIMPLEX, 0.85, (0, 255, 0), 2)
        if predicted_gesture == "HAND" and shutdown_counter > 0:
            progress = int((shutdown_counter / SHUTDOWN_HOLD_FRAMES) * 400)
            cv2.rectangle(image, (10, 80), (10 + progress, 110), (0, 0, 255), -1)
            cv2.rectangle(image, (10, 80), (410, 110), (255, 255, 255), 2)
            cv2.putText(image, "Hold to SHUTDOWN...", (12, 105), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1)
        cv2.imshow('Gesture Controller V3', image)
        if cv2.waitKey(5) & 0xFF == ord('q'):
            break
    cap.release()
    cv2.destroyAllWindows()