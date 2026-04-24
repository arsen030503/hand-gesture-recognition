import cv2
import mediapipe as mp
import numpy as np
import csv
import time

# --- Settings ---
# 1. Set the filename to save collected data
CSV_FILE = 'coords_data.csv'
# 2. Label for the gesture being collected (0 - Fist, 1 - Palm, 2 - Two, etc.)
# CHANGE THIS NUMBER BEFORE COLLECTING A NEW GESTURE!
CURRENT_LABEL = 0 
# --- End settings ---

mp_drawing = mp.solutions.drawing_utils
mp_hands = mp.solutions.hands

# Create CSV file and write header
def create_csv_header(file_name):
    # Header will be: label, x0, y0, x1, y1, ..., x20, y20
    header = ['label']
    for i in range(21):
        header.extend([f'x{i}', f'y{i}'])
    
    with open(file_name, 'w', newline='') as f:
        writer = csv.writer(f)
        writer.writerow(header)

create_csv_header(CSV_FILE)
print(f"Created file {CSV_FILE}. Current collection label: {CURRENT_LABEL}")


with mp_hands.Hands(
    static_image_mode=False,
    max_num_hands=1,
    min_detection_confidence=0.5) as hands:

    cap = cv2.VideoCapture(0)
    
    while cap.isOpened():
        success, image = cap.read()
        if not success:
            continue
        
        image = cv2.flip(image, 1)
        image_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        image_rgb.flags.writeable = False
        results = hands.process(image_rgb)
        image_rgb.flags.writeable = True
        image = cv2.cvtColor(image_rgb, cv2.COLOR_RGB2BGR)

        # ----------------------------------------------------
        # --- Extract and save data ---
        # ----------------------------------------------------
        if results.multi_hand_landmarks:
            for hand_landmarks in results.multi_hand_landmarks:
                
                # 1. Draw skeleton
                mp_drawing.draw_landmarks(image, hand_landmarks, mp_hands.HAND_CONNECTIONS)
                
                # 2. Extract coordinates
                row = [CURRENT_LABEL]  # First column is the label
                
                # Iterate over all 21 landmarks (0..20)
                for landmark in hand_landmarks.landmark:
                    # landmark.x and landmark.y are normalized coordinates (0..1)
                    row.extend([landmark.x, landmark.y])
                
                # 3. Save row to CSV when 's' is pressed
                key = cv2.waitKey(5) & 0xFF
                if key == ord('s'):
                    with open(CSV_FILE, 'a', newline='') as f:
                        writer = csv.writer(f)
                        writer.writerow(row)
                    
                    print(f"Saved 1 row. Current gesture: {CURRENT_LABEL}. Total rows in CSV: {len(open(CSV_FILE).readlines()) - 1}")
                
        # ----------------------------------------------------

        # On-screen instructions
        cv2.putText(image, f"LABEL: {CURRENT_LABEL}", (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2, cv2.LINE_AA)
        cv2.putText(image, "Press 'S' to save frame. Press 'q' to quit.", (10, 60), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 1, cv2.LINE_AA)

        cv2.imshow('Data Collector (Day 3)', image)

        if cv2.waitKey(5) & 0xFF == ord('q'):
            break

cap.release()
cv2.destroyAllWindows()