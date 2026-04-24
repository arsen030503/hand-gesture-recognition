import cv2
import mediapipe as mp
import time

# 1. Initialize MediaPipe
mp_drawing = mp.solutions.drawing_utils
mp_hands = mp.solutions.hands

# 2. Connect to webcam
# 0 is usually the built-in camera. If you have multiple, try 1 or 2.
cap = cv2.VideoCapture(0)

# 3. Configure hand detection model
# static_image_mode=False - for video stream
# max_num_hands=1 - track only one hand
# min_detection_confidence=0.5 - minimum detection confidence
with mp_hands.Hands(
    static_image_mode=False,
    max_num_hands=1,
    min_detection_confidence=0.5) as hands:

    while cap.isOpened():
        success, image = cap.read()
        if not success:
            print("Failed to get frame from camera.")
            continue

        # Flip the frame so it behaves like a mirror
        image = cv2.flip(image, 1)

        # Convert BGR to RGB (MediaPipe expects RGB)
        image_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        
        # Set flag for performance
        image_rgb.flags.writeable = False
        
        # Process the frame
        results = hands.process(image_rgb)
        
        # Restore flag
        image_rgb.flags.writeable = True

        # Convert back to BGR for display
        image = cv2.cvtColor(image_rgb, cv2.COLOR_RGB2BGR)

        # 4. Отрисовка скелета руки
        if results.multi_hand_landmarks:
            for hand_landmarks in results.multi_hand_landmarks:
                # Draw landmarks and connections
                mp_drawing.draw_landmarks(
                    image,
                    hand_landmarks,
                    mp_hands.HAND_CONNECTIONS,
                    mp_drawing.DrawingSpec(color=(255, 0, 0), thickness=2, circle_radius=2), # Точки
                    mp_drawing.DrawingSpec(color=(0, 255, 0), thickness=2)) # Connections

        # 5. Display frame
        cv2.imshow('Hand Gesture Recognizer (Sprint Day 1)', image)

        # Exit on 'q' press
        if cv2.waitKey(5) & 0xFF == ord('q'):
            break

# Cleanup
cap.release()
cv2.destroyAllWindows()