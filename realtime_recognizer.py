import cv2
import mediapipe as mp
import numpy as np
import pickle
import time
from pynput.keyboard import Key, Controller

# Инициализация контроллера клавиатуры
keyboard = Controller()

# --- Настройки ---
MODEL_SAVE_PATH = 'gesture_classifier.pkl' 

GESTURE_LABELS = {
    0: "KULAK",      
    1: "LADON'",    
    2: "DVOYKA",     
    3: "TROYKA",     
    4: "CHETVERKA"   
}
# --- Конец настроек ---

# 1. Загрузка модели
with open(MODEL_SAVE_PATH, 'rb') as f:
    model = pickle.load(f)

# 2. Инициализация MediaPipe
mp_drawing = mp.solutions.drawing_utils
mp_hands = mp.solutions.hands

# --- ВАЖНО: НОВАЯ ФУНКЦИЯ ОБРАБОТКИ (ТАКАЯ ЖЕ КАК В ОБУЧЕНИИ) ---
def format_landmarks(hand_landmarks):
    landmarks_list = []
    for landmark in hand_landmarks.landmark:
        landmarks_list.extend([landmark.x, landmark.y])
        
    row = np.array(landmarks_list)
    
    # Извлекаем X и Y
    X_coords = row[0::2]
    Y_coords = row[1::2]
    
    # 1. Центрирование (относительно запястья - точка 0)
    X_centered = X_coords - X_coords[0]
    Y_centered = Y_coords - Y_coords[0]
    
    # 2. Масштабирование (относительно среднего пальца - точка 9)
    distance = np.sqrt(X_centered[9]**2 + Y_centered[9]**2)
    if distance == 0: distance = 1e-6
        
    X_scaled = X_centered / distance
    Y_scaled = Y_centered / distance
    
    # Собираем обратно в 1x42
    final_row = []
    for i in range(len(X_scaled)):
        final_row.extend([X_scaled[i], Y_scaled[i]])
        
    return np.array([final_row])
# -------------------------------------------------------------

with mp_hands.Hands(static_image_mode=False, max_num_hands=1, min_detection_confidence=0.5) as hands:
    cap = cv2.VideoCapture(0)
    
    while cap.isOpened():
        success, image = cap.read()
        if not success: continue

        image = cv2.flip(image, 1)
        image_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        results = hands.process(image_rgb)
        image = cv2.cvtColor(image_rgb, cv2.COLOR_RGB2BGR)
        
        predicted_gesture = "Ruka ne naidena"

        if results.multi_hand_landmarks:
            for hand_landmarks in results.multi_hand_landmarks:
                mp_drawing.draw_landmarks(image, hand_landmarks, mp_hands.HAND_CONNECTIONS)
                
                # Используем новую нормализацию
                X_input = format_landmarks(hand_landmarks)
                
                # Предсказание
                prediction = model.predict(X_input)
                gesture_id = prediction[0]
                predicted_gesture = GESTURE_LABELS.get(gesture_id, "NEIZVESTNYY ZHEST")
                
                
                # ДОБАВЬТЕ ЭТУ СТРОКУ:
                print(f"DEBUG: Model sees ID: {gesture_id}") 
                
                predicted_gesture = GESTURE_LABELS.get(gesture_id, "NEIZVESTNYY ZHEST")
                # Логика управления (пример)
                if predicted_gesture == "KULAK":
                    keyboard.press(Key.media_volume_up)
                    keyboard.release(Key.media_volume_up)
                    time.sleep(0.2)
                elif predicted_gesture == "LADON'":
                    keyboard.press(Key.media_volume_down)
                    keyboard.release(Key.media_volume_down)
                    time.sleep(0.2)

        cv2.putText(image, f"ZHEST: {predicted_gesture}", (10, 50), 
                    cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)

        cv2.imshow('Gesture Controller V2', image)

        if cv2.waitKey(5) & 0xFF == ord('q'):
            break

cap.release()
cv2.destroyAllWindows()