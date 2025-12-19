import cv2
import mediapipe as mp
import numpy as np
import csv
import time

# --- Настройки ---
# 1. Задайте имя файла для сохранения данных
CSV_FILE = 'coords_data.csv'
# 2. Метка текущего собираемого жеста (0 - Кулак, 1 - Ладонь, 2 - Лайк и т.д.)
# МЕНЯЙТЕ ЭТОТ НОМЕР ПЕРЕД СБОРОМ НОВОГО ЖЕСТА!
CURRENT_LABEL = 0 
# --- Конец настроек ---

mp_drawing = mp.solutions.drawing_utils
mp_hands = mp.solutions.hands

# Создаем CSV файл и записываем заголовок
def create_csv_header(file_name):
    # Заголовок будет: LABEL, X0, Y0, X1, Y1, ..., X20, Y20
    header = ['label']
    for i in range(21):
        header.extend([f'x{i}', f'y{i}'])
    
    with open(file_name, 'w', newline='') as f:
        writer = csv.writer(f)
        writer.writerow(header)

create_csv_header(CSV_FILE)
print(f"Создан файл {CSV_FILE}. Текущая метка для сбора: {CURRENT_LABEL}")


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
        # --- Извлечение и сохранение данных ---
        # ----------------------------------------------------
        if results.multi_hand_landmarks:
            for hand_landmarks in results.multi_hand_landmarks:
                
                # 1. Рисуем скелет
                mp_drawing.draw_landmarks(image, hand_landmarks, mp_hands.HAND_CONNECTIONS)
                
                # 2. Извлекаем координаты
                row = [CURRENT_LABEL] # Первая колонка - метка
                
                # Обходим все 21 точку (0 до 20)
                for landmark in hand_landmarks.landmark:
                    # landmark.x и landmark.y - это нормализованные координаты (от 0 до 1)
                    row.extend([landmark.x, landmark.y])
                
                # 3. Сохраняем строку в CSV, если нажата клавиша S
                key = cv2.waitKey(5) & 0xFF
                if key == ord('s'):
                    with open(CSV_FILE, 'a', newline='') as f:
                        writer = csv.writer(f)
                        writer.writerow(row)
                    
                    print(f"Собрана 1 строка. Текущий жест: {CURRENT_LABEL}. Общее строк в CSV: {len(open(CSV_FILE).readlines()) - 1}")
                
        # ----------------------------------------------------

        # Инструкция на экране
        cv2.putText(image, f"LABEL: {CURRENT_LABEL}", (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2, cv2.LINE_AA)
        cv2.putText(image, "Press 'S' to save frame. Press 'q' to quit.", (10, 60), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 1, cv2.LINE_AA)

        cv2.imshow('Data Collector (Day 3)', image)

        if cv2.waitKey(5) & 0xFF == ord('q'):
            break

cap.release()
cv2.destroyAllWindows()