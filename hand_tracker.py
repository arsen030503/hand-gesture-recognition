import cv2
import mediapipe as mp
import time

# 1. Инициализация MediaPipe
mp_drawing = mp.solutions.drawing_utils
mp_hands = mp.solutions.hands

# 2. Подключение к веб-камере
# 0 - это обычно встроенная камера. Если у вас несколько, попробуйте 1 или 2.
cap = cv2.VideoCapture(0)

# 3. Настройка модели распознавания рук
# static_image_mode=False - для видеопотока
# max_num_hands=1 - отслеживать только одну руку
# min_detection_confidence=0.5 - минимальная уверенность детектора
with mp_hands.Hands(
    static_image_mode=False,
    max_num_hands=1,
    min_detection_confidence=0.5) as hands:

    while cap.isOpened():
        success, image = cap.read()
        if not success:
            print("Не удалось получить кадр с камеры.")
            continue

        # Отражение кадра, чтобы рука была слева, когда вы видите себя в зеркале
        image = cv2.flip(image, 1)

        # Конвертация BGR в RGB (MediaPipe работает в RGB)
        image_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        
        # Установка флага для оптимизации
        image_rgb.flags.writeable = False
        
        # Обработка кадра
        results = hands.process(image_rgb)
        
        # Возвращаем флаг обратно
        image_rgb.flags.writeable = True

        # Конвертация обратно в BGR для отображения
        image = cv2.cvtColor(image_rgb, cv2.COLOR_RGB2BGR)

        # 4. Отрисовка скелета руки
        if results.multi_hand_landmarks:
            for hand_landmarks in results.multi_hand_landmarks:
                # Рисуем все точки и соединения
                mp_drawing.draw_landmarks(
                    image,
                    hand_landmarks,
                    mp_hands.HAND_CONNECTIONS,
                    mp_drawing.DrawingSpec(color=(255, 0, 0), thickness=2, circle_radius=2), # Точки
                    mp_drawing.DrawingSpec(color=(0, 255, 0), thickness=2)) # Соединения

        # 5. Отображение кадра
        cv2.imshow('Hand Gesture Recognizer (Sprint Day 1)', image)

        # Выход по нажатию 'q'
        if cv2.waitKey(5) & 0xFF == ord('q'):
            break

# Очистка
cap.release()
cv2.destroyAllWindows()