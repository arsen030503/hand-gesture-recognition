import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
import pickle
import numpy as np

# --- Настройки ---
CSV_FILE = 'coords_data.csv' 
MODEL_SAVE_PATH = 'gesture_classifier.pkl'
# --- Конец настроек ---

# Функция для предобработки (Нормализация)
def preprocess_landmarks(X_data):
    X_array = X_data.values 
    processed_data = []
    
    for row in X_array:
        # Извлекаем X и Y (X - четные индексы, Y - нечетные)
        X_coords = row[0::2]
        Y_coords = row[1::2]
        
        # 1. Центрирование: делаем запястье (точка 0) началом координат (0,0)
        X_centered = X_coords - X_coords[0]
        Y_centered = Y_coords - Y_coords[0]
        
        # 2. Масштабирование: делим на расстояние до основания среднего пальца (точка 9)
        # Это делает модель независимой от размера ладони
        distance = np.sqrt(X_centered[9]**2 + Y_centered[9]**2)
        if distance == 0: 
            distance = 1e-6
            
        X_scaled = X_centered / distance
        Y_scaled = Y_centered / distance
        
        # Собираем обратно в один вектор 1x42
        new_row = []
        for i in range(len(X_scaled)):
            new_row.extend([X_scaled[i], Y_scaled[i]])
        processed_data.append(new_row)
        
    return pd.DataFrame(processed_data)

print("1. Загрузка данных...")
try:
    df = pd.read_csv(CSV_FILE, header=None)
    df = df.dropna()
    if df.empty:
        print("Ошибка: CSV файл пуст.")
        exit()
    print(f"   Загружено {len(df)} строк.")
except FileNotFoundError:
    print(f"Ошибка: Файл '{CSV_FILE}' не найден.")
    exit()

# Разделение на метки (y) и координаты (X)
y = df[0] 
X = df.drop(0, axis=1)

# Разделение на обучение и тест
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)

# --- ПРИМЕНЕНИЕ НОРМАЛИЗАЦИИ ---
print("2. Нормализация данных (центрирование и масштабирование)...")
X_train_processed = preprocess_landmarks(X_train)
X_test_processed = preprocess_landmarks(X_test)

# -----------------------------------------------

print("3. Обучение модели Random Forest на улучшенных данных...")
model = RandomForestClassifier(n_estimators=100, max_depth=20, random_state=42)
model.fit(X_train_processed, y_train)
print("   Обучение завершено.")

# -----------------------------------------------

print("\n4. Оценка точности модели...")
y_pred = model.predict(X_test_processed)
accuracy = accuracy_score(y_test, y_pred)
print(f"   Новая точность модели: {accuracy*100:.2f}%")

print("\n--- Отчет о классификации ---")
print(classification_report(y_test, y_pred, zero_division=0))

print("\n--- Матрица ошибок ---")
print(confusion_matrix(y_test, y_pred))

# -----------------------------------------------

print("\n5. Сохранение улучшенной модели...")
with open(MODEL_SAVE_PATH, 'wb') as f:
    pickle.dump(model, f)

print(f"   Модель успешно сохранена в: {MODEL_SAVE_PATH}")
print("   Теперь обязательно обновите функцию format_landmarks в realtime_recognizer.py!")