import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
import pickle
import numpy as np

# --- Settings ---
CSV_FILE = 'coords_data.csv' 
MODEL_SAVE_PATH = 'gesture_classifier.pkl'
# --- End settings ---

# Preprocessing function (Normalization)
def preprocess_landmarks(X_data):
    X_array = X_data.values 
    processed_data = []
    
    for row in X_array:
        # Extract X and Y (X - even indices, Y - odd indices)
        X_coords = row[0::2]
        Y_coords = row[1::2]
        
        # 1. Centering: make the wrist (point 0) the origin (0,0)
        X_centered = X_coords - X_coords[0]
        Y_centered = Y_coords - Y_coords[0]
        
        # 2. Scaling: divide by distance to the base of the middle finger (point 9)
        # This makes the model invariant to palm size
        distance = np.sqrt(X_centered[9]**2 + Y_centered[9]**2)
        if distance == 0: 
            distance = 1e-6
            
        X_scaled = X_centered / distance
        Y_scaled = Y_centered / distance
        
        # Reconstruct into a single 1x42 vector
        new_row = []
        for i in range(len(X_scaled)):
            new_row.extend([X_scaled[i], Y_scaled[i]])
        processed_data.append(new_row)
        
    return pd.DataFrame(processed_data)

print("1. Loading data...")
try:
    df = pd.read_csv(CSV_FILE, header=None)
    df = df.dropna()
    if df.empty:
        print("Error: CSV file is empty.")
        exit()
    print(f"   Loaded {len(df)} rows.")
except FileNotFoundError:
    print(f"Error: File '{CSV_FILE}' not found.")
    exit()

# Split labels (y) and coordinates (X)
y = df[0] 
X = df.drop(0, axis=1)

# Split into training and test sets
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)

# --- ПРИМЕНЕНИЕ НОРМАЛИЗАЦИИ ---
print("2. Normalizing data (centering and scaling)...")
X_train_processed = preprocess_landmarks(X_train)
X_test_processed = preprocess_landmarks(X_test)

# -----------------------------------------------

print("3. Training Random Forest model on processed data...")
model = RandomForestClassifier(n_estimators=100, max_depth=20, random_state=42)
model.fit(X_train_processed, y_train)
print("   Training completed.")

# -----------------------------------------------

print("\n4. Evaluating model accuracy...")
y_pred = model.predict(X_test_processed)
accuracy = accuracy_score(y_test, y_pred)
print(f"   Model accuracy: {accuracy*100:.2f}%")

print("\n--- Classification report ---")
print(classification_report(y_test, y_pred, zero_division=0))

print("\n--- Confusion matrix ---")
print(confusion_matrix(y_test, y_pred))

# -----------------------------------------------

print("\n5. Saving trained model...")
with open(MODEL_SAVE_PATH, 'wb') as f:
    pickle.dump(model, f)

print(f"   Model saved to: {MODEL_SAVE_PATH}")
print("   Update the format_landmarks function in realtime_recognizer.py if needed.")