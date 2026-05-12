import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, classification_report
import tensorflow as tf
from tensorflow.keras import layers, models

def generate_mock_data(n_samples=1000):
    """Generates synthetic geospatial and environmental data."""
    # Environmental features: Temp, Precip, Soil Moisture, NDVI
    X_env = np.random.rand(n_samples, 4)
    # Target: 0 (No Risk), 1 (Risk)
    y = (X_env[:, 0] * 0.5 + X_env[:, 1] * -0.3 + X_env[:, 2] * -0.4 + X_env[:, 3] * -0.6 + np.random.rand(n_samples) * 0.1 > -0.4).astype(int)

    # Satellite-like imagery data (e.g., 32x32 patches with 3 bands)
    X_img = np.random.rand(n_samples, 32, 32, 3)

    return X_env, X_img, y

def train_random_forest(X, y):
    print("Training Random Forest model...")
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    rf = RandomForestClassifier(n_estimators=100, random_state=42)
    rf.fit(X_train, y_train)
    y_pred = rf.predict(X_test)
    print(f"Random Forest Accuracy: {accuracy_score(y_test, y_pred):.2f}")
    return rf

def create_cnn_model(input_shape):
    model = models.Sequential([
        layers.Conv2D(32, (3, 3), activation='relu', input_shape=input_shape),
        layers.MaxPooling2D((2, 2)),
        layers.Conv2D(64, (3, 3), activation='relu'),
        layers.MaxPooling2D((2, 2)),
        layers.Flatten(),
        layers.Dense(64, activation='relu'),
        layers.Dense(1, activation='sigmoid')
    ])
    model.compile(optimizer='adam', loss='binary_crossentropy', metrics=['accuracy'])
    return model

def train_cnn(X_img, y):
    print("Training CNN model...")
    X_train, X_test, y_train, y_test = train_test_split(X_img, y, test_size=0.2, random_state=42)
    model = create_cnn_model((32, 32, 3))
    model.fit(X_train, y_train, epochs=5, batch_size=32, verbose=0)
    loss, acc = model.evaluate(X_test, y_test, verbose=0)
    print(f"CNN Accuracy: {acc:.2f}")
    return model

if __name__ == "__main__":
    X_env, X_img, y = generate_mock_data()

    # Train RF
    rf_model = train_random_forest(X_env, y)

    # Train CNN
    cnn_model = train_cnn(X_img, y)

    print("\nModel training demonstration complete.")
