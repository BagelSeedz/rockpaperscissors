import math
import csv
import joblib

from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report

classifier = joblib.load("gesture_classifier.joblib")

def extract_features(landmarks):
    wrist = landmarks[0]
    middle_mcp = landmarks[9]

    # Distance from wrist to middle finger knuckle
    scale = math.sqrt(
        (middle_mcp.x - wrist.x) ** 2 +
        (middle_mcp.y - wrist.y) ** 2
    )

    if scale < 1e-6:
        return None

    features = []

    for landmark in landmarks:
        features.extend([
            (landmark.x - wrist.x) / scale,
            (landmark.y - wrist.y) / scale,
            (landmark.z - wrist.z) / scale
        ])

    return features

def train():
    X = []
    y = []

    with open("gesture_data.csv", "r") as file:
        reader = csv.reader(file)

        for row in reader:
            X.append([float(value) for value in row[:-1]])
            y.append(row[-1])

    # Split data into training and testing
    X_train, X_test, y_train, y_test = train_test_split(
        X, y,
        test_size=0.2,
        random_state=42,
        stratify=y
    )

    # Create and train classifier
    model = RandomForestClassifier(
        n_estimators=100,
        random_state=42
    )

    model.fit(X_train, y_train)

    # Evaluate
    predictions = model.predict(X_test)

    print(classification_report(y_test, predictions))

    # Save trained classifier
    joblib.dump(model, "gesture_classifier.joblib")

def classify(landmarks):
    features = extract_features(landmarks)

    if features is not None:
        gesture = classifier.predict([features])[0]
        return gesture

if __name__ == "__main__":
    train()