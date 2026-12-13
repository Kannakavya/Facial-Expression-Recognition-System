
import os
import joblib

from sklearn.svm import SVC
from sklearn.metrics import accuracy_score, classification_report
from sklearn.model_selection import train_test_split

from preprocessing import load_dataset

# Expression names
CATEGORIES = [
    "angry",
    "disgust",
    "fear",
    "happy",
    "neutral",
    "sad",
    "surprise"
]

print("Loading facial expression dataset...")

# Load images and labels
X, y = load_dataset()

if len(X) == 0:
    raise ValueError("No images found. Please check your dataset folders.")

# Convert 48x48 images into 1D arrays
X = X.reshape(len(X), -1)

print("Dataset shape:", X.shape)

# Split dataset into training and testing
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

print("Training SVM model...")

# Create SVM model
model = SVC(
    kernel="rbf",
    C=5,
    gamma="scale"
)

# Train model
model.fit(X_train, y_train)

print("Training completed!")

# Predict test data
y_pred = model.predict(X_test)

# Calculate accuracy
accuracy = accuracy_score(y_test, y_pred)

print("\nModel Accuracy:", round(accuracy * 100, 2), "%")

# Display classification report
print("\nClassification Report:")
print(
    classification_report(
        y_test,
        y_pred,
        labels=list(range(len(CATEGORIES))),
        target_names=CATEGORIES,
        zero_division=0
    )
)

# Save trained model
os.makedirs("models", exist_ok=True)

joblib.dump(model, "models/svm_model.pkl")

print("\nModel saved successfully!")
print("Location: models/svm_model.pkl")
