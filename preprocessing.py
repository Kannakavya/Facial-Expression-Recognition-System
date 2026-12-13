
import os
import cv2
import numpy as np

DATASET_PATH = "dataset/train"

CATEGORIES = [
    "angry",
    "disgust",
    "fear",
    "happy",
    "neutral",
    "sad",
    "surprise"
]

IMAGE_SIZE = 48


def load_dataset():

    images = []
    labels = []

    for label, category in enumerate(CATEGORIES):

        folder_path = os.path.join(DATASET_PATH, category)

        if not os.path.exists(folder_path):
            print("Folder not found:", folder_path)
            continue

        print("Loading:", category)

        for filename in os.listdir(folder_path):

            image_path = os.path.join(folder_path, filename)

            image = cv2.imread(image_path)

            if image is None:
                continue

            # Convert color image to grayscale
            image = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)

            # Resize image
            image = cv2.resize(image, (IMAGE_SIZE, IMAGE_SIZE))

            # Normalize pixel values between 0 and 1
            image = image / 255.0

            images.append(image)
            labels.append(label)

    X = np.array(images, dtype=np.float32)
    y = np.array(labels, dtype=np.int64)

    return X, y


if __name__ == "__main__":

    X, y = load_dataset()

    print("\nDataset Loaded Successfully!")

    print("Images shape:", X.shape)
    print("Labels shape:", y.shape)

    print("Number of images:", len(X))
    print("Number of labels:", len(y))
