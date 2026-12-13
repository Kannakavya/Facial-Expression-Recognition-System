
import os
import matplotlib.pyplot as plt
from PIL import Image

dataset_path = "dataset/train"

categories = [
    "angry", "disgust", "fear", "happy",
    "neutral", "sad", "surprise"
]

plt.figure(figsize=(12, 8))

for index, category in enumerate(categories):
    folder = os.path.join(dataset_path, category)

    if not os.path.exists(folder):
        print("Missing folder:", folder)
        continue

    images = [
        file for file in os.listdir(folder)
        if file.lower().endswith(
            (".jpg", ".jpeg", ".png", ".bmp")
        )
    ]

    if not images:
        print("No images in:", category)
        continue

    image_path = os.path.join(folder, images[0])
    image = Image.open(image_path)

    plt.subplot(2, 4, index + 1)
    plt.imshow(image, cmap="gray")
    plt.title(category)
    plt.axis("off")

plt.tight_layout()
plt.show()
