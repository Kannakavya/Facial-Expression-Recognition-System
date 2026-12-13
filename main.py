
import os

DATASET_PATH = "dataset"

CATEGORIES = [
    "angry",
    "disgust",
    "fear",
    "happy",
    "neutral",
    "sad",
    "surprise"
]

IMAGE_EXTENSIONS = (".jpg", ".jpeg", ".png", ".bmp")


def check_dataset():
    print("FACIAL EXPRESSION RECOGNITION SYSTEM")
    print("------------------------------------")

    if not os.path.exists(DATASET_PATH):
        print("Dataset folder not found!")
        return

    for split in ["train", "test"]:
        split_path = os.path.join(DATASET_PATH, split)

        print(f"\n{split.upper()} DATASET")

        if not os.path.exists(split_path):
            print(f"{split} folder not found!")
            continue

        for category in CATEGORIES:
            category_path = os.path.join(split_path, category)

            if not os.path.exists(category_path):
                print(f"{category}: Folder missing")
                continue

            images = [
                file for file in os.listdir(category_path)
                if file.lower().endswith(IMAGE_EXTENSIONS)
            ]

            print(f"{category}: {len(images)} images")


if __name__ == "__main__":
    check_dataset()
