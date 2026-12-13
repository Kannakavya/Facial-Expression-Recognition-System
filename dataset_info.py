
import os

dataset_path = "dataset"
splits = ["train", "test"]

total_images = 0

for split in splits:
    print("\n", split.upper())

    split_path = os.path.join(dataset_path, split)

    if not os.path.exists(split_path):
        print("Folder not found:", split_path)
        continue

    for category in os.listdir(split_path):
        category_path = os.path.join(split_path, category)

        if os.path.isdir(category_path):
            count = len([
                file for file in os.listdir(category_path)
                if file.lower().endswith(
                    (".jpg", ".jpeg", ".png", ".bmp")
                )
            ])

            print(category, ":", count)
            total_images += count

print("\nTotal images:", total_images)
