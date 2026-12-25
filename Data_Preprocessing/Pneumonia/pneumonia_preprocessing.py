import os

dataset_path = r"C:\Users\patel\OneDrive\Desktop\Msc-2\BrainyBeam\Multi-Disease Prediction System\datasets\Pneumonia process\PNEUMONIA\chest_xray"

splits = ["train", "test", "val"]

for split in splits:
    split_path = os.path.join(dataset_path, split)

    print(f"\n{split.upper()} DATASET")

    for class_name in os.listdir(split_path):
        class_path = os.path.join(split_path, class_name)

        if os.path.isdir(class_path):
            images = [
                file for file in os.listdir(class_path)
                if file.lower().endswith((".jpg", ".jpeg", ".png"))
            ]

            print(f"{class_name}: {len(images)} images")

import os
from PIL import Image

dataset_path = r"C:\Users\patel\OneDrive\Desktop\Msc-2\BrainyBeam\Multi-Disease Prediction System\datasets\Pneumonia process\PNEUMONIA\chest_xray"

splits = ["train", "test", "val"]
classes = ["NORMAL", "PNEUMONIA"]

for split in splits:
    print(f"\n===== {split.upper()} =====")

    for class_name in classes:
        folder = os.path.join(dataset_path, split, class_name)

        total = 0
        corrupted = 0
        modes = {}
        dimensions = {}

        for file in os.listdir(folder):
            if file.lower().endswith((".jpg", ".jpeg", ".png")):
                total += 1
                path = os.path.join(folder, file)

                try:
                    with Image.open(path) as img:
                        img.verify()

                    with Image.open(path) as img:
                        modes[img.mode] = modes.get(img.mode, 0) + 1
                        dimensions[img.size] = dimensions.get(img.size, 0) + 1

                except Exception:
                    corrupted += 1

        print(f"\n{class_name}")
        print("Total Images:", total)
        print("Image Modes:", modes)
        print("Different Dimensions:", len(dimensions))
        print("Sample Dimensions:", list(dimensions.items())[:10])
        print("Corrupted Images:", corrupted)

import os
from PIL import Image

dataset_path = r"C:\Users\patel\OneDrive\Desktop\Msc-2\BrainyBeam\Multi-Disease Prediction System\datasets\Pneumonia process\PNEUMONIA\chest_xray"

output_path = "processed_pneumonia"

splits = ["train", "test", "val"]
classes = ["NORMAL", "PNEUMONIA"]

for split in splits:
    for class_name in classes:

        input_folder = os.path.join(dataset_path, split, class_name)
        output_folder = os.path.join(output_path, split, class_name)

        os.makedirs(output_folder, exist_ok=True)

        count = 0

        for file in os.listdir(input_folder):

            if file.lower().endswith((".jpg", ".jpeg", ".png")):

                image_path = os.path.join(input_folder, file)

                try:
                    with Image.open(image_path) as img:
                        img = img.convert("RGB")
                        img = img.resize((224, 224))

                        new_name = os.path.splitext(file)[0] + ".png"

                        img.save(os.path.join(output_folder, new_name))

                        count += 1

                except Exception as e:
                    print("Error:", file, e)

        print(split, class_name, "Processed:", count)

print("\nPneumonia preprocessing completed!")