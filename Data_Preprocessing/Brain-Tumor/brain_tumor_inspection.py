import os
from PIL import Image

# Step 1: Dataset path
dataset_path = r"C:\Users\patel\OneDrive\Desktop\Msc-2\BrainyBeam\Multi-Disease Prediction System\datasets\Brain-Tumor\Brain-Tumor Dataset"

# Step 2: Define folders
folders = ["Training", "Testing"]
classes = ["glioma", "meningioma", "notumor", "pituitary"]

print("BRAIN TUMOR DATASET INSPECTION")

# Step 3: Count images in each class
for folder in folders:
    print(f"\n{folder} Dataset")

    for class_name in classes:
        class_path = os.path.join(
            dataset_path, folder, class_name
        )

        image_files = [
            file for file in os.listdir(class_path)
            if file.lower().endswith(
                (".jpg", ".jpeg", ".png")
            )
        ]

        print(f"{class_name}: {len(image_files)} images")

        import os
from PIL import Image

dataset_path = r"C:\Users\patel\OneDrive\Desktop\Msc-2\BrainyBeam\Multi-Disease Prediction System\datasets\Brain-Tumor\Brain-Tumor Dataset"

folders = ["Training", "Testing"]
classes = ["glioma", "meningioma", "notumor", "pituitary"]

extensions = (".jpg", ".jpeg", ".png")

for folder in folders:
    print(f"\n========== {folder} ==========")

    for class_name in classes:
        class_path = os.path.join(
            dataset_path, folder, class_name
        )

        image_files = [
            f for f in os.listdir(class_path)
            if f.lower().endswith(extensions)
        ]

        corrupted = 0
        dimensions = {}
        modes = {}

        for file in image_files:
            image_path = os.path.join(class_path, file)

            try:
                with Image.open(image_path) as img:
                    img.verify()

                with Image.open(image_path) as img:
                    size = img.size
                    mode = img.mode

                dimensions[size] = dimensions.get(size, 0) + 1
                modes[mode] = modes.get(mode, 0) + 1

            except Exception:
                corrupted += 1

        print(f"\nClass: {class_name}")
        print("Total Images:", len(image_files))
        print("Image Dimensions:", dimensions)
        print("Image Modes:", modes)
        print("Corrupted Images:", corrupted)

        import os
from PIL import Image

# Original dataset path
dataset_path = r"C:\Users\patel\OneDrive\Desktop\Msc-2\BrainyBeam\Multi-Disease Prediction System\datasets\Brain-Tumor\Brain-Tumor Dataset"

# New processed dataset path
output_path = r"processed_brain_tumor"

folders = ["Training", "Testing"]
classes = ["glioma", "meningioma", "notumor", "pituitary"]

image_size = (224, 224)

for folder in folders:
    for class_name in classes:

        input_folder = os.path.join(
            dataset_path, folder, class_name
        )

        output_folder = os.path.join(
            output_path, folder, class_name
        )

        os.makedirs(output_folder, exist_ok=True)

        for file in os.listdir(input_folder):

            if file.lower().endswith(
                (".jpg", ".jpeg", ".png")
            ):

                image_path = os.path.join(
                    input_folder, file
                )

                try:
                    with Image.open(image_path) as img:

                        # Convert to RGB
                        img = img.convert("RGB")

                        # Resize image
                        img = img.resize(image_size)

                        # Save processed image
                        save_path = os.path.join(
                            output_folder,
                            os.path.splitext(file)[0] + ".png"
                        )

                        img.save(save_path)

                except Exception as e:
                    print("Error:", image_path, e)

print("Image preprocessing completed!")

