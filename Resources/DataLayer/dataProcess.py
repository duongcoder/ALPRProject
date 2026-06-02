import cv2
import os
import numpy as np
import albumentations as A
from albumentations.pytorch import ToTensorV2

input_dir = "D:/ALPRProject/Resources/CropImg/croppedplates"
output_standard_dir = "D:/ALPRProject/Resources/DataLayer/data/standardized"
output_augmented_dir = "D:/ALPRProject/Resources/DataLayer/data/augmented"

os.makedirs(output_standard_dir, exist_ok=True)
os.makedirs(output_augmented_dir, exist_ok=True)

# Sharpening bằng kernel (tăng độ sắc nét)
def sharpen_image(image):
    kernel = np.array([[0, -1, 0],
                       [-1, 5,-1],
                       [0, -1, 0]])
    sharpened = cv2.filter2D(image, -1, kernel)
    return sharpened

# Pipeline chuẩn hóa (Standardization)
standard_transform = A.Compose([
    A.Resize(640, 480),                        # Chuẩn hóa kích thước ảnh
    A.Normalize(mean=(0.5, 0.5, 0.5),          # Chuẩn hóa pixel về [-1,1]
                std=(0.5, 0.5, 0.5)),
    ToTensorV2()                               # Chuyển sang tensor (PyTorch)
])

# Pipeline augmentation (Training)
augment_transform = A.Compose([
    A.Resize(640, 480),
    A.RandomBrightnessContrast(p=0.5),         # Thay đổi ánh sáng/tương phản
    A.GaussianBlur(blur_limit=(3, 5), p=0.3),  # Lọc nhiễu nhẹ
    A.Rotate(limit=10, p=0.5),                 # Xoay ±10 độ
    A.HorizontalFlip(p=0.2),                   # Lật ngang
    A.RandomRain(p=0.2),                       # Mô phỏng trời mưa
    A.RandomFog(p=0.2),                        # Mô phỏng sương mù
    A.Normalize(mean=(0.5, 0.5, 0.5),
                std=(0.5, 0.5, 0.5)),
    ToTensorV2()
])

def preprocess_images():
    for img_name in os.listdir(input_dir):
        img_path = os.path.join(input_dir, img_name)
        image = cv2.imread(img_path)

        if image is None:
            continue

        # Chuyển sang RGB để đồng nhất
        image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

        # Tăng độ sắc nét
        image = sharpen_image(image)

        # Chuẩn hóa (Standardization)
        standard = standard_transform(image=image)
        standard_img = standard["image"].permute(1, 2, 0).cpu().numpy()
        standard_img = (standard_img * 255).clip(0, 255).astype("uint8")
        save_standard = os.path.join(output_standard_dir, os.path.splitext(img_name)[0] + ".png")
        cv2.imwrite(save_standard, cv2.cvtColor(standard_img, cv2.COLOR_RGB2BGR))

        # Augmentation (Training)
        augmented = augment_transform(image=image)
        augmented_img = augmented["image"].permute(1, 2, 0).cpu().numpy()
        augmented_img = (augmented_img * 255).clip(0, 255).astype("uint8")
        save_augmented = os.path.join(output_augmented_dir, os.path.splitext(img_name)[0] + "_aug.png")
        cv2.imwrite(save_augmented, cv2.cvtColor(augmented_img, cv2.COLOR_RGB2BGR))

        print(f"Processed: {img_name} → Standard + Augmented saved")

# Chạy pipeline
if __name__ == "__main__":
    preprocess_images()
