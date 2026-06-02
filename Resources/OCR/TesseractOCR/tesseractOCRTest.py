import cv2
import pytesseract
import os

pytesseract.pytesseract.tesseract_cmd = r"C:\Program Files\Tesseract-OCR\tesseract.exe"

cropped_folder = r"D:\ALPRProject\Resources\DataLayer\data\standardized"

for file in os.listdir(cropped_folder):
    if file.lower().endswith((".jpg", ".png", ".jpeg")):
        img_path = os.path.join(cropped_folder, file)
        img = cv2.imread(img_path)

        text = pytesseract.image_to_string(img, config="--psm 8")
        print(f"Ảnh: {file} → OCR: {text.strip()}")
