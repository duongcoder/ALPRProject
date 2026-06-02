import easyocr
import os

reader = easyocr.Reader(['en'])
cropped_folder = r"D:\ALPRProject\Resources\DataLayer\data\standardized"

for file in os.listdir(cropped_folder):
    if file.lower().endswith((".jpg", ".png", ".jpeg")):
        img_path = os.path.join(cropped_folder, file)
        results = reader.readtext(img_path)

        print(f"Ảnh: {file}")
        if results:
            for (_, text, prob) in results:
                print(f"  OCR: {text} (conf={prob:.2f})")
        else:
            print("  Không nhận diện được ký tự.")
