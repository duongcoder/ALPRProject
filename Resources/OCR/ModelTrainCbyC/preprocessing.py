import cv2
import numpy as np
import tkinter as tk
from tkinter import filedialog, messagebox
from PIL import Image, ImageTk
import os
from ultralytics import YOLO   # YOLOv8 chuẩn

# Load YOLO model
model = YOLO("D:/ALPRProject/Resources/TrainDetectChar/runs/detect/train/weights/best.pt")

deskew_result = None
chars_result = []

# Hàm deskew
def deskew_image(img, angle_threshold=10):
    _, thresh = cv2.threshold(img, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    contours, _ = cv2.findContours(thresh, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return img
    cnt = max(contours, key=cv2.contourArea)
    rect = cv2.minAreaRect(cnt)
    angle = rect[-1]
    if angle < -45:
        angle = -(90 + angle)
    else:
        angle = -angle
    if abs(angle) > angle_threshold:
        (h, w) = img.shape[:2]
        center = (w // 2, h // 2)
        M = cv2.getRotationMatrix2D(center, angle, 1.0)
        rotated = cv2.warpAffine(img, M, (w, h), flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE)
        return rotated
    else:
        return img

# Pipeline tiền xử lý
def preprocess_plate(img_path):
    img_original = cv2.imread(img_path, cv2.IMREAD_GRAYSCALE)
    img_resized = cv2.resize(img_original, (200, 50))
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8,8))
    img_equalized = clahe.apply(img_resized)
    img_denoised = cv2.bilateralFilter(img_equalized, 9, 75, 75)
    img_thresh = cv2.adaptiveThreshold(img_denoised, 255,
                                       cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
                                       cv2.THRESH_BINARY, 11, 2)
    kernel = np.ones((2,2), np.uint8)
    img_morph = cv2.morphologyEx(img_thresh, cv2.MORPH_CLOSE, kernel)
    img_edge = cv2.Sobel(img_morph, cv2.CV_64F, 1, 1, ksize=3)
    img_edge = cv2.convertScaleAbs(img_edge)
    img_deskew = deskew_image(img_morph, angle_threshold=10)
    return img_original, img_resized, img_equalized, img_denoised, img_thresh, img_morph, img_edge, img_deskew

# Hàm an toàn convert sang PIL
def safe_to_pil(img):
    if len(img.shape) == 2:  # grayscale
        return Image.fromarray(img.astype(np.uint8))
    elif len(img.shape) == 3 and img.shape[2] == 1:  # (H,W,1)
        img = img.squeeze(axis=2)
        return Image.fromarray(img.astype(np.uint8))
    elif len(img.shape) == 3 and img.shape[2] == 3:  # RGB/BGR
        return Image.fromarray(img.astype(np.uint8))
    else:
        raise ValueError(f"Shape ảnh không hợp lệ: {img.shape}")

# YOLO detect ký tự
def segment_characters_yolo(img_gray):
    img_color = cv2.cvtColor(img_gray, cv2.COLOR_GRAY2BGR)
    results = model.predict(img_color, verbose=False)
    detections = results[0].boxes.xyxy.cpu().numpy()
    chars = []
    for det in detections:
        x1,y1,x2,y2 = det[:4]
        char_crop = img_gray[int(y1):int(y2), int(x1):int(x2)]
        y_center = (int(y1) + int(y2)) // 2
        chars.append((int(x1), y_center, char_crop))

    # Gom nhóm theo hàng
    rows = []
    threshold = 20
    for x, y, crop in sorted(chars, key=lambda c: c[1]):
        placed = False
        for row in rows:
            row_y_mean = np.mean([c[1] for c in row])
            if abs(row_y_mean - y) < threshold:
                row.append((x, y, crop))
                placed = True
                break
        if not placed:
            rows.append([(x, y, crop)])

    for row in rows:
        row.sort(key=lambda c: c[0])

    ordered_chars = [c[2] for row in rows for c in row]
    return ordered_chars

# GUI
def open_file():
    global deskew_result, chars_result
    file_path = filedialog.askopenfilename(filetypes=[("Image files","*.jpg *.png *.jpeg")])
    if not file_path: return
    imgs = preprocess_plate(file_path)
    deskew_result = imgs[-1]
    chars_result = segment_characters_yolo(deskew_result)
    show_images(imgs, chars_result)

def save_deskew():
    global deskew_result
    if deskew_result is None:
        messagebox.showwarning("Cảnh báo", "Chưa có ảnh Deskew để lưu!")
        return
    default_dir = "Resources/CropImg"
    os.makedirs(default_dir, exist_ok=True)
    save_path = filedialog.asksaveasfilename(initialdir=default_dir,
                                             defaultextension=".png",
                                             filetypes=[("PNG files","*.png"),("JPEG files","*.jpg")])
    if save_path:
        cv2.imwrite(save_path, deskew_result)
        messagebox.showinfo("Thông báo", f"Đã lưu ảnh Deskew tại:\n{save_path}")

def save_chars():
    global chars_result
    if not chars_result:
        messagebox.showwarning("Cảnh báo", "Chưa có ký tự nào để lưu!")
        return
    default_dir = "Resources/Chars"
    os.makedirs(default_dir, exist_ok=True)
    for i, char in enumerate(chars_result, start=1):
        save_path = os.path.join(default_dir, f"char_{i}.png")
        cv2.imwrite(save_path, char)
    messagebox.showinfo("Thông báo", f"Đã lưu {len(chars_result)} ký tự tại:\n{default_dir}")

def save_chars_with_label():
    global chars_result
    if not chars_result:
        messagebox.showwarning("Cảnh báo", "Chưa có ký tự nào để lưu!")
        return

    base_dir = "Resources/Chars"
    os.makedirs(base_dir, exist_ok=True)

    popup = tk.Toplevel(root)
    popup.title("Gán nhãn ký tự")

    entries = []
    for i, char in enumerate(chars_result, start=1):
        frame = tk.Frame(popup)
        frame.pack(padx=5, pady=5)

        img_disp = safe_to_pil(char).resize((40,60))
        img_tk = ImageTk.PhotoImage(img_disp)

        lbl_img = tk.Label(frame, image=img_tk)
        lbl_img.image = img_tk
        lbl_img.pack(side="left")

        lbl_text = tk.Label(frame, text=f"Char {i}")
        lbl_text.pack(side="left", padx=5)

        entry = tk.Entry(frame, width=5)
        entry.pack(side="left")
        entries.append((char, entry))

    def save_all():
        for char, entry in entries:
            label = entry.get().strip()
            if not label:
                continue
            label_dir = os.path.join(base_dir, label)
            os.makedirs(label_dir, exist_ok=True)

            # Đếm số file hiện có trong thư mục nhãn
            existing_files = [f for f in os.listdir(label_dir) if f.startswith(label)]
            next_index = len(existing_files) + 1
            filename = f"{label}_{next_index:03d}.png"  # ví dụ A_001.png
            save_path = os.path.join(label_dir, filename)

            cv2.imwrite(save_path, char)

        messagebox.showinfo("Thông báo", f"Đã lưu {len(entries)} ký tự vào thư mục theo nhãn tại:\n{base_dir}")
        popup.destroy()

    btn_save = tk.Button(popup, text="Lưu tất cả", command=save_all)
    btn_save.pack(pady=10)

def show_images(imgs, chars):
    titles = ["Original","Resize","Equalize","Denoise","Threshold","Morphology","Edge","Deskew"]
    for i, img in enumerate(imgs):
        img_disp = safe_to_pil(img).resize((300,80))
        img_tk = ImageTk.PhotoImage(img_disp)
        labels[i].config(image=img_tk, text=titles[i], compound="top")
        labels[i].image = img_tk

    for widget in char_frame.winfo_children():
        widget.destroy()
    for i, char in enumerate(chars):
        img_disp = safe_to_pil(char).resize((40,60))
        img_tk = ImageTk.PhotoImage(img_disp)
        lbl = tk.Label(char_frame, image=img_tk, text=f"Char {i}", compound="top")
        lbl.image = img_tk
        lbl.grid(row=0, column=i, padx=2, pady=2)

root = tk.Tk()
root.title("Tiền xử lý + Segment ký tự YOLOv8")

labels = []
for i in range(8):
    lbl = tk.Label(root, text="", compound="top")
    row = i // 4
    col = i % 4
    lbl.grid(row=row, column=col, padx=5, pady=5)
    labels.append(lbl)

btn_open = tk.Button(root, text="Chọn ảnh biển số", command=open_file, font=("Arial",12))
btn_open.grid(row=2, column=0, columnspan=2, pady=10)

btn_save = tk.Button(root, text="Lưu ảnh Deskew", command=save_deskew, font=("Arial",12))
btn_save.grid(row=2, column=2, columnspan=2, pady=10)

btn_save_chars = tk.Button(root, text="Lưu ký tự crop", command=save_chars, font=("Arial",12))
btn_save_chars.grid(row=4, column=0, columnspan=4, pady=10)

btn_save_chars_label = tk.Button(root, text="Lưu ký tự theo nhãn", command=save_chars_with_label, font=("Arial",12))
btn_save_chars_label.grid(row=6, column=0, columnspan=4, pady=10)

char_frame = tk.Frame(root)
char_frame.grid(row=3, column=0, columnspan=4, pady=10)

root.mainloop()
