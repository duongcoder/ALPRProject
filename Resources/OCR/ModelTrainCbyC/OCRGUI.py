import tkinter as tk
from tkinter import filedialog, messagebox
from PIL import Image, ImageTk
import cv2, torch, os, numpy as np
from torchvision import transforms
from ultralytics import YOLO

# ==========================
# 1. Định nghĩa CNN OCR
# ==========================
class CharCNN(torch.nn.Module):
    def __init__(self, num_classes):
        super(CharCNN, self).__init__()
        self.conv1 = torch.nn.Conv2d(1, 32, 3, 1)
        self.conv2 = torch.nn.Conv2d(32, 64, 3, 1)
        self.pool = torch.nn.MaxPool2d(2,2)
        self.adaptive_pool = torch.nn.AdaptiveAvgPool2d((4,4))
        self.fc1 = torch.nn.Linear(64*4*4, 128)
        self.fc2 = torch.nn.Linear(128, num_classes)

    def forward(self, x):
        x = torch.relu(self.conv1(x))
        x = self.pool(torch.relu(self.conv2(x)))
        x = self.adaptive_pool(x)
        x = torch.flatten(x, 1)
        x = torch.relu(self.fc1(x))
        x = self.fc2(x)
        return x

# ==========================
# 2. Load models
# ==========================
yolo_plate = YOLO("D:/ALPRProject/Resources/TrainDetectImg/runs/detect/train/weights/best.pt")
yolo_char  = YOLO("D:/ALPRProject/Resources/TrainDetectChar/runs/detect/train/weights/best.pt")

num_classes = 36
cnn_model = CharCNN(num_classes)
cnn_model.load_state_dict(torch.load("ocr_char.pth", map_location="cpu"))
cnn_model.eval()

transform = transforms.Compose([
    transforms.Grayscale(),
    transforms.Resize((32,32)),
    transforms.ToTensor(),
    transforms.Normalize((0.5,), (0.5,))
])

# ==========================
# 3. Preprocessing
# ==========================
def deskew_image(img, angle_threshold=10):
    _, thresh = cv2.threshold(img, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    contours, _ = cv2.findContours(thresh, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours: return img
    cnt = max(contours, key=cv2.contourArea)
    rect = cv2.minAreaRect(cnt)
    angle = rect[-1]
    if angle < -45: angle = -(90 + angle)
    else: angle = -angle
    if abs(angle) > angle_threshold:
        (h, w) = img.shape[:2]
        center = (w // 2, h // 2)
        M = cv2.getRotationMatrix2D(center, angle, 1.0)
        rotated = cv2.warpAffine(img, M, (w, h), flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE)
        return rotated
    else:
        return img

def preprocess_plate(plate_crop):
    img_gray = cv2.cvtColor(plate_crop, cv2.COLOR_BGR2GRAY)
    img_resized = cv2.resize(img_gray, (200, 50))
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
    return [img_gray, img_resized, img_equalized, img_denoised, img_thresh, img_morph, img_edge, img_deskew]

def safe_to_pil(img):
    if len(img.shape) == 2:
        return Image.fromarray(img.astype(np.uint8))
    elif len(img.shape) == 3 and img.shape[2] == 3:
        return Image.fromarray(img.astype(np.uint8))
    else:
        raise ValueError(f"Shape ảnh không hợp lệ: {img.shape}")

# ==========================
# 4. YOLO detect ký tự
# ==========================
def segment_characters_yolo(img_gray):
    img_color = cv2.cvtColor(img_gray, cv2.COLOR_GRAY2BGR)
    results = yolo_char.predict(img_color, verbose=False)
    detections = results[0].boxes.xyxy.cpu().numpy()
    chars = []
    for det in detections:
        x1,y1,x2,y2 = det[:4]
        char_crop = img_gray[int(y1):int(y2), int(x1):int(x2)]
        y_center = (int(y1) + int(y2)) // 2
        chars.append((int(x1), y_center, char_crop))

    # Gom nhóm theo hàng
    rows = []
    threshold = 20  # khoảng cách y để coi cùng hàng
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

    # Sort từng hàng theo x
    for row in rows:
        row.sort(key=lambda c: c[0])

    # Ghép lại theo thứ tự hàng trên → hàng dưới
    ordered_chars = [c[2] for row in rows for c in row]
    return ordered_chars

# ==========================
# 5. GUI Layout
# ==========================
root = tk.Tk()
root.title("ALPR GUI")

# Hàng 1: ảnh gốc + biển số
frame_row1 = tk.Frame(root)
frame_row1.pack()
lbl_original = tk.Label(frame_row1, text="Ảnh gốc", compound="top")
lbl_original.pack(side="left", padx=5)
lbl_plate = tk.Label(frame_row1, text="Biển số detect", compound="top")
lbl_plate.pack(side="left", padx=5)

# Hàng 2 + 3: preprocessing
frame_pre = tk.Frame(root)
frame_pre.pack()
labels = []
titles = ["Gray","Resize","Equalize","Denoise","Threshold","Morphology","Edge","Deskew"]
for i in range(8):
    lbl = tk.Label(frame_pre, text="", compound="top")
    lbl.grid(row=i//4, column=i%4, padx=5, pady=5)
    labels.append(lbl)

# Hàng 4: ký tự crop
char_frame = tk.Frame(root)
char_frame.pack(pady=10)

# ==========================
# 6. Pipeline
# ==========================
def open_file():
    file_path = filedialog.askopenfilename(filetypes=[("Image files","*.jpg *.png *.jpeg")])
    if not file_path: return

    # 1. Ảnh gốc
    img = cv2.imread(file_path)
    show_img(img, lbl_original)

    # 2. YOLO detect biển số
    results_plate = yolo_plate.predict(img, verbose=False)
    boxes = results_plate[0].boxes.xyxy.cpu().numpy()
    if len(boxes)==0:
        messagebox.showwarning("Cảnh báo","Không tìm thấy biển số!")
        return
    x1,y1,x2,y2 = boxes[0][:4]
    plate_crop = img[int(y1):int(y2), int(x1):int(x2)]
    show_img(plate_crop, lbl_plate)

    # 3. Preprocessing
    imgs = preprocess_plate(plate_crop)
    deskew_result = imgs[-1]

    # 4. YOLO detect ký tự
    chars_result = segment_characters_yolo(deskew_result)

    # 5. CNN OCR
    plate_text = ""
    for widget in char_frame.winfo_children():
        widget.destroy()
    for i,char in enumerate(chars_result):
        pil_img = safe_to_pil(char)
        tensor = transform(pil_img).unsqueeze(0)
        with torch.no_grad():
            output = cnn_model(tensor)
            _, pred = torch.max(output,1)
        charset = "0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZ"
        label_pred = charset[pred.item()]
        plate_text += label_pred

        img_disp = pil_img.resize((40,60))
        img_tk = ImageTk.PhotoImage(img_disp)
        lbl = tk.Label(char_frame, image=img_tk, text=f"{label_pred}", compound="top")
        lbl.image = img_tk
        lbl.grid(row=0, column=i, padx=2, pady=2)

    # 6. Hiển thị kết quả
    for i, img in enumerate(imgs):
        img_disp = safe_to_pil(img).resize((200,50))
        img_tk = ImageTk.PhotoImage(img_disp)
        labels[i].config(image=img_tk, text=titles[i], compound="top")
        labels[i].image = img_tk

    messagebox.showinfo("Kết quả OCR", f"Biển số đọc được: {plate_text}")

def show_img(img, label_widget):
    img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    pil_img = Image.fromarray(img_rgb).resize((300,200))
    img_tk = ImageTk.PhotoImage(pil_img)
    label_widget.config(image=img_tk)
    label_widget.image = img_tk

btn_open = tk.Button(root, text="Chọn ảnh thực tế", command=open_file, font=("Arial",12))
btn_open.pack(pady=10)

root.mainloop()
