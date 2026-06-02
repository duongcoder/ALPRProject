import tkinter as tk
from tkinter import filedialog, messagebox
from PIL import Image, ImageTk
import cv2
import os
from ultralytics import YOLO

# Đường dẫn model YOLO đã train
model_path = r"D:\ALPRProject\Resources\TrainDetectImg\runs\detect\train\weights\best.pt"
source_folder = r"D:\ALPRProject\Resources\CropImg\CamPlateOutWTM"
output_folder = r"D:\ALPRProject\Resources\CropImg\croppedGUI"
os.makedirs(output_folder, exist_ok=True)

# Load model YOLOv8
model = YOLO(model_path)

# Danh sách ảnh trong folder
image_files = [f for f in os.listdir(source_folder) if f.lower().endswith((".jpg",".png",".jpeg"))]
current_index = 0
cropped_imgs = []

# GUI
root = tk.Tk()
root.title("Crop biển số")

canvas = tk.Canvas(root, width=600, height=400)
canvas.pack()

canvas_crop = tk.Canvas(root, width=300, height=150)
canvas_crop.pack(pady=10)

label_info = tk.Label(root, text="", font=("Arial",12))
label_info.pack(pady=5)

def show_image():
    global img_tk, current_img
    if current_index >= len(image_files):
        messagebox.showinfo("Hoàn tất","Đã duyệt hết ảnh!")
        return
    current_img = os.path.join(source_folder, image_files[current_index])
    img = Image.open(current_img).resize((600,400))
    img_tk = ImageTk.PhotoImage(img)
    canvas.create_image(0,0,anchor="nw",image=img_tk)
    label_info.config(text=f"Ảnh: {image_files[current_index]}")

def detect_and_crop():
    global cropped_imgs
    cropped_imgs = []
    img = cv2.imread(current_img)
    results = model.predict(source=current_img, save=False, conf=0.25)
    boxes = results[0].boxes.xyxy.cpu().numpy()

    if len(boxes)==0:
        messagebox.showinfo("Kết quả","Không phát hiện biển số!")
        return

    # Vẽ bounding box lên ảnh gốc
    for box in boxes:
        x1,y1,x2,y2 = map(int,box)
        cv2.rectangle(img,(x1,y1),(x2,y2),(0,255,0),2)

    # Hiển thị ảnh gốc với box
    img_disp = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    img_disp = Image.fromarray(img_disp).resize((600,400))
    img_tk2 = ImageTk.PhotoImage(img_disp)
    canvas.create_image(0,0,anchor="nw",image=img_tk2)
    canvas.image = img_tk2

    # Crop và hiển thị ảnh đầu tiên
    for i,box in enumerate(boxes):
        x1,y1,x2,y2 = map(int,box)
        cropped = img[y1:y2,x1:x2]
        cropped_imgs.append(cropped)
        base_name = os.path.splitext(os.path.basename(current_img))[0]
        save_path = os.path.join(output_folder,f"{base_name}_plate{i}.jpg")
        cv2.imwrite(save_path,cropped)

    show_cropped(0)

def show_cropped(i):
    if i < len(cropped_imgs):
        crop_disp = cv2.cvtColor(cropped_imgs[i], cv2.COLOR_BGR2RGB)
        crop_disp = Image.fromarray(crop_disp).resize((300,150))
        crop_tk = ImageTk.PhotoImage(crop_disp)
        canvas_crop.create_image(0,0,anchor="nw",image=crop_tk)
        canvas_crop.image = crop_tk

def next_image():
    global current_index
    current_index += 1
    show_image()

btn_detect = tk.Button(root,text="Detect & Crop",command=detect_and_crop,font=("Arial",12))
btn_detect.pack(pady=5)

btn_next = tk.Button(root,text="Next",command=next_image,font=("Arial",12))
btn_next.pack(pady=5)

show_image()
root.mainloop()

