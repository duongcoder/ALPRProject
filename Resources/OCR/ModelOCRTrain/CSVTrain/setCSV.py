import tkinter as tk
from tkinter import filedialog, messagebox
import os
import csv
from PIL import Image, ImageTk

image_folder = r"D:\ALPRProject\Resources\DataLayer\data\standardized"

output_csv = "labels.csv"

if not os.path.exists(output_csv):
    with open(output_csv, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["filename", "text"])

image_files = [f for f in os.listdir(image_folder) if f.lower().endswith((".jpg", ".png", ".jpeg"))]
current_index = 0

def show_image():
    global current_index, img_tk
    if current_index < len(image_files):
        file = image_files[current_index]
        img_path = os.path.join(image_folder, file)
        img = Image.open(img_path)
        img = img.resize((400, 150))
        img_tk = ImageTk.PhotoImage(img)
        canvas.itemconfig(image_on_canvas, image=img_tk)
        label_filename.config(text=file)
        entry_text.delete(0, tk.END)
    else:
        messagebox.showinfo("Hoàn tất", "Bạn đã gắn nhãn xong toàn bộ ảnh!")
        root.quit()

def save_label():
    global current_index
    file = image_files[current_index]
    text = entry_text.get().strip()
    if text == "":
        messagebox.showwarning("Lỗi", "Bạn chưa nhập biển số!")
        return
    with open(output_csv, "a", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow([file, text])
    current_index += 1
    show_image()

# Tạo GUI
root = tk.Tk()
root.title("Labeling Biển số")

label_filename = tk.Label(root, text="", font=("Arial", 12))
label_filename.pack(pady=5)

canvas = tk.Canvas(root, width=400, height=150)
canvas.pack()
image_on_canvas = canvas.create_image(0, 0, anchor="nw")

entry_text = tk.Entry(root, font=("Arial", 14))
entry_text.pack(pady=5)

btn_save = tk.Button(root, text="Lưu nhãn", command=save_label, font=("Arial", 12))
btn_save.pack(pady=10)

show_image()
root.mainloop()
