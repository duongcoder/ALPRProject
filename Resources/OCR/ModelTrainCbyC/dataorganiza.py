import os
import shutil
import random

# Thư mục chứa dữ liệu gốc (đã gán nhãn theo ký tự)
source_dir = "Resources/Chars"

# Thư mục đích để lưu dataset chia train/val/test
target_dir = "dataset"
splits = ["train", "val", "test"]

# Tỷ lệ chia dữ liệu
split_ratio = {"train": 0.7, "val": 0.2, "test": 0.1}

# Tạo thư mục train/val/test cho từng nhãn
labels = [d for d in os.listdir(source_dir) if os.path.isdir(os.path.join(source_dir, d))]
for split in splits:
    for label in labels:
        os.makedirs(os.path.join(target_dir, split, label), exist_ok=True)

# Duyệt từng nhãn và chia dữ liệu
for label in labels:
    files = [f for f in os.listdir(os.path.join(source_dir, label)) if f.endswith(".png")]
    random.shuffle(files)

    n_total = len(files)
    n_train = int(n_total * split_ratio["train"])
    n_val = int(n_total * split_ratio["val"])
    n_test = n_total - n_train - n_val

    train_files = files[:n_train]
    val_files = files[n_train:n_train+n_val]
    test_files = files[n_train+n_val:]

    # Copy file vào thư mục tương ứng
    for f in train_files:
        shutil.copy(os.path.join(source_dir, label, f), os.path.join(target_dir, "train", label, f))
    for f in val_files:
        shutil.copy(os.path.join(source_dir, label, f), os.path.join(target_dir, "val", label, f))
    for f in test_files:
        shutil.copy(os.path.join(source_dir, label, f), os.path.join(target_dir, "test", label, f))

print("Hoàn tất chia dữ liệu theo cấu trúc train/val/test!")
