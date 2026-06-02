import os

def fix_labels_to_zero(labels_dir):
    for root, _, files in os.walk(labels_dir):
        for file in files:
            if file.endswith(".txt"):
                file_path = os.path.join(root, file)
                with open(file_path, "r") as f:
                    lines = f.readlines()
                
                new_lines = []
                for line in lines:
                    parts = line.strip().split()
                    if len(parts) >= 5:
                        parts[0] = "0"  # fix id về 0
                        new_lines.append(" ".join(parts))
                
                with open(file_path, "w") as f:
                    f.write("\n".join(new_lines))
                print(f"Đã sửa: {file_path}")

labels_dir = r"D:\ALPRProject\Resources\TrainDetectChar\dataset\labels"
fix_labels_to_zero(labels_dir)
