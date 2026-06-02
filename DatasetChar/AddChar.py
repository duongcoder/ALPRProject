from PIL import Image, ImageDraw, ImageFont, ImageFilter, ImageEnhance
import numpy as np
import random, os

output_dir = "dataset_AZ_small"
os.makedirs(output_dir, exist_ok=True)

font_path = "C:/Windows/Fonts/arial.ttf"  # chỉnh đường dẫn nếu khác
font_size = 20  # phù hợp với khung 32x22
font = ImageFont.truetype(font_path, font_size)

def add_background_noise(img, prob=0.05):
    np_img = np.array(img)
    noise = np.random.randint(0, 255, np_img.shape, dtype='uint8')
    mask = np.random.rand(*np_img.shape[:2]) < prob
    np_img[mask] = noise[mask]
    return Image.fromarray(np_img)

def pixelate(img, factor=2):
    small = img.resize((img.size[0]//factor, img.size[1]//factor), Image.NEAREST)
    return small.resize(img.size, Image.NEAREST)

for ch in "ABCDEFGHIJKLMNOPQRSTUVWXYZ":
    for i in range(50):  # sinh 50 biến thể mỗi ký tự
        img_size = (32, 22)  # khung nhỏ giống biển số
        img = Image.new("RGB", img_size, "white")
        draw = ImageDraw.Draw(img)

        bbox = draw.textbbox((0, 0), ch, font=font)
        w, h = bbox[2] - bbox[0], bbox[3] - bbox[1]
        pos = ((img_size[0]-w)//2, (img_size[1]-h)//2)
        draw.text(pos, ch, font=font, fill="black")

        # Pixelation
        img = pixelate(img, factor=random.randint(2,3))
        # Blur nhẹ
        img = img.filter(ImageFilter.GaussianBlur(radius=random.uniform(0,0.8)))
        # Nhiễu nền
        img = add_background_noise(img, prob=random.uniform(0.02,0.08))
        # Thay đổi độ sáng/tương phản
        enhancer = ImageEnhance.Contrast(img)
        img = enhancer.enhance(random.uniform(0.7, 1.3))
        enhancer = ImageEnhance.Brightness(img)
        img = enhancer.enhance(random.uniform(0.8, 1.2))
        # Xoay/nghiêng nhẹ
        angle = random.uniform(-3, 3)
        img = img.rotate(angle, expand=1, fillcolor="white")

        img.save(os.path.join(output_dir, f"{ch}_{i}.png"))

print("✅ Dataset A–Z với 50 biến thể mỗi ký tự (32x22 px) đã tạo trong:", output_dir)
