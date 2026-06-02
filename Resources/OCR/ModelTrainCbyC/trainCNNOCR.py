import torch
import torch.nn as nn
import torch.optim as optim
from torchvision import datasets, transforms
from torch.utils.data import DataLoader

# ==========================
# 1. Thiết lập transform
# ==========================
transform = transforms.Compose([
    transforms.Grayscale(),          # đảm bảo ảnh 1 kênh
    transforms.Resize((32,32)),      # resize về kích thước cố định
    transforms.ToTensor(),           # chuyển sang tensor
    transforms.Normalize((0.5,), (0.5,))  # normalize về [-1,1]
])

# ==========================
# 2. Load dataset
# ==========================
train_data = datasets.ImageFolder("dataset/train", transform=transform)
val_data   = datasets.ImageFolder("dataset/val", transform=transform)
test_data  = datasets.ImageFolder("dataset/test", transform=transform)

train_loader = DataLoader(train_data, batch_size=64, shuffle=True)
val_loader   = DataLoader(val_data, batch_size=64, shuffle=False)
test_loader  = DataLoader(test_data, batch_size=64, shuffle=False)

num_classes = len(train_data.classes)
print("Số class:", num_classes)
print("Các class:", train_data.classes)

# ==========================
# 3. Định nghĩa CNN linh hoạt
# ==========================
class CharCNN(nn.Module):
    def __init__(self, num_classes):
        super(CharCNN, self).__init__()
        self.conv1 = nn.Conv2d(1, 32, 3, 1)
        self.conv2 = nn.Conv2d(32, 64, 3, 1)
        self.pool = nn.MaxPool2d(2,2)
        # ép feature map về 4x4 để không phụ thuộc input ban đầu
        self.adaptive_pool = nn.AdaptiveAvgPool2d((4,4))
        self.fc1 = nn.Linear(64*4*4, 128)
        self.fc2 = nn.Linear(128, num_classes)

    def forward(self, x):
        x = torch.relu(self.conv1(x))
        x = self.pool(torch.relu(self.conv2(x)))
        x = self.adaptive_pool(x)
        x = torch.flatten(x, 1)
        x = torch.relu(self.fc1(x))
        x = self.fc2(x)
        return x

# ==========================
# 4. Khởi tạo model, loss, optimizer
# ==========================
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model = CharCNN(num_classes).to(device)

criterion = nn.CrossEntropyLoss()
optimizer = optim.Adam(model.parameters(), lr=0.001)

# ==========================
# 5. Train loop
# ==========================
epochs = 15
for epoch in range(epochs):
    # Train
    model.train()
    running_loss = 0.0
    for images, labels in train_loader:
        images, labels = images.to(device), labels.to(device)
        optimizer.zero_grad()
        outputs = model(images)
        loss = criterion(outputs, labels)
        loss.backward()
        optimizer.step()
        running_loss += loss.item()

    # Validation
    model.eval()
    correct, total = 0, 0
    with torch.no_grad():
        for images, labels in val_loader:
            images, labels = images.to(device), labels.to(device)
            outputs = model(images)
            _, predicted = torch.max(outputs, 1)
            total += labels.size(0)
            correct += (predicted == labels).sum().item()
    val_acc = 100 * correct / total
    print(f"Epoch {epoch+1}/{epochs}, Loss: {running_loss:.3f}, Val Acc: {val_acc:.2f}%")

# ==========================
# 6. Test model
# ==========================
model.eval()
correct, total = 0, 0
with torch.no_grad():
    for images, labels in test_loader:
        images, labels = images.to(device), labels.to(device)
        outputs = model(images)
        _, predicted = torch.max(outputs, 1)
        total += labels.size(0)
        correct += (predicted == labels).sum().item()
print(f"Test Accuracy: {100*correct/total:.2f}%")

# ==========================
# 7. Lưu model
# ==========================
torch.save(model.state_dict(), "ocr_char.pth")
print("Đã lưu model OCR tại ocr_char.pth")
