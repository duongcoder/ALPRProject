import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
import pandas as pd
import cv2
import os

class OCRDataset(torch.utils.data.Dataset):
    def __init__(self, csv_file, img_folder, char_to_idx, img_size=(100,32)):
        self.data = pd.read_csv(csv_file)
        self.img_folder = img_folder
        self.char_to_idx = char_to_idx
        self.img_size = img_size

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        row = self.data.iloc[idx]
        img_path = os.path.join(self.img_folder, row['filename'])
        img = cv2.imread(img_path, cv2.IMREAD_GRAYSCALE)
        img = cv2.resize(img, self.img_size)
        img = img / 255.0
        img = torch.tensor(img).unsqueeze(0).float()  # (1,H,W)

        text = row['text']
        label = [self.char_to_idx[c] for c in text]
        label = torch.tensor(label, dtype=torch.long)

        return img, label

class CRNN(nn.Module):
    def __init__(self, num_classes):
        super(CRNN, self).__init__()
        # CNN backbone
        self.cnn = nn.Sequential(
            nn.Conv2d(1, 64, 3, 1, 1), nn.ReLU(), nn.MaxPool2d(2,2),
            nn.Conv2d(64, 128, 3, 1, 1), nn.ReLU(), nn.MaxPool2d(2,2),
            nn.Conv2d(128, 256, 3, 1, 1), nn.ReLU(),
            nn.Conv2d(256, 256, 3, 1, 1), nn.ReLU(), nn.MaxPool2d((2,1)),
            nn.Conv2d(256, 512, 3, 1, 1), nn.ReLU(),
            nn.Conv2d(512, 512, 3, 1, 1), nn.ReLU(), nn.MaxPool2d((2,1)),
        )
        # BiLSTM
        self.rnn = nn.Sequential(
            nn.LSTM(512, 256, bidirectional=True, num_layers=2)
        )
        # Linear classifier
        self.fc = nn.Linear(512, num_classes)

    def forward(self, x):
        # CNN
        x = self.cnn(x)  # (N, C, H, W)
        b, c, h, w = x.size()
        assert h == 1, "height must be 1 after CNN"
        x = x.squeeze(2)  # (N, C, W)
        x = x.permute(2, 0, 1)  # (W, N, C)

        # RNN
        x, _ = self.rnn(x)  # (W, N, 512)

        # FC
        x = self.fc(x)  # (W, N, num_classes)
        return x

# ===== Training =====
alphabet = "ABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789. "
char_to_idx = {char: idx+1 for idx, char in enumerate(alphabet)}
num_classes = len(char_to_idx) + 1  # +1 for blank

dataset = OCRDataset("D:\ALPRProject\Resources\OCR\ModelOCRTrain\CSVTrain\labels.csv", r"D:\ALPRProject\Resources\DataLayer\data\standardized", char_to_idx)
dataloader = DataLoader(dataset, batch_size=8, shuffle=True, collate_fn=lambda x: x)

model = CRNN(num_classes)
ctc_loss = nn.CTCLoss(blank=0)
optimizer = optim.Adam(model.parameters(), lr=0.001)

for epoch in range(10):
    for batch in dataloader:
        imgs, labels = zip(*batch)
        imgs = torch.stack(imgs)
        # Pad labels
        targets = torch.cat(labels)
        target_lengths = torch.tensor([len(l) for l in labels], dtype=torch.long)

        preds = model(imgs)  # (T, N, C)
        input_lengths = torch.full(size=(preds.size(1),), fill_value=preds.size(0), dtype=torch.long)

        loss = ctc_loss(preds.log_softmax(2), targets, input_lengths, target_lengths)

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

    print(f"Epoch {epoch+1}, Loss: {loss.item():.4f}")
