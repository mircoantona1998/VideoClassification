import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, Dataset
import torchvision
from torchvision import transforms
import cv2
import os
import numpy as np


CLIP_LEN = 16
IMG_SIZE = 112


class VideoDataset(Dataset):
    def __init__(self, root, transform=None, clip_len=CLIP_LEN):
        self.root = root
        self.transform = transform
        self.clip_len = clip_len
        self.samples = []
        self.classes = sorted(os.listdir(root))
        self.class_to_idx = {cls: idx for idx, cls in enumerate(self.classes)}

        for cls in self.classes:
            folder = os.path.join(root, cls)
            for f in os.listdir(folder):
                if f.lower().endswith((".mp4", ".avi", ".mov", ".mkv")):
                    self.samples.append((os.path.join(folder, f), self.class_to_idx[cls]))

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        path, label = self.samples[idx]
        frames = self.read_video_cv2(path)
        if len(frames) >= self.clip_len:
            start = np.random.randint(0, len(frames) - self.clip_len)
            clip = frames[start:start+self.clip_len]
        else:
            clip = frames + [frames[-1]]*(self.clip_len - len(frames))

        if self.transform:
            clip = [self.transform(frame) for frame in clip]

        clip = torch.stack(clip)
        return clip, label

    @staticmethod
    def read_video_cv2(path):
        cap = cv2.VideoCapture(path)
        frames = []
        while True:
            ret, frame = cap.read()
            if not ret:
                break
            frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            frame = torch.from_numpy(frame).permute(2, 0, 1)  
            frames.append(frame)
        cap.release()
        return frames


transform = transforms.Compose([
    transforms.Resize((IMG_SIZE, IMG_SIZE)),
    transforms.ConvertImageDtype(torch.float32),
    transforms.Normalize(mean=[0.45,0.45,0.45], std=[0.225,0.225,0.225])
])


train_dataset = VideoDataset("data", transform=transform)
train_loader = DataLoader(train_dataset, batch_size=2, shuffle=True)


model = torchvision.models.video.r3d_18(pretrained=True)
model.fc = nn.Linear(model.fc.in_features, len(train_dataset.classes))

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model = model.to(device)
criterion = nn.CrossEntropyLoss()
optimizer = optim.Adam(model.parameters(), lr=1e-4)


for epoch in range(50):
    model.train()
    total_loss, correct = 0, 0
    for clips, labels in train_loader:
        clips, labels = clips.to(device), labels.to(device)
        clips = clips.permute(0,2,1,3,4)  
        optimizer.zero_grad()
        outputs = model(clips)
        loss = criterion(outputs, labels)
        loss.backward()
        optimizer.step()
        total_loss += loss.item()
        correct += (outputs.argmax(1) == labels).sum().item()
    acc = correct / len(train_dataset)
    print(f"Epoch {epoch+1}, Loss: {total_loss:.3f}, Accuracy: {acc:.3f}")

torch.save(model.state_dict(), "model.pth")
print("Training completato e modello salvato!")
