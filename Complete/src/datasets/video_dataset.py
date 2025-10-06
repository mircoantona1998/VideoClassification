import os
import random
import cv2
import numpy as np
from typing import List, Tuple
import torch
from torch.utils.data import Dataset
from torchvision import transforms as T

KINETICS_MEAN = [0.432, 0.394, 0.376]
KINETICS_STD  = [0.228, 0.221, 0.223]

def make_frame_transform(img_size: int):
    return T.Compose([
        T.ToPILImage(),
        T.Resize((img_size, img_size)),
        T.ToTensor(),
        T.Normalize(KINETICS_MEAN, KINETICS_STD),
    ])

def sample_indices(num_frames: int, clip_len: int) -> Tuple[int, int]:
    if num_frames <= clip_len:
        return 0, clip_len
    start = random.randint(0, num_frames - clip_len)
    return start, start + clip_len

def read_video_frames(path: str, target_fps: int = 2) -> List[np.ndarray]:
    cap = cv2.VideoCapture(path)
    if not cap.isOpened():
        raise RuntimeError(f"Cannot open video: {path}")
    orig_fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
    stride = max(int(round(orig_fps / max(target_fps, 1))), 1)

    frames = []
    idx = 0
    while True:
        ret, frame = cap.read()
        if not ret:
            break
        if idx % stride == 0:
            frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            frames.append(frame)
        idx += 1
    cap.release()

    # fallback: se il video è cortissimo, duplica ultimo frame
    if len(frames) == 0:
        raise RuntimeError(f"No frames read (after sampling) from: {path}")
    return frames

class VideoDataset(Dataset):
    def __init__(self, root: str, img_size: int = 112, clip_len: int = 16, target_fps: int = 2):
        self.root = root
        self.clip_len = clip_len
        self.target_fps = target_fps
        self.transform = make_frame_transform(img_size)
        self.samples = []
        self.classes = sorted([d for d in os.listdir(root) if os.path.isdir(os.path.join(root, d))])
        self.class_to_idx = {cls: i for i, cls in enumerate(self.classes)}

        for cls in self.classes:
            folder = os.path.join(root, cls)
            for f in os.listdir(folder):
                if f.lower().endswith((".mp4", ".avi", ".mov", ".mkv")):
                    self.samples.append((os.path.join(folder, f), self.class_to_idx[cls]))

        if len(self.samples) == 0:
            raise RuntimeError(f"No videos found under {root}")

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx: int):
        path, label = self.samples[idx]
        frames = read_video_frames(path, target_fps=self.target_fps)  # list of HxWx3 (RGB)
        # scegli una finestra casuale
        s, e = sample_indices(len(frames), self.clip_len)
        clip = frames[s:e]
        # pad se necessario
        if len(clip) < self.clip_len:
            clip += [clip[-1]] * (self.clip_len - len(clip))

        # trasforma ogni frame
        clip_t = [self.transform(f) for f in clip]  # ciascuno (C,H,W)
        clip_t = torch.stack(clip_t, dim=1)  # (C, T, H, W)
        return clip_t, label
