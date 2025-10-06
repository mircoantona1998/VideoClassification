import os
import json
import cv2
import numpy as np
from typing import List
import torch
from torchvision import transforms as T
from .windows import iter_windows

KINETICS_MEAN = [0.432, 0.394, 0.376]
KINETICS_STD  = [0.228, 0.221, 0.223]

def make_frame_transform(img_size: int):
    return T.Compose([
        T.ToPILImage(),
        T.Resize((img_size, img_size)),
        T.ToTensor(),
        T.Normalize(KINETICS_MEAN, KINETICS_STD),
    ])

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
    if len(frames) == 0:
        raise RuntimeError(f"No frames after sampling from {path}")
    return frames

def frames_to_tensor(frames, transform):
    # frames: list of np.ndarray (H,W,3 RGB)
    tens = [transform(f) for f in frames]  # each (C,H,W)
    tens = torch.stack(tens, dim=0)        # T,C,H,W
    return tens
