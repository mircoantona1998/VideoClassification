import torch
from typing import List, Tuple

def iter_windows(frames: torch.Tensor, clip_len: int = 16, step: int = 8):
    """
    frames: list[Tensor(C,H,W)] oppure Tensor(T,C,H,W)
    Ritorna tuple (start_idx, end_idx, clip_tensor CxT'xHxW)
    """
    if isinstance(frames, list):
        frames = torch.stack(frames, dim=0)  # T,C,H,W (se avevi già trasformato a tensor C,H,W)
    # frames atteso: T x C x H x W
    if frames.dim() == 4 and frames.shape[1] != 3:
        # se è CxTxHxW, permuta
        frames = frames.permute(1,0,2,3)  # T,C,H,W

    T = frames.shape[0]
    i = 0
    while i + clip_len <= T:
        sub = frames[i:i+clip_len]         # (clip_len, C, H, W)
        sub = sub.permute(1,0,2,3)         # C, T, H, W
        yield i, i+clip_len, sub
        i += step
