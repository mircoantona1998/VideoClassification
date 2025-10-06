import os
import argparse
from tqdm import tqdm
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from datasets.video_dataset import VideoDataset
from models.build_model import build_r3d18

def parse_args():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data_root", type=str, required=True)
    ap.add_argument("--epochs", type=int, default=20)
    ap.add_argument("--batch_size", type=int, default=4)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--clip_len", type=int, default=16)
    ap.add_argument("--img_size", type=int, default=112)
    ap.add_argument("--target_fps", type=int, default=2)
    ap.add_argument("--out", type=str, default="weights/r3d18_mvp.pth")
    ap.add_argument("--num_workers", type=int, default=4)
    return ap.parse_args()

def main():
    args = parse_args()
    os.makedirs(os.path.dirname(args.out), exist_ok=True)

    ds = VideoDataset(args.data_root, img_size=args.img_size, clip_len=args.clip_len, target_fps=args.target_fps)
    num_classes = len(ds.classes)
    with open("class_names.txt", "w", encoding="utf-8") as f:
        for c in ds.classes:
            f.write(c + "\n")
    print(f"Classi: {ds.classes}")

    dl = DataLoader(ds, batch_size=args.batch_size, shuffle=True, num_workers=args.num_workers, pin_memory=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = build_r3d18(num_classes=num_classes, freeze_stem_and_layer1=True).to(device)

    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)

    for epoch in range(1, args.epochs+1):
        model.train()
        total_loss, correct, count = 0.0, 0, 0
        pbar = tqdm(dl, desc=f"Epoch {epoch}/{args.epochs}")
        for clips, labels in pbar:
            # clips: (B, C, T, H, W)
            clips = clips.to(device, non_blocking=True)
            labels = labels.to(device, non_blocking=True)

            optimizer.zero_grad()
            logits = model(clips)  # (B, num_classes)
            loss = criterion(logits, labels)
            loss.backward()
            optimizer.step()

            total_loss += loss.item() * clips.size(0)
            preds = logits.argmax(dim=1)
            correct += (preds == labels).sum().item()
            count += clips.size(0)
            pbar.set_postfix(loss=total_loss/count, acc=correct/max(count,1))

        print(f"[Epoch {epoch}] loss={total_loss/count:.4f}, acc={correct/count:.4f}")

    torch.save(model.state_dict(), args.out)
    print(f"Modello salvato in: {args.out}")

if __name__ == "__main__":
    main()
