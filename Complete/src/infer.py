import os
import argparse
import json
from glob import glob
import torch
from tqdm import tqdm
from models.build_model import build_r3d18, load_weights
from utils.video_io import read_video_frames, frames_to_tensor, make_frame_transform
from utils.windows import iter_windows
from utils.results import merge_events, label_to_result, summarize

def parse_args():
    ap = argparse.ArgumentParser()
    ap.add_argument("--videos_dir", type=str, required=True)
    ap.add_argument("--weights", type=str, required=True)
    ap.add_argument("--class_names_file", type=str, required=True)
    ap.add_argument("--clip_len", type=int, default=16)
    ap.add_argument("--step", type=int, default=8)   # finestre sovrapposte
    ap.add_argument("--img_size", type=int, default=112)
    ap.add_argument("--target_fps", type=int, default=2)
    ap.add_argument("--thr", type=float, default=0.6)
    ap.add_argument("--out_dir", type=str, default="outputs")
    ap.add_argument("--exts", type=str, default=".mp4,.avi,.mov,.mkv")
    return ap.parse_args()

def main():
    args = parse_args()
    os.makedirs(args.out_dir, exist_ok=True)

    with open(args.class_names_file, "r", encoding="utf-8") as f:
        class_names = [l.strip() for l in f if l.strip()]
    num_classes = len(class_names)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = build_r3d18(num_classes=num_classes, freeze_stem_and_layer1=False)
    model = load_weights(model, args.weights, map_location=device)
    model = model.to(device)
    model.eval()

    transform = make_frame_transform(args.img_size)

    exts = tuple(e.strip().lower() for e in args.exts.split(","))
    videos = [p for p in glob(os.path.join(args.videos_dir, "*")) if p.lower().endswith(exts)]
    if not videos:
        print("Nessun video trovato.")
        return

    for vp in tqdm(videos, desc="Inferenza"):
        try:
            raw_frames = read_video_frames(vp, target_fps=args.target_fps)  # list RGB
            T = len(raw_frames)
            frames_t = [transform(f) for f in raw_frames]  # ciascuno (C,H,W)
            # Genera finestre
            raw_events = []
            with torch.no_grad():
                for s, e, clip in iter_windows(torch.stack(frames_t, dim=0), clip_len=args.clip_len, step=args.step):
                    # clip è (C,T,H,W)
                    inputs = clip.unsqueeze(0).to(device)  # (1,C,T,H,W)
                    logits = model(inputs)
                    prob = torch.softmax(logits, dim=1)[0]
                    conf, idx = prob.max(dim=0)
                    label = class_names[idx.item()]
                    raw_events.append({"label": label, "start_idx": s, "end_idx": e, "conf": float(conf.item())})

            # merge eventi contigui con stessa etichetta
            merged = merge_events(raw_events, step=args.step)

            # costruisci output JSON con ID evento
            base = os.path.splitext(os.path.basename(vp))[0]
            events_json = []
            for i, ev in enumerate(merged, start=1):
                result = label_to_result(ev["label"])
                events_json.append({
                    "id": f"{i:03d}",
                    "t_start": round(ev["start_idx"] / args.target_fps, 2),
                    "t_end":   round(ev["end_idx"]   / args.target_fps, 2),
                    "action": ev["label"],
                    "confidence": round(ev["conf"], 3),
                    **result
                })

            out = {
                "clip_id": os.path.basename(vp),
                "duration_s": round(T / args.target_fps, 2),
                "events": events_json,
                "summary": summarize(events_json)
            }

            out_path = os.path.join(args.out_dir, os.path.splitext(os.path.basename(vp))[0] + ".json")
            with open(out_path, "w", encoding="utf-8") as f:
                json.dump(out, f, ensure_ascii=False, indent=2)
        except Exception as e:
            print(f"[ERRORE] {vp}: {e}")

    print(f"Fatto. JSON in: {args.out_dir}")

if __name__ == "__main__":
    main()
