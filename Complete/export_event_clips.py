import os
import json
import argparse
from glob import glob
import cv2
import math

def parse_args():
    ap = argparse.ArgumentParser(description="Esporta mini-clip evento usando SOLO OpenCV")
    ap.add_argument("--outputs_dir", default="outputs", help="Cartella con i file JSON")
    ap.add_argument("--videos_dir", default="input_videos", help="Cartella con i video originali")
    ap.add_argument("--out_dir", default="event_clips", help="Cartella base di export (sottocartelle per action)")
    ap.add_argument("--min_conf", type=float, default=0.0, help="Soglia minima di confidenza evento")
    ap.add_argument("--exclude_bg", action="store_true", help="Esclude action 'background' se presente")
    ap.add_argument("--pre_pad", type=float, default=0.0, help="Padding in secondi PRIMA dell'evento")
    ap.add_argument("--post_pad", type=float, default=0.0, help="Padding in secondi DOPO l'evento")
    ap.add_argument("--exts", default=".mp4,.avi,.mov,.mkv", help="Estensioni da provare se clip_id non esiste tale e quale")
    ap.add_argument("--dry_run", action="store_true", help="Non esporta, stampa solo cosa farebbe")
    return ap.parse_args()

def sanitize(s: str) -> str:
    return "".join(c if c.isalnum() or c in ("_", "-", ".", " ") else "_" for c in s)

def find_video(videos_dir: str, clip_id: str, exts_tuple):
    exact = os.path.join(videos_dir, clip_id)
    if os.path.isfile(exact):
        return exact
    base = os.path.splitext(clip_id)[0]
    for ext in exts_tuple:
        cand = os.path.join(videos_dir, base + ext)
        if os.path.isfile(cand):
            return cand
    return None

def cut_clip_opencv(src_path: str, dst_path: str, t_start: float, t_end: float) -> bool:
    """
    Taglia [t_start, t_end] usando OpenCV (solo video, niente audio).
    Re-encoda con codec 'mp4v' (output .mp4).
    """
    cap = cv2.VideoCapture(src_path)
    if not cap.isOpened():
        print(f"  [ERR] Non apro il video sorgente: {src_path}")
        return False

    fps = cap.get(cv2.CAP_PROP_FPS)
    if not fps or fps <= 1e-3:
        fps = 25.0  # fallback
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    width  = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

    # calcolo frame start/end (clamp ai limiti)
    start_f = max(0, int(math.floor(t_start * fps)))
    end_f   = max(0, int(math.ceil(t_end   * fps)))
    end_f   = min(end_f, total_frames)

    if end_f <= start_f:
        print("  [SKIP] durata non positiva (end <= start)")
        cap.release()
        return False

    os.makedirs(os.path.dirname(dst_path), exist_ok=True)

    # writer (mp4v) — puoi cambiare in 'XVID' se preferisci AVI
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    out = cv2.VideoWriter(dst_path, fourcc, fps, (width, height))
    if not out.isOpened():
        print(f"  [ERR] Non apro il writer: {dst_path}")
        cap.release()
        return False

    # posiziona al frame iniziale
    cap.set(cv2.CAP_PROP_POS_FRAMES, start_f)

    # loop di copia frame
    cur = start_f
    ok_frames = 0
    while cur < end_f:
        ret, frame = cap.read()
        if not ret:
            break
        out.write(frame)
        cur += 1
        ok_frames += 1

    out.release()
    cap.release()

    if ok_frames == 0:
        print("  [WARN] Nessun frame scritto (clip vuota?)")
        return False

    return True

def main():
    args = parse_args()
    exts = tuple(e.strip().lower() for e in args.exts.split(","))

    json_files = sorted(glob(os.path.join(args.outputs_dir, "*.json")))
    if not json_files:
        print(f"Nessun JSON trovato in {args.outputs_dir}")
        return

    total_events = 0
    exported = 0
    missing_videos = 0

    for jp in json_files:
        try:
            with open(jp, "r", encoding="utf-8") as f:
                data = json.load(f)
        except Exception as e:
            print(f"[ERR] JSON malformato: {jp} -> {e}")
            continue

        clip_id = data.get("clip_id")
        duration_s = float(data.get("duration_s", 0.0))
        events = data.get("events", [])

        video_path = find_video(args.videos_dir, clip_id, exts)
        if not video_path:
            print(f"[MISS] Video non trovato per clip_id={clip_id}")
            missing_videos += 1
            continue

        base_name = os.path.splitext(os.path.basename(clip_id))[0]

        for ev in events:
            total_events += 1
            action = ev.get("action", "unknown")
            if args.exclude_bg and action == "background":
                continue

            conf = float(ev.get("confidence", 0.0))
            if conf < args.min_conf:
                continue

            # tempi + padding
            t0 = max(0.0, float(ev.get("t_start", 0.0)) - args.pre_pad)
            t1 = float(ev.get("t_end", 0.0)) + args.post_pad
            if duration_s > 0:
                t1 = min(t1, duration_s)

            ev_id = str(ev.get("id", f"ev_{int(t0*1000)}"))

            # path output per action
            action_dir = os.path.join(args.out_dir, sanitize(action))
            os.makedirs(action_dir, exist_ok=True)

            out_name = f"{sanitize(base_name)}_{sanitize(ev_id)}_{sanitize(action)}_{t0:.2f}-{t1:.2f}.mp4"
            out_path = os.path.join(action_dir, out_name)

            print(f"[CUT] {os.path.basename(video_path)}  ->  {action}/{out_name}")
            if args.dry_run:
                continue

            ok = cut_clip_opencv(video_path, out_path, t0, t1)
            if ok:
                exported += 1

    print("\n=== Riepilogo ===")
    print(f"Eventi totali letti: {total_events}")
    print(f"Clip esportate:      {exported}")
    print(f"Video mancanti:      {missing_videos}")
    print(f"Output directory:    {os.path.abspath(args.out_dir)}")

if __name__ == "__main__":
    main()
