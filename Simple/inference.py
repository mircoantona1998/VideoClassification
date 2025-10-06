import torch
import torchvision
from torchvision import transforms
import cv2
import os
import csv

CLASSES = ["corretto", "non_corretto"]
CLIP_LEN = 16
IMG_SIZE = 112


transform = transforms.Compose([
    transforms.Resize((IMG_SIZE, IMG_SIZE)),
    transforms.ConvertImageDtype(torch.float32),
    transforms.Normalize(mean=[0.45,0.45,0.45], std=[0.225,0.225,0.225])
])


device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model = torchvision.models.video.r3d_18(pretrained=False)
model.fc = torch.nn.Linear(model.fc.in_features, len(CLASSES))
model.load_state_dict(torch.load("model.pth", map_location=device))
model = model.to(device)
model.eval()


def read_video_cv2(path, frame_skip=5, max_frames=64):
    cap = cv2.VideoCapture(path)
    frames = []
    i = 0
    while True:
        ret, frame = cap.read()
        if not ret:
            break
        if i % frame_skip == 0:   
            frame = cv2.resize(frame, (112, 112))
            frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            frame = torch.from_numpy(frame).permute(2, 0, 1)  
            frames.append(frame)
            if len(frames) >= max_frames:  
                break
        i += 1
    cap.release()
    return frames



def classify_video(path, threshold=0.8):
    frames = read_video_cv2(path)
    if len(frames) >= CLIP_LEN:
        start = torch.randint(0, len(frames)-CLIP_LEN, (1,)).item()
        clip = frames[start:start+CLIP_LEN]
    else:
        clip = frames + [frames[-1]]*(CLIP_LEN - len(frames))

    clip = torch.stack([transform(f) for f in clip])
    clip = clip.unsqueeze(0).permute(0,2,1,3,4).to(device)  

    with torch.no_grad():
        outputs = model(clip)
        pred = outputs.argmax(1).item()
        conf = torch.softmax(outputs, dim=1)[0][pred].item()

    if conf < threshold:
        return "non_corretto", conf
    else:
        return CLASSES[pred], conf



if __name__ == "__main__":
    input_folder = "test_videos" 
    output_csv = "risultati.csv"

    results = []
    for file in os.listdir(input_folder):
        if file.lower().endswith((".mp4", ".avi", ".mov", ".mkv")):
            path = os.path.join(input_folder, file)
            label, conf = classify_video(path)
            results.append([file, label, conf])
            print(f"{file}: {label} ({conf:.2f})")

    # Salva CSV
    with open(output_csv, mode="w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["video", "predizione", "confidenza"])
        writer.writerows(results)

    print(f"\nRisultati salvati in {output_csv}")
