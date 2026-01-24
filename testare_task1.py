import torch
import torch.nn as nn
import cv2
import numpy as np
import os
from glob import glob

# --- CONFIGURATION ---
VALIDATION_DIR = "testare/testare"
MODEL_PATH = "models/scooby_model_v2.pth"
OUTPUT_DIR = "evaluare/fisiere_solutie/342_Circiumaru_Adelin_v2/task1"

# Parameters (Must match your best tests)
PATCH_SIZE = 48
STRIDE = 8          # Smaller stride = better accuracy (but slower)
SCALE_FACTOR = 0.85 # Higher factor (e.g. 0.9) = more scales = better accuracy
CONFIDENCE_THR = 0.95
NMS_THRESH = 0.3

# --- MODEL DEFINITION ---
class SimpleCNN(nn.Module):
    def __init__(self):
        super(SimpleCNN, self).__init__()
        self.conv1 = nn.Conv2d(3, 32, kernel_size=3, padding=1)
        self.relu1 = nn.ReLU()
        self.pool1 = nn.MaxPool2d(2, 2)
        self.conv2 = nn.Conv2d(32, 64, kernel_size=3, padding=1)
        self.relu2 = nn.ReLU()
        self.pool2 = nn.MaxPool2d(2, 2)
        self.conv3 = nn.Conv2d(64, 128, kernel_size=3, padding=1)
        self.relu3 = nn.ReLU()
        self.pool3 = nn.MaxPool2d(2, 2)
        self.flatten = nn.Flatten()
        self.fc1 = nn.Linear(128 * 6 * 6, 512)
        self.dropout = nn.Dropout(0.5)
        self.relu4 = nn.ReLU()
        self.fc2 = nn.Linear(512, 2)

    def forward(self, x):
        x = self.pool1(self.relu1(self.conv1(x)))
        x = self.pool2(self.relu2(self.conv2(x)))
        x = self.pool3(self.relu3(self.conv3(x)))
        x = self.flatten(x)
        x = self.dropout(self.relu4(self.fc1(x)))
        x = self.fc2(x)
        return x

def non_maximum_suppression(boxes, scores, iou_threshold):
    if len(boxes) == 0: return []
    boxes = np.array(boxes)
    scores = np.array(scores)
    pick = []
    x1 = boxes[:, 0]; y1 = boxes[:, 1]; x2 = boxes[:, 2]; y2 = boxes[:, 3]
    area = (x2 - x1 + 1) * (y2 - y1 + 1)
    idxs = np.argsort(scores)[::-1]

    while len(idxs) > 0:
        last = len(idxs) - 1
        i = idxs[0]
        pick.append(i)
        xx1 = np.maximum(x1[i], x1[idxs[1:]])
        yy1 = np.maximum(y1[i], y1[idxs[1:]])
        xx2 = np.minimum(x2[i], x2[idxs[1:]])
        yy2 = np.minimum(y2[i], y2[idxs[1:]])
        w = np.maximum(0, xx2 - xx1 + 1)
        h = np.maximum(0, yy2 - yy1 + 1)
        overlap = (w * h) / area[idxs[1:]]
        idxs = np.delete(idxs, np.concatenate(([0], np.where(overlap > iou_threshold)[0] + 1)))
    return pick

def generate_submission():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[INFO] Generating submission on {device}...")
    
    if not os.path.exists(OUTPUT_DIR):
        os.makedirs(OUTPUT_DIR)

    model = SimpleCNN().to(device)
    model.load_state_dict(torch.load(MODEL_PATH))
    model.eval()

    image_paths = sorted(glob(os.path.join(VALIDATION_DIR, "*.jpg")))
    
    # Lists to store final results
    all_detections = []
    all_scores = []
    all_filenames = []

    for i, img_path in enumerate(image_paths):
        filename = os.path.basename(img_path)
        print(f"Processing {i+1}/{len(image_paths)}: {filename}")
        
        img = cv2.imread(img_path)
        if img is None: continue
        
        # --- Inference Logic ---
        current_scale = 1.0
        img_copy = img.copy()
        
        batch_boxes = []
        batch_scores = []

        while img_copy.shape[0] >= PATCH_SIZE and img_copy.shape[1] >= PATCH_SIZE:
            h, w, _ = img_copy.shape
            windows = []
            coords = []
            
            for y in range(0, h - PATCH_SIZE, STRIDE):
                for x in range(0, w - PATCH_SIZE, STRIDE):
                    window = img_copy[y:y+PATCH_SIZE, x:x+PATCH_SIZE]
                    window = window.astype(np.float32) / 255.0
                    windows.append(np.transpose(window, (2, 0, 1)))
                    coords.append((x, y))

            if windows:
                # Process in chunks to avoid GPU OOM
                chunk_size = 512
                for k in range(0, len(windows), chunk_size):
                    batch = torch.tensor(np.array(windows[k:k+chunk_size])).to(device)
                    with torch.no_grad():
                        outputs = model(batch)
                        scores = torch.softmax(outputs, dim=1).cpu().numpy()
                    
                    for j, score in enumerate(scores):
                        if score[1] > CONFIDENCE_THR:
                            x, y = coords[k+j]
                            real_x = int(x / current_scale)
                            real_y = int(y / current_scale)
                            real_w = int(PATCH_SIZE / current_scale)
                            real_h = int(PATCH_SIZE / current_scale)
                            batch_boxes.append([real_x, real_y, real_x + real_w, real_y + real_h])
                            batch_scores.append(score[1])

            img_copy = cv2.resize(img_copy, (int(w * SCALE_FACTOR), int(h * SCALE_FACTOR)))
            current_scale *= SCALE_FACTOR

        # --- NMS per image ---
        if len(batch_boxes) > 0:
            picked = non_maximum_suppression(batch_boxes, batch_scores, NMS_THRESH)
            for p in picked:
                all_detections.append(batch_boxes[p])
                all_scores.append(batch_scores[p])
                all_filenames.append(filename)

    # --- SAVE ARRAYS ---
    np.save(os.path.join(OUTPUT_DIR, "detections_all_faces.npy"), np.array(all_detections))
    np.save(os.path.join(OUTPUT_DIR, "scores_all_faces.npy"), np.array(all_scores))
    np.save(os.path.join(OUTPUT_DIR, "file_names_all_faces.npy"), np.array(all_filenames))
    
    print("\n[DONE] Submission files generated in:", OUTPUT_DIR)

if __name__ == "__main__":
    generate_submission()