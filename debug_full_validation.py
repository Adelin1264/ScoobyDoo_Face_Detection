import torch
import torch.nn as nn
import cv2
import numpy as np
import os
from glob import glob

# --- CONFIGURATION ---
VALIDATION_DIR = "validare/validare"
MODEL_PATH = "models/scooby_model_v2.pth" # Using V2 model
PATCH_SIZE = 48
STRIDE = 10         # Step size (smaller = slower but more accurate)
SCALE_FACTOR = 0.8  # Pyramid scale
CONFIDENCE_THR = 0.97 # High threshold to reduce false positives
NMS_THRESH = 0.3    # Overlap threshold for merging boxes

# --- 1. MODEL DEFINITION ---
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

# --- 2. NMS FUNCTION (Cleans up the messy boxes) ---
def non_maximum_suppression(boxes, scores, iou_threshold):
    if len(boxes) == 0: return []
    boxes = np.array(boxes)
    scores = np.array(scores)
    pick = []

    x1 = boxes[:, 0]
    y1 = boxes[:, 1]
    x2 = boxes[:, 2]
    y2 = boxes[:, 3]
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
        
        # Delete indices that overlap too much
        idxs = np.delete(idxs, np.concatenate(([0], np.where(overlap > iou_threshold)[0] + 1)))

    return pick

# --- 3. MAIN LOOP ---
def run_validation_demo():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[INFO] Using device: {device}")

    # Load Model
    if not os.path.exists(MODEL_PATH):
        print(f"Error: {MODEL_PATH} not found. Train v2 first!")
        return
        
    model = SimpleCNN().to(device)
    model.load_state_dict(torch.load(MODEL_PATH))
    model.eval()

    # Get Images
    image_paths = sorted(glob(os.path.join(VALIDATION_DIR, "*.jpg")))
    print(f"[INFO] Found {len(image_paths)} images in {VALIDATION_DIR}")

    for img_path in image_paths:
        original_img = cv2.imread(img_path)
        if original_img is None: continue
        
        filename = os.path.basename(img_path)
        print(f"Processing {filename}...", end="")

        img = original_img.copy()
        current_scale = 1.0
        
        detections = [] # Stores (x, y, x2, y2)
        scores_list = []

        # --- SLIDING WINDOW + PYRAMID ---
        while img.shape[0] >= PATCH_SIZE and img.shape[1] >= PATCH_SIZE:
            h, w, _ = img.shape
            windows = []
            coords = []
            
            for y in range(0, h - PATCH_SIZE, STRIDE):
                for x in range(0, w - PATCH_SIZE, STRIDE):
                    window = img[y:y+PATCH_SIZE, x:x+PATCH_SIZE]
                    window_norm = window.astype(np.float32) / 255.0
                    window_t = np.transpose(window_norm, (2, 0, 1))
                    windows.append(window_t)
                    coords.append((x, y))

            if not windows: break

            # Batch Inference
            batch = torch.tensor(np.array(windows)).to(device)
            with torch.no_grad():
                outputs = model(batch)
                probs = torch.softmax(outputs, dim=1)
                
            probs = probs.cpu().numpy()
            
            # Collect Candidates
            for i, prob in enumerate(probs):
                score = prob[1]
                if score > CONFIDENCE_THR:
                    x, y = coords[i]
                    # Project back to original coordinates
                    real_x = int(x / current_scale)
                    real_y = int(y / current_scale)
                    real_w = int(PATCH_SIZE / current_scale)
                    real_h = int(PATCH_SIZE / current_scale)
                    
                    detections.append([real_x, real_y, real_x + real_w, real_y + real_h])
                    scores_list.append(score)

            # Downscale
            img = cv2.resize(img, (int(w * SCALE_FACTOR), int(h * SCALE_FACTOR)))
            current_scale *= SCALE_FACTOR

        # --- APPLY NMS ---
        if len(detections) > 0:
            picked_indices = non_maximum_suppression(detections, scores_list, NMS_THRESH)
            final_detections = [detections[i] for i in picked_indices]
            final_scores = [scores_list[i] for i in picked_indices]
            print(f" Found {len(final_detections)} faces.")
        else:
            final_detections = []
            print(" No faces found.")

        # --- DRAW ---
        display_img = original_img.copy()
        for i, (x1, y1, x2, y2) in enumerate(final_detections):
            score = final_scores[i]
            cv2.rectangle(display_img, (x1, y1), (x2, y2), (0, 255, 0), 2)
            cv2.putText(display_img, f"{score:.2f}", (x1, y1 - 5), 
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 2)

        # --- SHOW ---
        cv2.imshow("Validation Viewer (Press SPACE for next)", display_img)
        key = cv2.waitKey(0) 
        if key == ord('q'):
            break

    cv2.destroyAllWindows()

if __name__ == "__main__":
    run_validation_demo()