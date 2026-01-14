import torch
import torch.nn as nn
import cv2
import numpy as np
import os
import shutil
from glob import glob
from extraction_faces import load_annotations, intersection_over_union

# --- CONFIGURATION ---
BASE_DIR = "antrenare"
MODEL_PATH = "models/scooby_model_v1.pth"
HARD_NEG_FILE = "processed_data/hard_negatives.npy"
VISUALIZE_DIR = "dataset/hard_negatives" # Folder to see images
PATCH_SIZE = 48
CONF_THRESH = 0.95  # Confidence threshold to consider a "hard" error

# --- MODEL DEFINITION (Must match training) ---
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

def mine_hard_negatives():
    # 1. Setup Environment
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[INFO] Mining Hard Negatives on {device}...")
    
    if os.path.exists(VISUALIZE_DIR):
        shutil.rmtree(VISUALIZE_DIR) # Clear old images
    os.makedirs(VISUALIZE_DIR)
    
    # 2. Load Model
    if not os.path.exists(MODEL_PATH):
        print("Error: Model not found. Train v1 first.")
        return

    model = SimpleCNN().to(device)
    model.load_state_dict(torch.load(MODEL_PATH))
    model.eval()
    
    hard_negatives = []
    total_mined = 0
    
    # 3. Select Subset of Images (First 50 per character to save time)
    images_to_scan = []
    for char in ["fred", "velma", "daphne", "shaggy"]:
        folder = os.path.join(BASE_DIR, char)
        imgs = sorted(glob(os.path.join(folder, "*.jpg")))[:50] 
        images_to_scan.extend(imgs)

    print(f"[INFO] Scanning {len(images_to_scan)} images for false positives...")
    
    # 4. Scanning Loop
    for img_idx, img_path in enumerate(images_to_scan):
        filename = os.path.basename(img_path)
        char_name = os.path.basename(os.path.dirname(img_path))
        
        gt_dict = load_annotations(char_name)
        ground_truths = gt_dict.get(filename, [])
        
        img = cv2.imread(img_path)
        if img is None: continue
        
        h, w, _ = img.shape
        
        # Prepare Batch
        windows = []
        coords = []
        step = 12 # Fast scanning stride
        
        for y in range(0, h - PATCH_SIZE, step):
            for x in range(0, w - PATCH_SIZE, step):
                patch = img[y:y+PATCH_SIZE, x:x+PATCH_SIZE]
                # Preprocess
                patch_norm = patch.astype(np.float32) / 255.0
                patch_t = np.transpose(patch_norm, (2, 0, 1))
                windows.append(patch_t)
                coords.append((x,y))
                
        if not windows: continue
        
        # Inference
        batch = torch.tensor(np.array(windows)).to(device)
        with torch.no_grad():
            outputs = model(batch)
            scores = torch.softmax(outputs, dim=1)
            
        scores = scores.cpu().numpy()
        
        # Filter False Positives
        for i, score in enumerate(scores):
            face_prob = score[1]
            
            # If model is confident it's a face...
            if face_prob > CONF_THRESH:
                x, y = coords[i]
                pred_box = [x, y, x+PATCH_SIZE, y+PATCH_SIZE]
                
                # Check if it's actually a background (low IoU with GT)
                is_actually_face = False
                for gt in ground_truths:
                    if intersection_over_union(pred_box, gt) > 0.1:
                        is_actually_face = True
                        break
                
                if not is_actually_face:
                    # FOUND HARD NEGATIVE
                    bad_patch = img[y:y+PATCH_SIZE, x:x+PATCH_SIZE]
                    
                    # Store for training
                    hard_negatives.append(bad_patch)
                    
                    # Save for inspection
                    save_name = f"{VISUALIZE_DIR}/hard_neg_{total_mined:04d}_{face_prob:.2f}.jpg"
                    cv2.imwrite(save_name, bad_patch)
                    
                    total_mined += 1

        if img_idx % 10 == 0:
            print(f"Scanned {img_idx}/{len(images_to_scan)} images. Found {total_mined} hard negatives so far.")

    # 5. Save Results
    hard_negatives = np.array(hard_negatives)
    np.save(HARD_NEG_FILE, hard_negatives)
    
    print(f"\n[COMPLETE]")
    print(f"Total Hard Negatives Mined: {len(hard_negatives)}")
    print(f"Numpy file saved: {HARD_NEG_FILE}")
    print(f"Images saved for inspection: {VISUALIZE_DIR}/")

if __name__ == "__main__":
    mine_hard_negatives()