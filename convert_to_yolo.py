import os
import shutil
import cv2
import numpy as np
from glob import glob
from tqdm import tqdm

# --- CONFIG ---
BASE_DIR = "antrenare"
YOLO_ROOT = "datasets/scooby_yolo"  # Creates a new folder for YOLO data

# Class Mapping (YOLO needs 0-indexed IDs)
CLASS_MAP = {"fred": 0, "velma": 1, "daphne": 2, "shaggy": 3, "unknown": 4}

def convert_box(size, box):
    # Convert [x1, y1, x2, y2] to [x_center, y_center, width, height] normalized
    dw = 1. / size[0]
    dh = 1. / size[1]
    x = (box[0] + box[2]) / 2.0
    y = (box[1] + box[3]) / 2.0
    w = box[2] - box[0]
    h = box[3] - box[1]
    return (x * dw, y * dh, w * dw, h * dh)

def prepare_yolo_data():
    # 1. Create Directories
    dirs = [
        os.path.join(YOLO_ROOT, "images/train"),
        os.path.join(YOLO_ROOT, "labels/train"),
        os.path.join(YOLO_ROOT, "images/val"), 
        os.path.join(YOLO_ROOT, "labels/val") 
    ]
    for d in dirs:
        if not os.path.exists(d): os.makedirs(d)

    print("[INFO] Converting annotations to YOLO format...")
    
    # Store all annotations in memory first
    all_annots = {}

    for char in ["fred", "velma", "daphne", "shaggy"]:
        ann_file = os.path.join(BASE_DIR, f"{char}_annotations.txt")
        if not os.path.exists(ann_file): continue
        
        with open(ann_file, 'r') as f:
            for line in f:
                parts = line.strip().split()
                fname = parts[0]
                box = [float(p) for p in parts[1:5]]
                label = parts[5].lower()
                
                cls_id = CLASS_MAP.get(label, 4) # Default to 4 (unknown)
                full_path = os.path.join(BASE_DIR, char, fname)
                
                if full_path not in all_annots:
                    all_annots[full_path] = []
                all_annots[full_path].append((cls_id, box))

    # 2. Process Files
    print(f"Processing {len(all_annots)} images...")
    for img_path, entries in tqdm(all_annots.items()):
        img = cv2.imread(img_path)
        if img is None: continue
        h, w = img.shape[:2]
        
        # Build Label String
        label_str = ""
        for cls_id, box in entries:
            bb = convert_box((w, h), box)
            label_str += f"{cls_id} {bb[0]:.6f} {bb[1]:.6f} {bb[2]:.6f} {bb[3]:.6f}\n"
            
        base_name = os.path.basename(img_path)
        txt_name = base_name.replace(".jpg", ".txt")
        
        # Save to TRAIN
        shutil.copy(img_path, os.path.join(YOLO_ROOT, "images/train", base_name))
        with open(os.path.join(YOLO_ROOT, "labels/train", txt_name), "w") as f:
            f.write(label_str)
            
        # Save 10% to VAL for monitoring
        if np.random.rand() < 0.10: 
            shutil.copy(img_path, os.path.join(YOLO_ROOT, "images/val", base_name))
            with open(os.path.join(YOLO_ROOT, "labels/val", txt_name), "w") as f:
                f.write(label_str)

    # 3. Create data.yaml
    yaml_content = f"""
path: {os.path.abspath(YOLO_ROOT)}
train: images/train
val: images/val

names:
  0: fred
  1: velma
  2: daphne
  3: shaggy
  4: unknown
"""
    with open("data.yaml", "w") as f:
        f.write(yaml_content)
    
    print(f"[SUCCESS] YOLO dataset ready at {YOLO_ROOT}")

if __name__ == "__main__":
    prepare_yolo_data()