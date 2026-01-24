import os
import cv2
import numpy as np
from glob import glob

# --- CONFIGURATION ---
BASE_DIR = "antrenare"
OUTPUT_DIR = "processed_data_task2"
PATCH_SIZE = (48, 48)

# Mapping for the files we want to create
CLASSES = ["fred", "velma", "daphne", "shaggy", "unknown"]

def load_annotations(char_name):
    # Reads annotations and returns list of [x1, y1, x2, y2, label]
    annotation_file = os.path.join(BASE_DIR, f"{char_name}_annotations.txt")
    img_data = {}
    
    if not os.path.exists(annotation_file):
        print(f"Warning: {annotation_file} not found")
        return {}

    with open(annotation_file, 'r') as f:
        for line in f:
            parts = line.strip().split()
            filename = parts[0]
            bbox = [int(p) for p in parts[1:5]]
            label = parts[5].lower() # The 6th element is the label
            
            if filename not in img_data:
                img_data[filename] = []
            img_data[filename].append(bbox + [label])
            
    return img_data

def extract_task2_data():
    if not os.path.exists(OUTPUT_DIR):
        os.makedirs(OUTPUT_DIR)
        
    # Storage for each class
    data_store = {cls: [] for cls in CLASSES}
    
    print("[INFO] Extracting labeled faces for Task 2...")
    
    # We scan all folders
    for folder_char in ["fred", "velma", "daphne", "shaggy"]:
        path = os.path.join(BASE_DIR, folder_char)
        gt_dict = load_annotations(folder_char)
        
        for img_path in sorted(glob(os.path.join(path, "*.jpg"))):
            filename = os.path.basename(img_path)
            img = cv2.imread(img_path)
            if img is None: continue
            
            h_img, w_img, _ = img.shape
            
            if filename in gt_dict:
                for entry in gt_dict[filename]:
                    x1, y1, x2, y2, label = entry
                    
                    # Pad context
                    w, h = x2 - x1, y2 - y1
                    pad_w, pad_h = int(w*0.1), int(h*0.1)
                    
                    x1 = max(0, x1 - pad_w)
                    y1 = max(0, y1 - pad_h)
                    x2 = min(w_img, x2 + pad_w)
                    y2 = min(h_img, y2 + pad_h)
                    
                    face = img[y1:y2, x1:x2]
                    if face.size == 0: continue
                    
                    face_resized = cv2.resize(face, PATCH_SIZE)
                    
                    # Assign to correct bucket
                    if label in CLASSES:
                        data_store[label].append(face_resized)
                        # Add flip augmentation for everyone
                        data_store[label].append(cv2.flip(face_resized, 1))
                    else:
                        # Fallback for typos or unexpected labels
                        data_store['unknown'].append(face_resized)
                        data_store['unknown'].append(cv2.flip(face_resized, 1))

    # Save to disk
    for cls in CLASSES:
        arr = np.array(data_store[cls])
        save_path = os.path.join(OUTPUT_DIR, f"{cls}.npy")
        np.save(save_path, arr)
        print(f" -> Saved {cls}: {len(arr)} samples")

if __name__ == "__main__":
    extract_task2_data()