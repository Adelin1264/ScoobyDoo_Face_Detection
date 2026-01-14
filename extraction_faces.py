import os
import cv2
import numpy as np
import random
from glob import glob
from tqdm import tqdm  # pip install tqdm (optional, for progress bar)

# --- CONFIGURATION ---
BASE_DIR = "antrenare" 
CHARACTERS = ["fred", "velma", "daphne", "shaggy"]
PATCH_SIZE = (48, 48)  # <--- UPDATED to 48x48
POS_PER_IMG = 2        # 1 original + 1 flipped
NEG_PER_IMG = 5        # 5 random background patches per image
OUTPUT_DIR = "processed_data" 
DEBUG_IMG_DIR = "dataset" # <--- New folder to see ALL images

def intersection_over_union(boxA, boxB):
    # Determine the (x, y) coordinates of the intersection rectangle
    xA = max(boxA[0], boxB[0])
    yA = max(boxA[1], boxB[1])
    xB = min(boxA[2], boxB[2])
    yB = min(boxA[3], boxB[3])

    interArea = max(0, xB - xA + 1) * max(0, yB - yA + 1)
    boxAArea = (boxA[2] - boxA[0] + 1) * (boxA[3] - boxA[1] + 1)
    boxBArea = (boxB[2] - boxB[0] + 1) * (boxB[3] - boxB[1] + 1)

    iou = interArea / float(boxAArea + boxBArea - interArea)
    return iou

def load_annotations(char_name):
    annotation_file = os.path.join(BASE_DIR, f"{char_name}_annotations.txt")
    gt_dict = {}
    if not os.path.exists(annotation_file):
        print(f"[WARNING] File not found: {annotation_file}")
        return {}

    with open(annotation_file, 'r') as f:
        lines = f.readlines()
        for line in lines:
            parts = line.strip().split()
            filename = parts[0]
            bbox = [int(parts[1]), int(parts[2]), int(parts[3]), int(parts[4])]
            
            if filename not in gt_dict:
                gt_dict[filename] = []
            gt_dict[filename].append(bbox)
    return gt_dict

def extract_patches():
    positives = []
    negatives = []
    
    # Prepare directories for visual inspection
    if not os.path.exists(os.path.join(DEBUG_IMG_DIR, "positives")):
        os.makedirs(os.path.join(DEBUG_IMG_DIR, "positives"))
    if not os.path.exists(os.path.join(DEBUG_IMG_DIR, "negatives")):
        os.makedirs(os.path.join(DEBUG_IMG_DIR, "negatives"))

    print(f"[INFO] Starting Extraction. Patch Size: {PATCH_SIZE}")

    total_pos_count = 0
    total_neg_count = 0

    for char in CHARACTERS:
        print(f"Processing {char}...")
        img_folder = os.path.join(BASE_DIR, char)
        gt_dict = load_annotations(char)
        image_paths = sorted(glob(os.path.join(img_folder, "*.jpg")))
        
        for img_path in image_paths:
            filename = os.path.basename(img_path)
            image = cv2.imread(img_path)
            if image is None: continue
                
            img_h, img_w, _ = image.shape
            
            # --- 1. EXTRACT POSITIVES (ALL FACES) ---
            if filename in gt_dict:
                faces = gt_dict[filename]
                for bbox in faces:
                    x1, y1, x2, y2 = bbox
                    
                    # Context Padding (10%)
                    w = x2 - x1
                    h = y2 - y1
                    pad_w = int(w * 0.1)
                    pad_h = int(h * 0.1)
                    
                    x1 = max(0, x1 - pad_w)
                    y1 = max(0, y1 - pad_h)
                    x2 = min(img_w, x2 + pad_w)
                    y2 = min(img_h, y2 + pad_h)
                    
                    face_patch = image[y1:y2, x1:x2]
                    
                    if face_patch.size > 0:
                        face_resized = cv2.resize(face_patch, PATCH_SIZE)
                        
                        # Save Original
                        positives.append(face_resized)
                        cv2.imwrite(f"{DEBUG_IMG_DIR}/positives/{char}_{total_pos_count}.jpg", face_resized)
                        total_pos_count += 1
                        
                        # Save Flipped
                        face_flipped = cv2.flip(face_resized, 1)
                        positives.append(face_flipped)
                        cv2.imwrite(f"{DEBUG_IMG_DIR}/positives/{char}_{total_pos_count}_flip.jpg", face_flipped)
                        total_pos_count += 1

            # --- 2. EXTRACT NEGATIVES (RANDOM BACKGROUNDS) ---
            count = 0
            attempts = 0
            while count < NEG_PER_IMG and attempts < 50:
                attempts += 1
                rnd_h = random.randint(40, 150)
                rnd_w = int(rnd_h * 0.8) # Keep mostly vertical aspect ratio
                
                if rnd_h >= img_h or rnd_w >= img_w: continue
                
                rnd_x = random.randint(0, img_w - rnd_w)
                rnd_y = random.randint(0, img_h - rnd_h)
                candidate_box = [rnd_x, rnd_y, rnd_x + rnd_w, rnd_y + rnd_h]
                
                # Check Overlap with Faces
                overlaps_face = False
                if filename in gt_dict:
                    for face_box in gt_dict[filename]:
                        if intersection_over_union(candidate_box, face_box) > 0.3:
                            overlaps_face = True
                            break
                
                if not overlaps_face:
                    neg_patch = image[rnd_y:rnd_y+rnd_h, rnd_x:rnd_x+rnd_w]
                    neg_resized = cv2.resize(neg_patch, PATCH_SIZE)
                    negatives.append(neg_resized)
                    
                    # Save Negative for inspection
                    cv2.imwrite(f"{DEBUG_IMG_DIR}/negatives/{char}_{total_neg_count}.jpg", neg_resized)
                    total_neg_count += 1
                    count += 1

    # Convert and Save Numpy Arrays
    positives = np.array(positives)
    negatives = np.array(negatives)
    
    if not os.path.exists(OUTPUT_DIR):
        os.makedirs(OUTPUT_DIR)
        
    np.save(os.path.join(OUTPUT_DIR, 'positives.npy'), positives)
    np.save(os.path.join(OUTPUT_DIR, 'negatives.npy'), negatives)
    
    print(f"\n--- SUCCESS ---")
    print(f"Positives saved: {len(positives)}")
    print(f"Negatives saved: {len(negatives)}")
    print(f"Numpy files saved to: {OUTPUT_DIR}/")
    print(f"Images available for inspection in: {DEBUG_IMG_DIR}/")

if __name__ == "__main__":
    extract_patches()