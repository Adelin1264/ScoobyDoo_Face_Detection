import numpy as np
import os
from glob import glob
from ultralytics import YOLO

# --- CONFIG ---
VALIDATION_DIR = "testare/testare"
# IMPORTANT: Update path to the NEW run (v2)
MODEL_PATH = "runs/detect/scooby_yolo_run_v2/weights/best.pt" 
OUTPUT_ROOT = "evaluare/fisiere_solutie/342_Circiumaru_Adelin_v2/bonus"

ID_TO_NAME = {0: "fred", 1: "velma", 2: "daphne", 3: "shaggy", 4: "unknown"}

def generate_submission():
    if not os.path.exists(MODEL_PATH):
        print(f"Error: Model not found at {MODEL_PATH}")
        return
        
    print("[INFO] Loading YOLO model...")
    model = YOLO(MODEL_PATH)

    task1_dir = os.path.join(OUTPUT_ROOT, "task1")
    task2_dir = os.path.join(OUTPUT_ROOT, "task2")
    if not os.path.exists(task1_dir): os.makedirs(task1_dir)
    if not os.path.exists(task2_dir): os.makedirs(task2_dir)

    t1_dets, t1_scores, t1_files = [], [], []
    t2_data = {name: {"d": [], "s": [], "f": []} for name in ["fred", "velma", "daphne", "shaggy"]}

    print("[INFO] Running Inference (High Recall Mode)...")
    image_paths = sorted(glob(os.path.join(VALIDATION_DIR, "*.jpg")))

    for idx, img_path in enumerate(image_paths):
        if idx % 100 == 0: print(f"Processing {idx}/{len(image_paths)}...")
        filename = os.path.basename(img_path)
        
        # --- CRITICAL FIXES HERE ---
        # conf=0.01: Allow weak detections (Boosts Recall)
        # iou=0.5: Standard NMS threshold
        results = model.predict(img_path, conf=0.01, iou=0.5, verbose=False)
        
        result = results[0]
        boxes = result.boxes
        
        for box in boxes:
            coords = box.xyxy[0].cpu().numpy().astype(int)
            score = float(box.conf[0].cpu().numpy())
            cls_id = int(box.cls[0].cpu().numpy())
            
            # --- TASK 1 ---
            # Save EVERYTHING. Let the eval script sort by score.
            t1_dets.append(coords)
            t1_scores.append(score)
            t1_files.append(filename)
            
            # --- TASK 2 ---
            if cls_id in ID_TO_NAME:
                char_name = ID_TO_NAME[cls_id]
                if char_name in t2_data:
                    t2_data[char_name]["d"].append(coords)
                    t2_data[char_name]["s"].append(score)
                    t2_data[char_name]["f"].append(filename)

    # Save logic (Same as before)
    print(f"\n[INFO] Saving Task 1 Results...")
    np.save(os.path.join(task1_dir, "detections_all_faces.npy"), np.array(t1_dets))
    np.save(os.path.join(task1_dir, "scores_all_faces.npy"), np.array(t1_scores))
    np.save(os.path.join(task1_dir, "file_names_all_faces.npy"), np.array(t1_files))

    print(f"[INFO] Saving Task 2 Results...")
    for char, data in t2_data.items():
        np.save(os.path.join(task2_dir, f"detections_{char}.npy"), np.array(data["d"]))
        np.save(os.path.join(task2_dir, f"scores_{char}.npy"), np.array(data["s"]))
        np.save(os.path.join(task2_dir, f"file_names_{char}.npy"), np.array(data["f"]))

    print("[SUCCESS] Bonus submission generated.")

if __name__ == "__main__":
    generate_submission()