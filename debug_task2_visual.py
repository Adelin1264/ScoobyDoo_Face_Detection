import torch
import torch.nn as nn
import cv2
import numpy as np
import os
from glob import glob

# --- CONFIGURATION ---
VALIDATION_DIR = "testare/testare"
MODEL_DETECTOR = "models/scooby_model_v2.pth"     # Task 1 Model
MODEL_CLASSIFIER = "models/scooby_model_task2.pth" # Task 2 Model

PATCH_SIZE = 48
STRIDE = 10           # Faster for debugging
SCALE_FACTOR = 0.85
CONF_THR_DET = 0.95   # Detection Threshold
NMS_THRESH = 0.3

# BGR Colors (Blue, Green, Red)
COLORS = {
    "fred":   (255, 0, 0),    # Blue
    "velma":  (255, 0, 255),  # Purple/Magenta
    "daphne": (0, 255, 255),  # Yellow
    "shaggy": (0, 255, 0),    # Green
    "unknown":(128, 128, 128) # Gray
}

# ID Mapping (Must match your training!)
ID_TO_CLASS = {0: "fred", 1: "velma", 2: "daphne", 3: "shaggy", 4: "unknown"}

# --- MODEL DEFINITIONS ---
class DetectorCNN(nn.Module):
    def __init__(self):
        super(DetectorCNN, self).__init__()
        self.conv1 = nn.Conv2d(3, 32, 3, 1, 1); self.relu1 = nn.ReLU(); self.pool1 = nn.MaxPool2d(2)
        self.conv2 = nn.Conv2d(32, 64, 3, 1, 1); self.relu2 = nn.ReLU(); self.pool2 = nn.MaxPool2d(2)
        self.conv3 = nn.Conv2d(64, 128, 3, 1, 1); self.relu3 = nn.ReLU(); self.pool3 = nn.MaxPool2d(2)
        self.flatten = nn.Flatten()
        self.fc1 = nn.Linear(128*6*6, 512); self.dropout = nn.Dropout(0.5); self.relu4 = nn.ReLU()
        self.fc2 = nn.Linear(512, 2)
    def forward(self, x):
        x = self.pool1(self.relu1(self.conv1(x)))
        x = self.pool2(self.relu2(self.conv2(x)))
        x = self.pool3(self.relu3(self.conv3(x)))
        x = self.flatten(x)
        x = self.dropout(self.relu4(self.fc1(x)))
        return self.fc2(x)

class ClassifierCNN(nn.Module):
    def __init__(self):
        super(ClassifierCNN, self).__init__()
        self.conv1 = nn.Conv2d(3, 32, 3, 1, 1); self.relu1 = nn.ReLU(); self.pool1 = nn.MaxPool2d(2)
        self.conv2 = nn.Conv2d(32, 64, 3, 1, 1); self.relu2 = nn.ReLU(); self.pool2 = nn.MaxPool2d(2)
        self.conv3 = nn.Conv2d(64, 128, 3, 1, 1); self.relu3 = nn.ReLU(); self.pool3 = nn.MaxPool2d(2)
        self.flatten = nn.Flatten()
        self.fc1 = nn.Linear(128*6*6, 512); self.dropout = nn.Dropout(0.5); self.relu4 = nn.ReLU()
        self.fc2 = nn.Linear(512, 5) # 5 Classes
    def forward(self, x):
        x = self.pool1(self.relu1(self.conv1(x)))
        x = self.pool2(self.relu2(self.conv2(x)))
        x = self.pool3(self.relu3(self.conv3(x)))
        x = self.flatten(x)
        x = self.dropout(self.relu4(self.fc1(x)))
        return self.fc2(x)

def non_maximum_suppression(boxes, scores, iou_threshold):
    if len(boxes) == 0: return []
    boxes = np.array(boxes)
    scores = np.array(scores)
    pick = []
    x1 = boxes[:,0]; y1 = boxes[:,1]; x2 = boxes[:,2]; y2 = boxes[:,3]
    area = (x2-x1+1) * (y2-y1+1)
    idxs = np.argsort(scores)[::-1]
    while len(idxs) > 0:
        i = idxs[0]
        pick.append(i)
        xx1 = np.maximum(x1[i], x1[idxs[1:]]); yy1 = np.maximum(y1[i], y1[idxs[1:]])
        xx2 = np.minimum(x2[i], x2[idxs[1:]]); yy2 = np.minimum(y2[i], y2[idxs[1:]])
        w = np.maximum(0, xx2-xx1+1); h = np.maximum(0, yy2-yy1+1)
        overlap = (w*h) / area[idxs[1:]]
        idxs = np.delete(idxs, np.concatenate(([0], np.where(overlap > iou_threshold)[0] + 1)))
    return pick

def debug_pipeline():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[INFO] Using {device} for visual debugging...")

    # Load Models
    detector = DetectorCNN().to(device)
    detector.load_state_dict(torch.load(MODEL_DETECTOR))
    detector.eval()

    classifier = ClassifierCNN().to(device)
    classifier.load_state_dict(torch.load(MODEL_CLASSIFIER))
    classifier.eval()

    image_paths = sorted(glob(os.path.join(VALIDATION_DIR, "*.jpg")))

    for img_path in image_paths:
        filename = os.path.basename(img_path)
        img = cv2.imread(img_path)
        if img is None: continue
        h_img, w_img, _ = img.shape
        
        display_img = img.copy()

        # --- 1. DETECTION ---
        img_copy = img.copy()
        current_scale = 1.0
        batch_boxes = []
        batch_scores_det = []
        
        # Sliding Window
        while img_copy.shape[0] >= PATCH_SIZE and img_copy.shape[1] >= PATCH_SIZE:
            h, w, _ = img_copy.shape
            windows = []
            coords = []
            for y in range(0, h-PATCH_SIZE, STRIDE):
                for x in range(0, w-PATCH_SIZE, STRIDE):
                    win = img_copy[y:y+PATCH_SIZE, x:x+PATCH_SIZE]
                    win = win.astype(np.float32)/255.0
                    windows.append(np.transpose(win, (2,0,1)))
                    coords.append((x,y))
            
            if windows:
                # Process chunks
                for k in range(0, len(windows), 256):
                    batch = torch.tensor(np.array(windows[k:k+256])).to(device)
                    with torch.no_grad():
                        out = detector(batch)
                        probs = torch.softmax(out, dim=1).cpu().numpy()
                    
                    for j, p in enumerate(probs):
                        if p[1] > CONF_THR_DET:
                            x, y = coords[k+j]
                            rx, ry = int(x/current_scale), int(y/current_scale)
                            rs = int(PATCH_SIZE/current_scale)
                            batch_boxes.append([rx, ry, rx+rs, ry+rs])
                            batch_scores_det.append(p[1])
            
            img_copy = cv2.resize(img_copy, (int(w*SCALE_FACTOR), int(h*SCALE_FACTOR)))
            current_scale *= SCALE_FACTOR

        # NMS
        final_boxes = []
        if len(batch_boxes) > 0:
            picked = non_maximum_suppression(batch_boxes, batch_scores_det, NMS_THRESH)
            final_boxes = [batch_boxes[p] for p in picked]
        
        print(f"Image: {filename} | Faces Detected: {len(final_boxes)}")

        # --- 2. CLASSIFICATION & DRAWING ---
        for box in final_boxes:
            x1, y1, x2, y2 = box
            
            # Crop
            face_crop = img[max(0,y1):min(h_img,y2), max(0,x1):min(w_img,x2)]
            if face_crop.size == 0: continue
            
            # Prepare for Classifier
            # FIX: Passing Tuple (PATCH_SIZE, PATCH_SIZE)
            face_input = cv2.resize(face_crop, (PATCH_SIZE, PATCH_SIZE)).astype(np.float32) / 255.0
            face_input = np.transpose(face_input, (2, 0, 1))
            face_tensor = torch.tensor(np.array([face_input])).to(device)
            
            with torch.no_grad():
                out_cls = classifier(face_tensor)
                probs_cls = torch.softmax(out_cls, dim=1).cpu().numpy()[0]
            
            pred_id = np.argmax(probs_cls)
            pred_conf = probs_cls[pred_id]
            pred_name = ID_TO_CLASS[pred_id]
            
            # Color Selection
            color = COLORS.get(pred_name, (255, 255, 255))
            
            # Draw Box
            cv2.rectangle(display_img, (x1, y1), (x2, y2), color, 3)
            
            # Draw Label Background
            # label_text = f"{pred_name} {pred_conf:.2f}"
            # (w_text, h_text), _ = cv2.getTextSize(label_text, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 2)
            # cv2.rectangle(display_img, (x1, y1 - 20), (x1 + w_text, y1), color, -1)
            
            # Draw Text (White)
            # cv2.putText(display_img, label_text, (x1, y1 - 5), 
            #             cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)

        # Show Result
        cv2.imshow("Task 2 Debugger (SPACE=Next, q=Quit)", display_img)
        key = cv2.waitKey(0)
        if key == ord('q'):
            break

    cv2.destroyAllWindows()

if __name__ == "__main__":
    debug_pipeline()