import torch
import torch.nn as nn
import cv2
import numpy as np
import os
from torchvision import transforms

# --- CONFIG ---
# Path to an image you want to test (choose one from validare or antrenare)
TEST_IMAGE_PATH = "validare/validare/0038.jpg" 
MODEL_PATH = "models/scooby_model_v2.pth"
PATCH_SIZE = 48
STRIDE = 10         # Step size for sliding window (smaller = slower but more accurate)
SCALE_FACTOR = 0.8  # How much to shrink image at each pyramid level
CONFIDENCE_THR = 0.99 # Only show VERY confident detections

# --- REDEFINE MODEL (Must match training structure) ---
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
        # Ensure this matches the layer you successfully trained with!
        # If you regenerated data to 48x48, use 128*6*6.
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

def sliding_window_demo():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[INFO] Running inference on {device}...")

    # 1. Load Model
    if not os.path.exists(MODEL_PATH):
        print("Error: Model not found. Train it first!")
        return
    
    model = SimpleCNN().to(device)
    model.load_state_dict(torch.load(MODEL_PATH))
    model.eval() # Set to evaluation mode (turns off dropout)

    # 2. Load Image
    if not os.path.exists(TEST_IMAGE_PATH):
        # Fallback if validare path is wrong, try a training image
        print(f"Warning: {TEST_IMAGE_PATH} not found. Trying a training image...")
        fallback_path = "antrenare/fred/0001.jpg"
        if os.path.exists(fallback_path):
            img_path = fallback_path
        else:
            print("Error: No images found to test.")
            return
    else:
        img_path = TEST_IMAGE_PATH

    original_img = cv2.imread(img_path)
    if original_img is None:
        print("Error: Could not read image.")
        return

    # 3. Sliding Window Loop
    current_scale = 1.0
    img = original_img.copy()
    
    detections = []

    print("Scanning image...", end="")
    
    # We loop until the image is smaller than our patch
    while img.shape[0] >= PATCH_SIZE and img.shape[1] >= PATCH_SIZE:
        print(f".", end="")
        h, w, _ = img.shape
        
        # Prepare batch of windows for speed
        windows = []
        coords = []
        
        for y in range(0, h - PATCH_SIZE, STRIDE):
            for x in range(0, w - PATCH_SIZE, STRIDE):
                window = img[y:y+PATCH_SIZE, x:x+PATCH_SIZE]
                
                # Preprocess: Normalize 0-1 and Transpose
                window_norm = window.astype(np.float32) / 255.0
                window_tensor = np.transpose(window_norm, (2, 0, 1))
                windows.append(window_tensor)
                coords.append((x, y))

        if not windows:
            break

        # Convert to tensor batch
        batch_tensor = torch.tensor(np.array(windows)).to(device)
        
        # Inference
        with torch.no_grad():
            outputs = model(batch_tensor)
            scores = torch.softmax(outputs, dim=1) # Get probabilities
            
        # Filter results
        scores = scores.cpu().numpy()
        for i, score in enumerate(scores):
            face_score = score[1] # Probability of being a face
            
            if face_score > CONFIDENCE_THR:
                x, y = coords[i]
                # Scale coordinates back to original image size
                real_x = int(x / current_scale)
                real_y = int(y / current_scale)
                real_w = int(PATCH_SIZE / current_scale)
                real_h = int(PATCH_SIZE / current_scale)
                
                detections.append((real_x, real_y, real_w, real_h, face_score))

        # Downscale image for next iteration
        img = cv2.resize(img, (int(w * SCALE_FACTOR), int(h * SCALE_FACTOR)))
        current_scale *= SCALE_FACTOR

    print("\nDone.")

    # 4. Draw Results
    result_img = original_img.copy()
    for (x, y, w, h, score) in detections:
        # Draw green box
        cv2.rectangle(result_img, (x, y), (x + w, y + h), (0, 255, 0), 2)
        cv2.putText(result_img, f"{score:.2f}", (x, y - 5), 
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 2)

    # Show
    cv2.imshow("Debug Inference", result_img)
    cv2.waitKey(0)
    cv2.destroyAllWindows()

if __name__ == "__main__":
    sliding_window_demo()