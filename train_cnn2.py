import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
import numpy as np
import os

# --- CONFIGURATION ---
DATA_DIR = "processed_data"
MODEL_SAVE_PATH = "models/scooby_model_v2.pth" # Saving as v2
BATCH_SIZE = 64
EPOCHS = 15
LEARNING_RATE = 0.001

# --- 1. DATASET CLASS ---
class ScoobyDataset(Dataset):
    def __init__(self, positives, negatives, hard_negatives):
        # Combine Random Negatives + Hard Negatives
        all_negatives = np.concatenate([negatives, hard_negatives], axis=0)
        
        # Create Labels (1 for Face, 0 for Background)
        pos_labels = np.ones(len(positives))
        neg_labels = np.zeros(len(all_negatives))
        
        print(f"[DATA INFO] Positives: {len(positives)}")
        print(f"[DATA INFO] Negatives (Random + Hard): {len(all_negatives)}")
        
        # Merge Everything
        self.data = np.concatenate([positives, all_negatives], axis=0)
        self.labels = np.concatenate([pos_labels, neg_labels], axis=0)
        
        # Preprocessing: Normalize (0-1) and Transpose (HWC -> CHW)
        self.data = self.data.transpose((0, 3, 1, 2)).astype(np.float32) / 255.0
        self.labels = self.labels.astype(np.longlong)
        
    def __len__(self):
        return len(self.data)
    
    def __getitem__(self, idx):
        return torch.tensor(self.data[idx]), torch.tensor(self.labels[idx])

# --- 2. CNN ARCHITECTURE (Must match v1) ---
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
        # Input 48x48 -> 6x6 feature map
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

# --- 3. TRAINING ENGINE ---
def train_v2():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[INFO] Retraining on: {device}")
    
    # Load ALL Data
    try:
        positives = np.load(os.path.join(DATA_DIR, 'positives.npy'))
        negatives = np.load(os.path.join(DATA_DIR, 'negatives.npy'))
        hard_negatives = np.load(os.path.join(DATA_DIR, 'hard_negatives.npy'))
    except FileNotFoundError:
        print("[ERROR] Missing .npy files. Did you run the mining scripts?")
        return

    # Initialize Dataset
    dataset = ScoobyDataset(positives, negatives, hard_negatives)
    dataloader = DataLoader(dataset, batch_size=BATCH_SIZE, shuffle=True)
    
    # Initialize Model (Start Fresh)
    model = SimpleCNN().to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=LEARNING_RATE)
    
    print(f"[INFO] Starting V2 Training for {EPOCHS} epochs...")
    
    for epoch in range(EPOCHS):
        model.train()
        running_loss = 0.0
        correct = 0
        total = 0
        
        for inputs, labels in dataloader:
            inputs, labels = inputs.to(device), labels.to(device)
            
            optimizer.zero_grad()
            outputs = model(inputs)
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()
            
            running_loss += loss.item()
            _, predicted = torch.max(outputs.data, 1)
            total += labels.size(0)
            correct += (predicted == labels).sum().item()
            
        acc = 100 * correct / total
        print(f"Epoch [{epoch+1}/{EPOCHS}] Loss: {running_loss/len(dataloader):.4f} | Acc: {acc:.2f}%")

    # Save
    torch.save(model.state_dict(), MODEL_SAVE_PATH)
    print(f"\n[SUCCESS] Trained V2 model saved to: {MODEL_SAVE_PATH}")

if __name__ == "__main__":
    train_v2()