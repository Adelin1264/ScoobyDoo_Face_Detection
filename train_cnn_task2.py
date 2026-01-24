import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
import numpy as np
import os

# --- CONFIG ---
DATA_DIR = "processed_data_task2"
MODEL_SAVE_PATH = "models/scooby_model_task2.pth"
BATCH_SIZE = 64
EPOCHS = 20
LR = 0.001

# Class Mapping
CLASS_MAP = {"fred": 0, "velma": 1, "daphne": 2, "shaggy": 3, "unknown": 4}

class Task2Dataset(Dataset):
    def __init__(self):
        self.data = []
        self.labels = []
        
        for cls_name, cls_idx in CLASS_MAP.items():
            file_path = os.path.join(DATA_DIR, f"{cls_name}.npy")
            if os.path.exists(file_path):
                imgs = np.load(file_path)
                labels = np.full(len(imgs), cls_idx)
                
                self.data.append(imgs)
                self.labels.append(labels)
                print(f"Loaded {cls_name}: {len(imgs)} samples")
        
        self.data = np.concatenate(self.data, axis=0)
        self.labels = np.concatenate(self.labels, axis=0)
        
        # Preprocess
        self.data = self.data.transpose((0, 3, 1, 2)).astype(np.float32) / 255.0
        self.labels = self.labels.astype(np.longlong)
        
    def __len__(self): return len(self.data)
    def __getitem__(self, idx):
        return torch.tensor(self.data[idx]), torch.tensor(self.labels[idx])

class ClassifierCNN(nn.Module):
    def __init__(self):
        super(ClassifierCNN, self).__init__()
        # Exact same backbone as Task 1 for consistency
        self.conv1 = nn.Conv2d(3, 32, 3, padding=1)
        self.relu1 = nn.ReLU()
        self.pool1 = nn.MaxPool2d(2, 2)
        
        self.conv2 = nn.Conv2d(32, 64, 3, padding=1)
        self.relu2 = nn.ReLU()
        self.pool2 = nn.MaxPool2d(2, 2)
        
        self.conv3 = nn.Conv2d(64, 128, 3, padding=1)
        self.relu3 = nn.ReLU()
        self.pool3 = nn.MaxPool2d(2, 2)
        
        self.flatten = nn.Flatten()
        self.fc1 = nn.Linear(128*6*6, 512)
        self.dropout = nn.Dropout(0.5)
        self.relu4 = nn.ReLU()
        
        # OUTPUT IS 5 CLASSES NOW
        self.fc2 = nn.Linear(512, 5) 

    def forward(self, x):
        x = self.pool1(self.relu1(self.conv1(x)))
        x = self.pool2(self.relu2(self.conv2(x)))
        x = self.pool3(self.relu3(self.conv3(x)))
        x = self.flatten(x)
        x = self.dropout(self.relu4(self.fc1(x)))
        x = self.fc2(x)
        return x

def train_classifier():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Training Task 2 Classifier on {device}...")
    
    dataset = Task2Dataset()
    loader = DataLoader(dataset, batch_size=BATCH_SIZE, shuffle=True)
    
    model = ClassifierCNN().to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=LR)
    
    for epoch in range(EPOCHS):
        model.train()
        running_loss = 0.0
        correct = 0
        total = 0
        
        for inputs, labels in loader:
            inputs, labels = inputs.to(device), labels.to(device)
            optimizer.zero_grad()
            outputs = model(inputs)
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()
            
            running_loss += loss.item()
            _, predicted = torch.max(outputs, 1)
            total += labels.size(0)
            correct += (predicted == labels).sum().item()
            
        print(f"Epoch {epoch+1}: Loss {running_loss/len(loader):.4f} | Acc {100*correct/total:.2f}%")
        
    torch.save(model.state_dict(), MODEL_SAVE_PATH)
    print(f"Model saved to {MODEL_SAVE_PATH}")

if __name__ == "__main__":
    train_classifier()