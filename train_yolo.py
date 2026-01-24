from ultralytics import YOLO

def train():
    # Load Nano model
    model = YOLO("yolov8n.pt") 

    print("[INFO] Starting YOLOv8 Training (Extended)...")
    
    results = model.train(
        data="data.yaml", 
        epochs=40,   # INCREASED from 15 to 40
        imgsz=640, 
        batch=16,   
        device=0,   
        name="scooby_yolo_run_v2", # New name to avoid overwriting
        workers=1,
        val=False    # Disable validation during training to speed it up
    )

    print("Training Complete.")

if __name__ == "__main__":
    train()