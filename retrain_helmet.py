from ultralytics import YOLO
from roboflow import Roboflow
import os

if __name__ == '__main__':
    # Download dataset
    rf = Roboflow(api_key="ZkNMlNnyIa2y7w8zGWMS")
    project = rf.workspace("yolo-do-it-yhopz").project("helmet-detector-9rzmg-bmd6q")
    dataset = project.version(1).download("yolov11")

    # Load existing model for fine-tuning
    model = YOLO("detect/train/weights/best.pt")

    # Enhanced training configuration for better performance
    model.train(
        data=os.path.join(dataset.location, "data.yaml"),
        epochs=100,  # More epochs for better convergence
        imgsz=640,
        batch=16,  # Optimal batch size for memory efficiency
        augment=True,  # Enable data augmentation
        lr0=0.0001,  # Lower learning rate for fine-tuning
        lrf=0.01,  # Final learning rate
        momentum=0.937,  # Momentum for SGD
        weight_decay=0.0005,  # L2 regularization
        warmup_epochs=3,  # Warmup period
        warmup_momentum=0.8,  # Warmup momentum
        warmup_bias_lr=0.1,  # Warmup bias learning rate
        box=7.5,  # Box loss weight
        cls=0.5,  # Classification loss weight
        dfl=1.5,  # Distribution focal loss weight
        patience=50,  # Early stopping patience
        save=True,  # Save checkpoints
        save_period=10,  # Save every 10 epochs
        device="cuda",  # Use GPU
        workers=8,  # Data loading workers
        project="helmet_detection",
        name="improved_model_v2",
        exist_ok=True,
        pretrained=True,
        optimizer="AdamW",  # Better optimizer
        verbose=True
    )