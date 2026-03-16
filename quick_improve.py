from ultralytics import YOLO
import os

def quick_improve():
    """
    Quick improvement script that works with existing setup
    """
    # Load a larger model for better accuracy
    model = YOLO("yolo11m.pt")  # Use medium model for improved performance
    
    # Train with improved settings
    results = model.train(
        data=r"D:\Ai things\Main project\Helmet-Detector-1\data.yaml",
        epochs=50,  # More epochs for better convergence
        imgsz=640,
        batch=8,  # Smaller batch for memory
        augment=True,
        lr0=0.001,
        momentum=0.9,
        weight_decay=0.0005,
        patience=20,
        device="cuda",  # Use GPU
        save=True,
        project="helmet_improved",
        name="quick_v1"
    )
    
    # Validate the model
    metrics = model.val()
    print(f"Improved mAP50: {metrics.box.map50:.4f}")
    
    return results

if __name__ == '__main__':
    quick_improve()