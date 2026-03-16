from ultralytics import YOLO
import cv2
import numpy as np

# Load your custom trained model
model_path = r"D:\Ai things\Main project\helmet_improved\quick_v12\weights\best.pt"
model = YOLO(model_path)

# Load face cascade for filtering misclassifications
face_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_frontalface_default.xml')

# Open the webcam (source 0). Change to 1 if you have multiple cameras.
cap = cv2.VideoCapture(0)

if not cap.isOpened():
    print("Error: Could not open webcam.")
    exit()

print("Starting Real-Time Helmet Detection. Press 'q' to exit.")

# Function to check if two bounding boxes overlap
def boxes_overlap(box1, box2):
    x1, y1, x2, y2 = box1
    x1b, y1b, x2b, y2b = box2
    return not (x2 < x1b or x2b < x1 or y2 < y1b or y2b < y1)

# Loop through the video frames
while True:
    # Read a frame from the video
    success, frame = cap.read()

    if success:
        # Detect faces
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        faces = face_cascade.detectMultiScale(gray, scaleFactor=1.1, minNeighbors=5, minSize=(30, 30))

        # Run YOLO inference on the frame
        # conf=0.5 sets the confidence threshold to 50%
        results = model(frame, conf=0.3)

        # Filter out detections that overlap with faces for 'nutshell' class
        filtered_boxes = []
        if results[0].boxes is not None:
            for box in results[0].boxes:
                cls = int(box.cls.item())
                class_name = results[0].names[cls]
                bbox = box.xyxy[0].cpu().numpy().astype(int)
                if class_name == 'nutshell':
                    overlap = False
                    for (x, y, w, h) in faces:
                        face_box = [x, y, x+w, y+h]
                        if boxes_overlap(bbox, face_box):
                            overlap = True
                            break
                    if not overlap:
                        filtered_boxes.append(box)
                else:
                    filtered_boxes.append(box)

        # Create a new results object with filtered boxes
        results[0].boxes = filtered_boxes if filtered_boxes else None

        # Visualize the results on the frame
        annotated_frame = results[0].plot()

        # Display the annotated frame
        cv2.imshow("YOLO Helmet Detection", annotated_frame)

        # Break the loop if 'q' is pressed
        if cv2.waitKey(1) & 0xFF == ord("q"):
            break
    else:
        print("Error: Failed to read frame.")
        break

# Release the video capture object and close the display window
cap.release()
cv2.destroyAllWindows()
