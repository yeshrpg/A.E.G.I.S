import cv2
from ultralytics import YOLO

# Load your trained model
model = YOLO("runs/detect/runs/detect/aegis_phase2-2/weights/best.pt")

# Open Webcam (use 0 for default camera)
cap = cv2.VideoCapture(0)

print("A.E.G.I.S. Real-Time Monitor Active...")

while cap.isOpened():
    success, frame = cap.read()
    if not success:
        break

    # Run inference
    results = model(frame, stream=True)

    for r in results:
        annotated_frame = r.plot()
        
        # Logic for alerts:
        # Check if 'no-hardhat' (Class 2) or 'no-safety vest' (Class 4) is detected
        classes_detected = r.boxes.cls.tolist()
        if 2 in classes_detected or 4 in classes_detected:
            cv2.putText(annotated_frame, "PPE VIOLATION DETECTED!", (50, 50), 
                        cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 3)
            # You can add a sound trigger here (e.g., import winsound)

    # Display the frame
    cv2.imshow("AEGIS Real-Time Monitor", annotated_frame)

    # Break on 'q' key
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()
