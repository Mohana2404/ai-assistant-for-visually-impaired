"""
VisionAid - Real-time Object Detection
Uses the custom-trained YOLOv11n model for 35 classes.
Run train.py first to generate the trained weights.
"""

import cv2
from ultralytics import YOLO
import os

# ── Class names (must match data.yaml order) ───────────────────────────────
CLASS_NAMES = [ 
    "Person", "Chair", "Toothbrush", "Knife", "Bottle",
    "Cup", "Spoon", "Bench", "Refrigerator", "Fork",
    "Bus", "Toilet", "Bicycle", "Airplane", "Truck",
    "Motorcycles", "Oven", "Dog", "Bed", "Cat",
    "Traffic Light", "Currency", "Face", "Stop Sign", "Car",
    "Barriers", "Path Holes", "Stairs", "Train", "Bin",
    "Blind Stick", "Men Sign", "Cell Phone", "Women Sign", "Tap",
]

# ── Model path ─────────────────────────────────────────────────────────────
# After training, replace this with the path to your best.pt
TRAINED_MODEL = os.path.join(
    os.path.dirname(__file__),
    "runs", "detect", "visionaid_yolo11n", "weights", "best.pt"
)
PRETRAINED_MODEL = os.path.join(os.path.dirname(__file__), "yolo11n.pt")

def load_model():
    """Load trained model if available, otherwise fall back to pretrained."""
    if os.path.exists(TRAINED_MODEL):
        print(f"✅ Loaded custom model: {TRAINED_MODEL}")
        return YOLO(TRAINED_MODEL)
    else:
        print(f"⚠️  Trained model not found. Using pretrained COCO model.")
        print(f"   Run train.py first to train on your custom dataset.")
        return YOLO(PRETRAINED_MODEL)


model = load_model()

CONFIDENCE_THRESHOLD = 0.5


def detect_objects(frame):
    """Run object detection on a frame and draw bounding boxes."""
    results = model.predict(frame, verbose=False)
    detected_objects = []

    for result in results:
        for box in result.boxes:
            class_id  = int(box.cls[0])
            confidence = box.conf[0].item()

            if confidence < CONFIDENCE_THRESHOLD:
                continue

            # Use our custom class names if available, otherwise fall back to model names
            if class_id < len(CLASS_NAMES):
                label = CLASS_NAMES[class_id]
            else:
                label = model.names.get(class_id, f"class_{class_id}")

            detected_objects.append((class_id, label, confidence))

            x1, y1, x2, y2 = map(int, box.xyxy[0])
            cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)
            cv2.putText(
                frame,
                f"{label}  {confidence:.2f}",
                (x1, y1 - 10),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.5,
                (0, 255, 0),
                2,
            )

    return frame, detected_objects


def main():
    cap = cv2.VideoCapture(0)  # 0 = default webcam; replace with video file path if needed

    if not cap.isOpened():
        print("❌ Could not open camera.")
        return

    print("🎥 Starting detection. Press 'q' to quit.")

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        processed_frame, detected_objects = detect_objects(frame)

        # Print detected objects to console
        if detected_objects:
            labels = [f"{label} ({conf:.2f})" for _, label, conf in detected_objects]
            print("Detected:", ", ".join(labels))

        cv2.imshow("VisionAid - Object Detection", processed_frame)

        if cv2.waitKey(1) & 0xFF == ord("q"):
            break

    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
