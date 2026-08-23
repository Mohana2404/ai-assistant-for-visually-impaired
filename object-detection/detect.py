import cv2
from ultralytics import YOLO


model = YOLO("yolo11n.pt")                   
def detect_objects(frame):
    results = model.predict(frame)
    detected_obkects = []
    for result in results:
        for box in result.boxes:
            class_id = int(box.cls[0])
            confidence= box.conf[0].item()
            label = model.names[class_id]

            if confidence > 0.5:  # Set a confidence threshold
                detected_obkects.append((class_id, confidence))

                x1, y1, x2, y2 = map(int, box.xyxy[0])
                cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)
                cv2.putText(frame, f"object: {label}, Class: {class_id}, Conf: {confidence:.2f}", (x1, y1 - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 2)
    return frame, detected_obkects
def main():
    cap = cv2.VideoCapture(0)  # Use 0 for webcam or provide a video file path

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        processed_frame, detected_objects = detect_objects(frame)

        cv2.imshow("Object Detection", processed_frame)

        if cv2.waitKey(1) & 0xFF == ord('q'):
            break
    cap.release()


    cv2.waitKey(0)
    cv2.destroyAllWindows()
if __name__ == "__main__":
    main()
