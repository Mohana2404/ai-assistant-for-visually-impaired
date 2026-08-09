import cv2
from ultralytics import YOLO


model = YOLO("yolov11n.pt")                   


cap = cv2.VideoCapture(0)

while True:
    ret, frame = cap.read()

    if not ret:
        break

    results = model(frame)

  
    annotated_frame = results[0].plot()

  
    cv2.imshow("AI Object Detection", annotated_frame)

    if cv2.waitKey(1) & 0xFF == ord("q") & cv2.getWindowProperty("AI Object Detection", cv2.WND_PROP_VISIBLE) < 1:#close window
        break

cap.release()
cv2.destroyAllWindows()
