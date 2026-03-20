import cv2
from ultralytics import YOLO

model = YOLO("yolov8n.pt")
capture = cv2.VideoCapture(0)

confidence_threshold = 0.45

while True:
    ret, frame = capture.read()
    if not ret:
        break

    results = model(frame)

    for res in results:
        for box in res.boxes:

            conf = float(box.conf[0])

            if conf > confidence_threshold:

                x1, y1, x2, y2 = map(int, box.xyxy[0])
                cls_id = int(box.cls[0])

                # 🔥 Obtener nombre de clase
                class_name = model.names[cls_id]

                label = f"{class_name} {conf:.2f}"

                # Dibujar caja
                cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)

                # 🔥 Fondo para que el texto se vea
                (w, h), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 2)
                cv2.rectangle(frame, (x1, y1 - h - 10), (x1 + w, y1), (0, 255, 0), -1)

                # 🔥 Texto visible
                cv2.putText(frame, label, (x1, y1 - 5),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 0), 2)

    cv2.imshow("YOLOv8 - Detector COCO", frame)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

capture.release()
cv2.destroyAllWindows()