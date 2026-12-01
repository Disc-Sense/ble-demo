import time
import cv2
from picamera2 import Picamera2
from ultralytics import YOLO

model = YOLO("runs/detect/disc5d/weights/best.pt")

camera = Picamera2()
config = camera.create_video_configuration(
    main={"size": (640, 480), "format": "RGB888"},
    buffer_count=4
)
camera.configure(config)
camera.start()

try:
    while True:
        frame = camera.capture_array()
        start = time.perf_counter()

        results = model.predict(
            frame,
            imgsz=640,
            conf=0.13,
            verbose=False,
        )

        fps = 1.0 / (time.perf_counter() - start)

        for box in results[0].boxes:
            class_id = int(box.cls[0])
            confidence = float(box.conf[0])

            x1, y1, x2, y2 = box.xyxy[0].tolist()

            print(
                f"{model.names[class_id]} "
                f"confidence={confidence:.2f} "
                f"box=({x1:.0f}, {y1:.0f}), "
                f"{x2:.0f}, {y2:.0f}"
            )

        annotated = results[0].plot()
        cv2.putText(
            annotated,
            f"Inference: {fps:.1f} FPS",
            (10, 30),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.8,
            (0, 255, 0),
            2
        )

        cv2.imshow("Frisbee Detection", annotated)

        if cv2.waitKey(1) & 0xFF == ord("q"):
            break
finally:
    camera.stop()
    camera.close()
    cv2.destroyAllWindows()
