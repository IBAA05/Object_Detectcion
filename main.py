import os
import random
import cv2
from ultralytics import YOLO
from tracker import Tracker

video_path = os.path.join('.', 'Data', 'people.mp4')
video_out_path = os.path.join('.', 'out.mp4')
cap = cv2.VideoCapture(video_path)
if not cap.isOpened():
    print("Error: Could not open video file")
    exit()

ret, frame = cap.read()
if not ret:
    print("Error: Could not read first frame")
    cap.release()
    exit()

fourcc = cv2.VideoWriter_fourcc(*'mp4v')
cap_out = cv2.VideoWriter(
    video_out_path,
    fourcc,
    cap.get(cv2.CAP_PROP_FPS),
    (frame.shape[1], frame.shape[0])
)
model = YOLO("yolov8n.pt")
tracker = Tracker()
colors = [(random.randint(0, 255), random.randint(0, 255), random.randint(0, 255)) for j in range(10)]
detection_threshold = 0.5
cv2.namedWindow('People Tracking', cv2.WINDOW_NORMAL)

while ret:
    results = model(frame)

    for result in results:
        detections = []
        for r in result.boxes.data.tolist():
            x1, y1, x2, y2, score, class_id = r
            x1, x2, y1, y2 = int(x1), int(x2), int(y1), int(y2)
            class_id = int(class_id)
            if score > detection_threshold:
                detections.append([x1, y1, x2, y2, score])

        tracker.update(frame, detections)

        for track in tracker.tracks:
            bbox = track.bbox
            x1, y1, x2, y2 = map(int, bbox)
            track_id = track.track_id
            cv2.rectangle(frame, (x1, y1), (x2, y2), colors[track_id % len(colors)], 3)

    cv2.imshow('Object Tracking', frame)

    cap_out.write(frame)

    key = cv2.waitKey(1) & 0xFF
    if key == 27 or key == ord('q'):
        break

    # Read next frame
    ret, frame = cap.read()

# Cleanup
cap.release()
cap_out.release()
cv2.destroyAllWindows()
print("Processing complete")