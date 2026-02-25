
import cv2
import numpy as np
from ultralytics import YOLO
import os

MODEL_PATH = "best.pt"
VIDEO_PATH = "p.mp4"
SNAPSHOT_OUTPUT_DIR = "snapshots"
VIDEO_OUTPUT_PATH = "output/highlighted_output.mp4"

FRAME_WIDTH, FRAME_HEIGHT = 1020, 500
SKIP_FRAMES = 1
CONFIDENCE_THRESHOLD = 0.3

os.makedirs(SNAPSHOT_OUTPUT_DIR, exist_ok=True)
os.makedirs("output", exist_ok=True)

print("🔄 Loading model...")
model = YOLO(MODEL_PATH)
class_names = model.names
print("✅ Model loaded.")

print(f"🎥 Loading video: {VIDEO_PATH}")
cap = cv2.VideoCapture(VIDEO_PATH)
if not cap.isOpened():
    print("❌ Failed to open video.")
    exit()

fps = cap.get(cv2.CAP_PROP_FPS)
fourcc = cv2.VideoWriter_fourcc(*'mp4v')
out = cv2.VideoWriter(VIDEO_OUTPUT_PATH, fourcc, fps, (FRAME_WIDTH, FRAME_HEIGHT))

frame_index = 0
snapshot_index = 0

while True:
    ret, img = cap.read()
    if not ret:
        print("🔚 End of video reached.")
        break

    frame_index += 1
    if frame_index % SKIP_FRAMES != 0:
        continue

    img = cv2.resize(img, (FRAME_WIDTH, FRAME_HEIGHT))
    results = model.predict(img, conf=CONFIDENCE_THRESHOLD, verbose=False)

    pothole_detected = False

    for r in results:
        boxes = r.boxes
        masks = r.masks

    if masks is not None:
        masks = masks.data.cpu().numpy()
        for i, (seg, box) in enumerate(zip(masks, boxes)):
            if np.sum(seg > 0.5) < 200:
                continue

            pothole_detected = True
            seg = cv2.resize(seg, (FRAME_WIDTH, FRAME_HEIGHT))
            contours, _ = cv2.findContours((seg > 0.5).astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            for contour in contours:
                cv2.polylines(img, [contour], True, (0, 0, 255), thickness=3)
                cls_id = int(box.cls)
                label = class_names[cls_id]
                x, y, w, h = cv2.boundingRect(contour)
                cv2.putText(img, label, (x, y - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)

    if pothole_detected:
        snap_path = f"{SNAPSHOT_OUTPUT_DIR}/frame_{snapshot_index:04d}.jpg"
        cv2.imwrite(snap_path, img)
        snapshot_index += 1

    out.write(img)
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
out.release()
cv2.destroyAllWindows()
print(f"✅ Done. Snapshots in '{SNAPSHOT_OUTPUT_DIR}', video in 'output/'")