import os
import cv2
import numpy as np
from ultralytics import YOLO

def process_images(image_folder):
    # === Setup ===
    MODEL_PATH = "best.pt"
    SNAPSHOT_OUTPUT_DIR = "snapshots"

    FRAME_WIDTH, FRAME_HEIGHT = 1020, 500
    CONFIDENCE_THRESHOLD = 0.3

    os.makedirs(SNAPSHOT_OUTPUT_DIR, exist_ok=True)

    print("🔄 Loading model...")
    model = YOLO(MODEL_PATH)
    class_names = model.names
    print("✅ Model loaded.")

    image_files = sorted([
        os.path.join(image_folder, f)
        for f in os.listdir(image_folder)
        if f.lower().endswith(('.jpg', '.jpeg', '.png'))
    ])

    if not image_files:
        print("❌ No images found in", image_folder)
        return

    print(f"📸 Found {len(image_files)} image(s) to process.")

    for index, img_path in enumerate(image_files):
        img = cv2.imread(img_path)
        img = cv2.resize(img, (FRAME_WIDTH, FRAME_HEIGHT))

        results = model.predict(img, conf=CONFIDENCE_THRESHOLD, verbose=False)
        pothole_detected = False

        for r in results:
            boxes = r.boxes
            masks = r.masks

        if masks is not None:
            masks = masks.data.cpu().numpy()
            for i, (seg, box) in enumerate(zip(masks, boxes)):
                if np.sum(seg > 0.5) < 100:
                    continue

                pothole_detected = True
                seg = cv2.resize(seg, (FRAME_WIDTH, FRAME_HEIGHT))
                contours, _ = cv2.findContours((seg > 0.5).astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
                for contour in contours:
                    cv2.polylines(img, [contour], True, (0, 0, 255), thickness=2)
                    cls_id = int(box.cls)
                    label = class_names[cls_id]
                    x, y, w, h = cv2.boundingRect(contour)
                    cv2.putText(img, label, (x, y - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1)

        snap_path = os.path.join(SNAPSHOT_OUTPUT_DIR, f"snapshot_{index:03d}.jpg")
        cv2.imwrite(snap_path, img)
        print(f"✅ Saved: {snap_path}")

    print(f"🎉 Detection complete. Snapshots saved in '{SNAPSHOT_OUTPUT_DIR}'")
