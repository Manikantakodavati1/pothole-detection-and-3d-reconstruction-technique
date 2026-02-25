import cv2
import numpy as np
import os
import random
import matplotlib.pyplot as plt
from ultralytics import YOLO
from mpl_toolkits.mplot3d.art3d import Line3DCollection

MODEL_PATH = "best.pt"
SNAPSHOT_FOLDER = "snapshots"
OUTPUT_IMAGE_PATH = "output/snapshot_3d_reconstruction_matplotlib.png"
ROTATION_OUTPUT_DIR = "output/rotation_frames"

os.makedirs("output", exist_ok=True)
os.makedirs(ROTATION_OUTPUT_DIR, exist_ok=True)

model = YOLO(MODEL_PATH)
FRAME_WIDTH, FRAME_HEIGHT = 1020, 500

print(f"🚀 Model task: {model.task}")
if model.task != 'segment':
    print("❌ Your model is not a segmentation model. Use yolov8-seg.pt.")
    exit()

snapshot_files = sorted([
    os.path.join(SNAPSHOT_FOLDER, f)
    for f in os.listdir(SNAPSHOT_FOLDER)
    if f.lower().endswith((".jpg", ".png"))
])

segments_3d = []

for snap_path in snapshot_files:
    img = cv2.imread(snap_path)
    img = cv2.resize(img, (FRAME_WIDTH, FRAME_HEIGHT))
    h, w, _ = img.shape

    results = model.predict(img, conf=0.2, verbose=False)

    for r in results:
        masks = r.masks
        boxes = r.boxes

        print(f"→ {snap_path}: boxes = {len(boxes)}, masks = {'✅' if masks is not None else 'None'}")

        if masks is None:
            continue

        masks = masks.data.cpu().numpy()

        for seg, box in zip(masks, boxes):
            pixels = np.sum(seg > 0.5)
            print(f"  → mask pixels: {pixels}")
            if pixels < 5:
                continue

            seg = cv2.resize(seg, (w, h))
            contours, _ = cv2.findContours((seg > 0.5).astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

            for contour in contours:
                points_3d = []
                for pt in contour:
                    x, y = pt[0]
                    z = (h - y) / 10.0  # Simulated depth
                    points_3d.append([x, y, z])

                if len(points_3d) >= 2:
                    segments_3d.append(points_3d)

if not segments_3d:
    print("⚠️ No 3D segments found. Please check model predictions or snapshot quality.")
    exit()

# === Plotting 3D contours ===
fig = plt.figure(figsize=(14, 10))
ax = fig.add_subplot(111, projection='3d')
ax.set_title("3D Pothole Reconstruction from Snapshots")

colors = ['red', 'lime', 'cyan', 'orange', 'yellow', 'magenta']
for segment in segments_3d:
    segment = np.array(segment)
    lines = [[segment[i], segment[i + 1]] for i in range(len(segment) - 1)]
    lc = Line3DCollection(lines, colors=random.choice(colors), linewidths=2)
    ax.add_collection3d(lc)

ax.set_xlim(0, FRAME_WIDTH)
ax.set_ylim(0, FRAME_HEIGHT)
ax.set_zlim(0, 60)
ax.set_xlabel("X")
ax.set_ylabel("Y")
ax.set_zlabel("Simulated Depth")
plt.tight_layout()

# Save static image
plt.savefig(OUTPUT_IMAGE_PATH)
print(f"✅ Saved static 3D plot to {OUTPUT_IMAGE_PATH}")

# Save rotation frames
for angle in range(0, 360, 15):  # 24 frames = faster
    ax.view_init(elev=30, azim=angle)
    plt.savefig(f"{ROTATION_OUTPUT_DIR}/frame_{angle:03d}.png")

print(f"✅ Rotation frames saved in {ROTATION_OUTPUT_DIR}")
