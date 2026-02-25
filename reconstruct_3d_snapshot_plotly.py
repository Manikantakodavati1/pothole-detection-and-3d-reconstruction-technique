import os
import cv2
import numpy as np
import plotly.graph_objs as go
from ultralytics import YOLO

def reconstruct_3d_plot():
    MODEL_PATH = "best.pt"
    SNAPSHOT_FOLDER = "snapshots"
    OUTPUT_HTML_PATH = "output/snapshot_3d_plotly.html"

    os.makedirs("output", exist_ok=True)
    model = YOLO(MODEL_PATH)
    FRAME_WIDTH, FRAME_HEIGHT = 1020, 500

    snapshot_files = sorted([
        os.path.join(SNAPSHOT_FOLDER, f)
        for f in os.listdir(SNAPSHOT_FOLDER)
        if f.lower().endswith((".jpg", ".png"))
    ])

    x_vals, y_vals, z_vals, colors = [], [], [], []

    for snap_path in snapshot_files:
        print(f"📷 Processing snapshot: {snap_path}")
        img = cv2.imread(snap_path)
        img = cv2.resize(img, (FRAME_WIDTH, FRAME_HEIGHT))
        h, w, _ = img.shape

        results = model.predict(img, conf=0.25, verbose=False)

        for r in results:
            masks = r.masks
            boxes = r.boxes

            if masks is None or boxes is None:
                print(f"⚠️ No masks or boxes found in: {snap_path}")
                continue

            masks = masks.data.cpu().numpy()
            for seg, box in zip(masks, boxes):
                mask_point_count = np.sum(seg > 0.5)
                print(f"🟡 Found mask with {mask_point_count} pixels")

                if mask_point_count < 1:
                    print("⚠️ Skipping mask: too small.")
                    continue

                seg = cv2.resize(seg, (w, h))
                contours, _ = cv2.findContours((seg > 0.5).astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
                for contour in contours:
                    for pt in contour:
                        x, y = pt[0]
                        z = (h - y) / 10.0  # depth approximation
                        x_vals.append(x)
                        y_vals.append(y)
                        z_vals.append(z)
                        colors.append(z)

    if len(x_vals) == 0:
        print("⚠️ No 3D points generated.")
        return None

    scatter = go.Scatter3d(
        x=x_vals,
        y=y_vals,
        z=z_vals,
        mode='markers',
        marker=dict(size=2, color=colors, colorscale='Viridis', opacity=0.8)
    )

    layout = go.Layout(
        title="🕳️ 3D Reconstruction of Potholes (Plotly)",
        scene=dict(xaxis_title='X', yaxis_title='Y', zaxis_title='Depth'),
        margin=dict(l=0, r=0, b=0, t=30)
    )

    fig = go.Figure(data=[scatter], layout=layout)
    fig.write_html(OUTPUT_HTML_PATH)

    print(f"✅ Interactive HTML saved to {OUTPUT_HTML_PATH}")
    print(f"✅ Total 3D points: {len(x_vals)}")

    return OUTPUT_HTML_PATH
