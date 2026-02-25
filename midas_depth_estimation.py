
import torch
import cv2
import os
import numpy as np
from torchvision.transforms import Compose, Resize, ToTensor, Normalize
from transformers import DPTFeatureExtractor, DPTForDepthEstimation

SNAPSHOT_FOLDER = "snapshots"
DEPTH_FOLDER = "output/depth_maps"
os.makedirs(DEPTH_FOLDER, exist_ok=True)

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Using device: {device}")

model = DPTForDepthEstimation.from_pretrained("Intel/dpt-large").to(device)
feature_extractor = DPTFeatureExtractor.from_pretrained("Intel/dpt-large")

snapshot_files = sorted([
    os.path.join(SNAPSHOT_FOLDER, f)
    for f in os.listdir(SNAPSHOT_FOLDER)
    if f.lower().endswith((".jpg", ".png"))
])

for i, snap_path in enumerate(snapshot_files):
    image = cv2.imread(snap_path)
    image_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    inputs = feature_extractor(images=image_rgb, return_tensors="pt").to(device)

    with torch.no_grad():
        outputs = model(**inputs)
        predicted_depth = outputs.predicted_depth[0].cpu().numpy()

    depth_min = predicted_depth.min()
    depth_max = predicted_depth.max()
    depth_vis = (255 * (predicted_depth - depth_min) / (depth_max - depth_min)).astype(np.uint8)
    out_path = os.path.join(DEPTH_FOLDER, f"depth_{i:03d}.png")
    cv2.imwrite(out_path, depth_vis)
    print(f"Saved depth map: {out_path}")
