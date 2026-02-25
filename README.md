
# Enhanced 3D Pothole Reconstruction

## Included Scripts

- `detect_and_snapshot.py`: Detects potholes from video and saves snapshots.
- `midas_depth_estimation.py`: Applies MiDaS depth estimation to snapshots (CPU/GPU supported).
- `reconstruct_3d_snapshot_plotly.py`: Generates interactive 3D HTML using Plotly.
- `reconstruct_3d_snapshot_matplotlib.py`: Generates styled 3D contour plot with optional rotation.
- Outputs go into `output/`.

## Install Requirements

```bash
pip install -r requirements.txt
```

## Usage

1. Place `best.pt` and `p.mp4` in root.
2. Run detection:

```bash
python detect_and_snapshot.py
```

3. (Optional) Run MiDaS depth estimation:

```bash
python midas_depth_estimation.py
```

4. Generate 3D plots:

```bash
python reconstruct_3d_snapshot_matplotlib.py
python reconstruct_3d_snapshot_plotly.py
```

Outputs will be saved in `output/`
