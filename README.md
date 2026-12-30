# A.E.G.I.S: Autonomous Edge Guardian for Industrial Safety

Real-time PPE violation detection (missing hardhat, mask, safety vest) with YOLOv8, built to run on edge devices. Frames are processed locally and nothing leaves the device.

## Architecture
```mermaid
flowchart LR
    A[Camera] --> B[YOLOv8 detector]
    B --> C{no-hardhat / no-mask / no-safety vest?}
    C -- no --> D[Live overlay]
    C -- yes --> E[5 s per-class cooldown]
    E --> F[Crop violation + blur faces]
    F --> G[alerts/*.jpg]
    F --> H[violations.csv]
```

## Classes
hardhat, mask, no-hardhat, no-mask, no-safety vest, person, safety cone, safety vest, machinery, vehicle (10 classes, Roboflow Construction Site Safety v28).

## Results (114 validation images)
| Metric | YOLOv8n (v1) | YOLOv8s (v2) |
|---|---|---|
| Precision | 0.640 | <...> |
| Recall | 0.528 | <...> |
| mAP50 | 0.568 | <...> |
| mAP50-95 | 0.269 | <...> |
| mAP50 no-hardhat | 0.457 | <...> |
| mAP50 no-mask | 0.389 | <...> |
| mAP50 no-safety vest | 0.415 | <...> |
| Latency, RTX 4050 | 7.5 ms | <...> |
| Latency, laptop CPU (ONNX) | <...> | <...> |

Known weakness: the `no-*` violation classes have the lowest recall. The training set is small and the violation classes are under-represented. The next step is more violation samples and hard-negative mining.

## Quick start
```powershell
pip install ultralytics opencv-python
python inference.py            # live detection, press q to quit
python inference_logging.py    # adds alerts/ snapshots and violations.csv
```
Place the trained weights at the path set in `WEIGHTS` (weights are not committed).

## Edge deployment
- **Export:** `yolo export model=best.pt format=onnx imgsz=640 simplify=True`, then run with ONNX Runtime.
- **Raspberry Pi 5:** ONNX Runtime on CPU. Measure with `bench_cpu.py` on the device. The laptop CPU numbers above are only a proxy, so don't treat them as Pi numbers.
- **Jetson:** export to TensorRT with `format=engine half=True` on the device.
- TFLite export was skipped on Windows.

## Privacy-first design
- On-device inference only, with no cloud calls and no video stored.
- Only cropped violation snapshots are saved, and frontal faces in them are blurred.
- Per-class cooldown limits how many snapshots are saved.
- Limitation: face blur uses a Haar cascade, so profile and occluded faces may be missed.

## Docs
`docs/prd.md` has the requirements. `docs/phase4_model_export.md` has the export notes.