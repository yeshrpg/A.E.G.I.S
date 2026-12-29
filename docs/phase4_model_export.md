# Phase 4 — Model Export & Edge Optimization

Export of the trained YOLOv8n detector (`best.pt`) to deployment formats for edge devices
(Raspberry Pi 5, NVIDIA Jetson).

## Environment

| Component | Version |
|---|---|
| Ultralytics | 8.4.264 |
| PyTorch | 2.6.0+cu124 |
| Python | 3.11.9 |
| ONNX | 1.24.0 (opset 18) |
| ONNX Runtime | 1.26.0 (CUDAExecutionProvider) |
| Hardware | AMD Ryzen 7 8845HS + Radeon 780M / CUDA 12.9 |

Model: YOLO26n (fused) — 120 layers, 2,408,932 parameters, 5.5 GFLOPs, 10 classes.

## 1. ONNX export (done)

```powershell
yolo export model=runs/detect/train/weights/best.pt format=onnx imgsz=640 simplify=True
```

Output:

```
ONNX: starting export with onnx 1.24.0 opset 18...
ONNX: simplified graph from 405 to 368 nodes
ONNX: export success 8.0s, saved as 'runs\detect\train\weights\best.onnx' (9.4 MB)
```

## 2. TFLite / LiteRT export (not available on Windows)

```
ERROR LiteRT: export failure 0.0s: LiteRT export only supported on Linux x86 and macOS
AssertionError: LiteRT export only supported on Linux x86 and macOS
```

Ultralytics 8.4.x replaced the `tflite` exporter with the unified LiteRT exporter, which is
only implemented on Linux x86 and macOS. Workarounds:

- **WSL (local):** inside Ubuntu, `pip install ultralytics`, then run the same export command
  from `/mnt/c/Users/YESH/A.E.G.I.S/runs/detect/train/weights`.
- **Google Colab:** upload `best.pt`, `!pip install ultralytics`, then
  `!yolo export model=best.pt format=tflite imgsz=640`.

For the current targets this format is optional:

- **Jetson** → TensorRT engine built from the ONNX (`.onnx` → `.engine` via `trtexec`).
- **Raspberry Pi 5** → no NPU; ONNX Runtime (ARM64) or NCNN is the practical path.

## 3. Verification — ONNX vs PyTorch parity

Input: `https://ultralytics.com/images/bus.jpg`, `imgsz=640`, `conf=0.25`

| Model | Detections | Classes | Inference | Preprocess | Postprocess |
|---|---|---|---|---|---|
| `best.onnx` | 5 | `['bus', 'person']` | 11.4 ms | 56.8 ms | 16.3 ms |
| `best.pt` | 5 | `['bus', 'person']` | 20.6 ms | 58.2 ms | 14.1 ms |

Identical detections and class set; ONNX runs ~1.8× faster on the inference stage via the
CUDA execution provider. Export is considered valid.

## 4. Notes

- Model weights (`*.pt`, `*.onnx`) are intentionally excluded from version control via
  `.gitignore`; only the exported configuration and this record are tracked.
