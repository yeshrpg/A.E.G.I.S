# AEGIS – Autonomous Edge Guardian for Industrial Safety

## Problem
Construction/industrial sites need real‑time PPE compliance (hard‑hat, safety‑vest) and hazard‑zone breach detection without sending raw video off‑site.

## Success Metrics (to be hit on edge hardware)
- mAP@0.5 ≥ 0.85 on classes: `hard hat`, `safety vest`, `person`, `zone breach`
- Inference latency ≤ 100 ms per 640×640 frame on Raspberry Pi 5 CPU
- End‑to‑end alert latency (frame → dashboard) ≤ 2 s
- Edge node uptime ≥ 99 % over a 24 h soak test
- No raw video leaves the device (privacy‑mask applied before any upload)

## Core Classes
1. `hard hat`
2. `safety vest`
3. `person`
4. `hazard zone breach` (person inside a defined polygon)

## Functional Requirements
- Live RTSP / USB camera capture (frame‑sample every 0.5 s)
- YOLOv8 → ONNX → ONNX Runtime inference
- Zone‑polygon violation logic (centroid + head‑shoulder check)
- WebSocket alert push (`camera_id`, `snapshot`, `confidence`, `timestamp`)
- React dashboard: live camera grid, alert ticker, zone‑drawing canvas
- On‑device Gaussian‑blur privacy mask (faces blurred before model)
- REST API for external safety‑system integration

## Non‑Functional Requirements
- Single‑command Docker Compose bring‑up (`docker compose up -d`)
- Dockerised FastAPI + React + ONNX Runtime
- SQLite event log on edge, optional PostgreSQL sync when online
- Git‑based model versioning, rollback ability
- Prometheus metric `inference_latency_ms` + Grafana dashboard

## Edge Target
- Raspberry Pi 5 (4 GB) – CPU‑only OR
- NVIDIA Jetson Nano/Orin – optional GPU acceleration
- ONNX opset 11, INT8 calibration cache

## Data Strategy
- Free public dataset: Roboflow “Construction Safety PPE” (≥ 1 500 images)
- Supplemental COCO‑person subset for variety
- ~200‑300 self‑collected images (hard‑hat/vest in actual site lighting)
- Annotate with CVAT or Roboflow web UI, export YOLO format

## MLOps
- Git‑LFS for `*.onnx` files (if > 10 MB)
- GitHub Actions CI: lint, unit test, latency benchmark
- Model drift logging (confidence distribution over time)
- Retraining trigger when mAP drops > 0.05 for two consecutive weeks