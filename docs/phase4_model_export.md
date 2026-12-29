# Phase 4: Model Export & Edge Optimization

## Source weights
`runs/detect/runs/detect/aegis_phase2-2/weights/best.pt` (YOLOv8n, 10 classes:
hardhat, mask, no-hardhat, no-mask, no-safety vest, person, safety cone,
safety vest, machinery, vehicle). Weights are git-ignored by design.

## ONNX export
    yolo export model=runs/detect/runs/detect/aegis_phase2-2/weights/best.pt format=onnx imgsz=640 simplify=True

Output `best.onnx` is written next to the weights. Deployment targets:
- Jetson: build a TensorRT engine from the ONNX (`trtexec --onnx=best.onnx --saveEngine=best.engine --fp16`).
- Raspberry Pi 5: ONNX Runtime (ARM64) or NCNN; the Pi 5 has no NPU.

## TFLite
Not exported. Ultralytics' TFLite/LiteRT export is unsupported on Windows. It
can be run under WSL or Colab, but ONNX already covers both edge targets.

## Validation
The exported model was checked live on webcam input using
`inference_logging.py` (PPE classes detected). Quantitative parity and edge
latency benchmarks are still pending.

## Lesson learned
An earlier export and parity check used COCO weights (`runs/detect/train`), not
the PPE model. Always confirm `model.names` before exporting.