import sys, time, glob
from ultralytics import YOLO
w = sys.argv[1]
img = glob.glob("datasets/val/images/*")[0]
m = YOLO(w, task="detect")
for _ in range(5): m.predict(img, device="cpu", imgsz=640, verbose=False)
t = []
for _ in range(50):
    s = time.perf_counter(); m.predict(img, device="cpu", imgsz=640, verbose=False); t.append((time.perf_counter() - s) * 1000)
t.sort(); print(f"{w}: mean {sum(t)/len(t):.1f} ms, p95 {t[47]:.1f} ms, ~{1000/(sum(t)/len(t)):.1f} FPS (laptop CPU)")
