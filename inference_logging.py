import csv, time
from datetime import datetime
from pathlib import Path
import cv2
FACES = cv2.CascadeClassifier(cv2.data.haarcascades + "haarcascade_frontalface_default.xml")

def blur_faces(img):
    g = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    for (x, y, w, h) in FACES.detectMultiScale(g, 1.1, 4, minSize=(30, 30)):
        img[y:y+h, x:x+w] = cv2.GaussianBlur(img[y:y+h, x:x+w], (51, 51), 0)
    return img
from ultralytics import YOLO

WEIGHTS = "runs/detect/runs/detect/aegis_phase2-2/weights/best.pt"
CONF = 0.25
COOLDOWN = 5  # seconds between alerts of the same violation type

ALERTS = Path("alerts"); ALERTS.mkdir(exist_ok=True)
LOG = Path("violations.csv")
if not LOG.exists():
    LOG.write_text("timestamp,violation,confidence,bbox,snapshot\n")

model = YOLO(WEIGHTS)
last = {}
cap = cv2.VideoCapture(0, cv2.CAP_DSHOW)

while cap.isOpened():
    ok, frame = cap.read()
    if not ok:
        break
    r = model.predict(frame, conf=CONF, imgsz=640, verbose=False)[0]
    now = time.time()
    if int(now) != int(last.get("_t", 0)):
        last["_t"] = now
        print([(model.names[int(b.cls)], round(float(b.conf), 2)) for b in r.boxes])
        
    for b in r.boxes:
        name = model.names[int(b.cls)]
        if not name.lower().startswith("no-"):   # no-hardhat, no-mask, no-safety vest
            continue
        if now - last.get(name, 0) < COOLDOWN:
            continue
        last[name] = now
        x1, y1, x2, y2 = (max(int(v), 0) for v in b.xyxy[0])
        stamp = datetime.now()
        path = ALERTS / f"{stamp:%Y%m%d_%H%M%S}_{name.replace(' ', '_')}.jpg"
        cv2.imwrite(str(path), blur_faces(frame[y1:y2, x1:x2].copy()))
        with LOG.open("a", newline="") as f:
            csv.writer(f).writerow([stamp.isoformat(timespec="seconds"), name,
                                    f"{float(b.conf):.2f}", f"{x1},{y1},{x2},{y2}", path.as_posix()])
        print(f"VIOLATION {name} {float(b.conf):.2f} -> {path}")
    cv2.imshow("AEGIS", r.plot())
    if cv2.waitKey(1) & 0xFF == ord("q"):
        break

cap.release()
cv2.destroyAllWindows()
