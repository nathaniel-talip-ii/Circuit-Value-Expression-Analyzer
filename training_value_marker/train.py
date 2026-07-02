from ultralytics import YOLO

model_obb = YOLO("models/yolov8m-obb.pt")
model_obb.train(data="data.yaml", imgsz=256, epochs=100, device=0)