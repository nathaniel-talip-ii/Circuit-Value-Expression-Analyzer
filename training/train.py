from ultralytics import YOLO

use_obb = False # if false, train for segmented. if true, train for obb

if (use_obb):
    model_obb = YOLO("models/yolo11m-obb.pt")
    model_obb.train(data="data_obb.yaml", imgsz=256, epochs=100, device=0)
else:
    model_seg = YOLO("models/yolo11m-seg.pt")
    model_seg.train(data="data_seg.yaml", imgsz=256, epochs=100, device=0)