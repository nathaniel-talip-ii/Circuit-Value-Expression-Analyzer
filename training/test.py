from ultralytics import YOLO
import math

model = YOLO("runs/obb/train_v11/weights/component_obb_v8.pt")

results = model.predict(
    source="test_circuit_2.png",
    imgsz=1024,
    show=True,
    save=True,
    line_width=2
)

res = results[0]
obb = res.obb

if obb is None:
    print("No oriented bounding boxes detected.")
    exit()

# Get data
xywhr = obb.xywhr              # (N, 5)
class_ids = obb.cls.int()     # (N,)
names = res.names             # dict: {id: name}

angles_rad = xywhr[:, 4].cpu().numpy()
angles_deg = angles_rad * 180.0 / math.pi

# Print results
print("\nDetected Components and Angles:\n")

for i in range(len(class_ids)):
    class_id = int(class_ids[i])
    name = names[class_id]
    angle = angles_deg[i]

    print(f"{name}: {angle:.2f}°")
