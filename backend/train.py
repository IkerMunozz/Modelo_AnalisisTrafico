from ultralytics import YOLO



DATA_YAML = 'dataset_yolo/data.yaml'
EPOCHS = 10
IMG_SIZE = 640
BATCH_SIZE = 16


model = YOLO('yolov8n.pt')



results = model.train(
    data=DATA_YAML,
    epochs=EPOCHS,
    imgsz=IMG_SIZE,
    batch=BATCH_SIZE,
    name='traffic_aerial_10epochs',
    project='runs/train',
    patience=5,
    save=True,
    plots=True,
    device='cpu',  
    verbose=True,
    cache=True,
    workers=4
)



best_model = 'runs/train/traffic_aerial_10epochs/weights/best.pt'


trained_model = YOLO(best_model)
metrics = trained_model.val()



import cv2
from pathlib import Path
import os

os.makedirs('test_results', exist_ok=True)

val_images = list(Path('dataset_yolo/val/images').glob('*.jpg'))[:5]

for idx, img_path in enumerate(val_images, 1):
    print(f"   Procesando {idx}/5: {img_path.name}")
    
    results = trained_model(str(img_path), conf=0.25)
    result_img = results[0].plot()
    cv2.imwrite(f'test_results/test_{idx}.jpg', result_img)
    
    num_detections = len(results[0].boxes)
    print(f"      → {num_detections} vehículos detectados")

