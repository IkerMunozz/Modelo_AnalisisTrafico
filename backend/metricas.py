import os
import json
import hashlib
from datetime import datetime
from pathlib import Path
import cv2
import numpy as np
import pandas as pd
from ultralytics import YOLO


BASE_DIR = Path(__file__).resolve().parent

IMGS_DIR = BASE_DIR / 'dataset_yolo/test/images' 
MODEL_PATH = BASE_DIR / 'runs/detect/runs/train/traffic_aerial_10epochs/weights/best.pt'
RESULTS_DIR = BASE_DIR / 'results'

NUM_IMAGES = 100
CONF_THRESHOLD = 0.25

RESULTS_DIR.mkdir(exist_ok=True)


class TrafficAnalyzer:
    def __init__(self, model_path):
        self.model = YOLO(str(model_path))
        self.vehicle_classes = ['car', 'motorcycle', 'bus', 'truck']
        self.history = []
    
    def detect_vehicles(self, image_path):
        results = self.model(str(image_path), conf=CONF_THRESHOLD, verbose=False)
        
        detections = []
        for result in results:
            for box in result.boxes:
                class_name = self.model.names[int(box.cls[0])]
                if class_name in self.vehicle_classes:
                    bbox = box.xyxy[0].tolist()
                    detections.append({
                        'class': class_name,
                        'confidence': float(box.conf[0]),
                        'bbox': bbox,
                        'center': [(bbox[0]+bbox[2])/2, (bbox[1]+bbox[3])/2],
                        'area': (bbox[2]-bbox[0]) * (bbox[3]-bbox[1])
                    })
        
        return detections, results[0].plot()
    
    def calculate_metrics(self, detections, image_size):
        width, height = image_size
        image_area = width * height
        
        counts = {'car': 0, 'motorcycle': 0, 'truck': 0, 'bus': 0}
        for det in detections:
            counts[det['class']] += 1
        
        total = sum(counts.values())
        density = total / image_area if image_area > 0 else 0
        vehicle_area = sum(d['area'] for d in detections)
        occupancy = (vehicle_area / image_area) * 100 if image_area > 0 else 0
        
        close_pairs = 0
        for i, d1 in enumerate(detections):
            for d2 in detections[i+1:]:
                dist = np.sqrt((d1['center'][0]-d2['center'][0])**2 + (d1['center'][1]-d2['center'][1])**2)
                if dist < 50:
                    close_pairs += 1
        
        risks = []
        if total > 20:
            risks.append('Alta densidad')
        if close_pairs > 5:
            risks.append('Congestión')
        
        risk_level = 'ALTO' if len(risks) >= 2 else 'MEDIO' if len(risks) == 1 else 'BAJO'
        
        return {
            'total_vehicles': total,
            'counts': counts,
            'density': round(density * 1000, 2),
            'occupancy_%': round(occupancy, 2),
            'close_pairs': close_pairs,
            'risk_level': risk_level,
            'risks': risks
        }
    
    def generate_hash(self, metrics):
        data = json.dumps(metrics, sort_keys=True)
        return hashlib.sha256(data.encode()).hexdigest()
    
    def analyze(self, image_path):
        detections, img_boxes = self.detect_vehicles(image_path)
        
        img = cv2.imread(str(image_path))
        metrics = self.calculate_metrics(detections, (img.shape[1], img.shape[0]))
        
        result = {
            'scene': image_path.stem,
            'timestamp': datetime.now().isoformat(),
            'metrics': metrics,
            'hash': self.generate_hash(metrics)
        }
        
        self.history.append(result)
        return result, img_boxes
    
    def compare(self):
        if len(self.history) < 2:
            return None
        
        totals = [h['metrics']['total_vehicles'] for h in self.history]
        return {
            'avg': round(np.mean(totals), 2),
            'max': max(totals),
            'min': min(totals),
            'trend': 'Creciente' if totals[-1] > totals[0] else 'Decreciente'
        }


def main():
    analyzer = TrafficAnalyzer(MODEL_PATH)
    image_files = sorted(list(IMGS_DIR.glob('*.jpg')))[:NUM_IMAGES]
    
    print(f"Procesando {len(image_files)} imágenes...\n")
    
    all_results = []
    
    for idx, img_path in enumerate(image_files, 1):
        result, img_boxes = analyzer.analyze(img_path)
        all_results.append(result)
        
        cv2.imwrite(str(RESULTS_DIR / f"detected_{idx:03d}.jpg"), img_boxes)
        
        with open(RESULTS_DIR / f"result_{idx:03d}.json", 'w') as f:
            json.dump(result, f, indent=2)
        
        print(f"{idx}. {result['scene']}: {result['metrics']['total_vehicles']} vehículos | Riesgo: {result['metrics']['risk_level']}")
    
    comparison = analyzer.compare()
    
    if comparison:
        print(f"\nComparación: Promedio {comparison['avg']} | Máx {comparison['max']} | Mín {comparison['min']} | {comparison['trend']}")
    
    df = pd.DataFrame([
        {
            'Scene': r['scene'],
            'Total': r['metrics']['total_vehicles'],
            'Cars': r['metrics']['counts']['car'],
            'Motorcycles': r['metrics']['counts']['motorcycle'],
            'Trucks': r['metrics']['counts']['truck'],
            'Buses': r['metrics']['counts']['bus'],
            'Density': r['metrics']['density'],
            'Occupancy_%': r['metrics']['occupancy_%'],
            'Risk': r['metrics']['risk_level'],
            'Hash': r['hash'][:16]
        }
        for r in all_results
    ])
    
    df.to_csv(RESULTS_DIR / 'summary.csv', index=False)
    
    with open(RESULTS_DIR / 'complete.json', 'w') as f:
        json.dump({
            'metadata': {
                'total_images': len(all_results),
                'total_vehicles': sum(r['metrics']['total_vehicles'] for r in all_results),
                'date': datetime.now().isoformat()
            },
            'comparison': comparison,
            'results': all_results
        }, f, indent=2)
    
    print(f"\n✅ Completado: {len(all_results)} imágenes | {sum(r['metrics']['total_vehicles'] for r in all_results)} vehículos")


if __name__ == "__main__":
    main()
