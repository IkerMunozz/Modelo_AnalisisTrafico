# Sistema Inteligente de Análisis de Tráfico - NeuralHack 2026

Sistema de detección y análisis de vehículos en imágenes aéreas usando YOLOv8, con generación de métricas de movilidad y registro blockchain.

## Instalación
```bash
pip install ultralytics
```

### 1. Entrenar el modelo
```bash
python train.py
```
El modelo entrenado se guarda en `runs/train/traffic_aerial_10epochs/weights/best.pt`

### 2. Generar métricas
```bash
python metricas.py
```
Los resultados se guardan en `results/` con:
- `detected_XXX.jpg` - Imágenes con detecciones
- `result_XXX.json` - Métricas individuales por escena
- `complete.json` - Análisis completo (usado para visualización en tiempo real)
- `summary.csv` - Resumen en tabla

### 3. Visualizar en tiempo real (opcional)
El archivo `results/complete.json` contiene todas las métricas y se puede usar para dashboards web o visualización en tiempo real.
## Características

- Detección de 4 tipos de vehículos (car, motorcycle, truck, bus)
- Métricas: conteo, densidad, ocupación, análisis de riesgos
- Hash SHA-256 para trazabilidad blockchain
- Dataset: 500 imágenes de rotondas españolas (train/val/test)
