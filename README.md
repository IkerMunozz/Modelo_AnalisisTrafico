# Sistema Inteligente de Análisis de Tráfico - NeuralHack 2026

Sistema de detección y análisis de vehículos en imágenes aéreas usando YOLOv8, con generación de métricas de movilidad y registro blockchain.

## Instalación
```bash
pip install -r requirements.txt
```

## Uso
```bash
python analyze_traffic.py
```

Los resultados se guardan en `results/` con imágenes procesadas, JSONs con métricas y CSV resumen.

## Características

- Detección de 4 tipos de vehículos (car, motorcycle, truck, bus)
- Métricas: conteo, densidad, ocupación, análisis de riesgos
- Hash SHA-256 para trazabilidad blockchain
- Dataset: 500 imágenes de rotondas españolas (train/val/test)
