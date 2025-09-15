# Webcam Object Detector - YOLOv8

Proyecto en Python para **detección de objetos en tiempo real** usando la webcam.

## Descripción

Detecta objetos basicos como celular, teclado, libro, anteojos, peluches, almohadas, textos, etc...  
Permite guardar imágenes automáticamente al detectar los objetos o manualmente.  
Construido con Python, YOLOv8 y OpenCV, la idea es seguir desarrollándolo, integrando eventualmente una IA que pueda reconocer objetos específicos de forma más inteligente.

## Estructura del proyecto

webcam_detecter/
├── assets/ # diagrama y recursos
├── captures/ # fotos guardadas
├── src/ # código fuente
├── requirements.txt
├── yolov8n.pt # modelo preentrenado
├── README.md
└── diagrama.txt

## Requisitos

- Python 3.10+  
- Paquetes: `opencv-python`, `ultralytics`, `numpy`

Instalación:

```bash
python -m venv venv
venv\Scripts\activate      # Windows
source venv/bin/activate   # Linux/Mac
pip install -r requirements.txt



Uso: 

python -m src.app --camera 0 --targets "cell phone,keyboard,book,glasses,calculator" --save-dir captures --model yolov8n.pt


Q = salir


S = Guardar imagen