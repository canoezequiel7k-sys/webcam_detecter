# src/config.py
from pathlib import Path

# Modelo y parámetros de inferencia
MODEL_NAME = "best.pt"  # modelo ligero
IMG_SIZE = 640
CONF_THRESHOLD = 0.35

# Objetos a resaltar/guardar (minúsculas)
TARGET_CLASSES = ["cell phone", "keyboard", "bottle", "book", "glasses", "calculator"]

# Cámara
CAMERA_INDEX = 0
FRAME_WIDTH = 640
FRAME_HEIGHT = 480

# Guardado de capturas
SAVE_DIR = Path(__file__).resolve().parent.parent / "captures"
SAVE_CROP = True              # guarda la región recortada alrededor del objeto
SAVE_COOLDOWN_SECONDS = 5     # cooldown por etiqueta para evitar spam de guardados

# Visual
WINDOW_NAME = "Object Detector"