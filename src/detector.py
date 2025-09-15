# src/detector.py
from ultralytics import YOLO
import logging

class Detector:
    """Carga el modelo YOLO y provee stream de inferencia."""

    def __init__(self, model_name: str = "yolov8n.pt", imgsz: int = 640, conf: float = 0.35):
        self.model_name = model_name
        self.imgsz = imgsz
        self.conf = conf
        logging.info(f"Cargando modelo: {model_name} (imgsz={imgsz}, conf={conf})")
        self.model = YOLO(model_name)
        self.names = self.model.names

    def stream(self, source=0):
        """Retorna un generador (stream) de resultados."""
        return self.model.predict(source=source, imgsz=self.imgsz, conf=self.conf, stream=True)

    @staticmethod
    def parse_result(result):
        """Convierte el resultado del modelo a lista de detecciones simples."""
        detections = []
        boxes = result.boxes
        if boxes is None:
            return detections

        for box in boxes:
            xyxy = box.xyxy[0].cpu().numpy().astype(int).tolist()
            conf = float(box.conf[0])
            cls_id = int(box.cls[0])
            label = result.names.get(cls_id, str(cls_id)) if hasattr(result, "names") else str(cls_id)

            detections.append({
                "bbox": xyxy,
                "conf": conf,
                "cls_id": cls_id,
                "label": label,
            })

        return detections