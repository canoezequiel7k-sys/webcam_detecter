# src/visualizer.py
import cv2

def draw_detections(frame, detections, highlight_classes=None):
    """Dibuja cajas y etiquetas en el frame."""
    hcls = set([c.lower() for c in (highlight_classes or [])])

    for det in detections:
        x1, y1, x2, y2 = det["bbox"]
        label = det["label"]
        conf = det["conf"]

        color = (0, 0, 255) if label.lower() in hcls else (0, 255, 0)

        cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
        text = f"{label} {conf:.2f}"
        cv2.putText(frame, text, (x1, max(15, y1 - 8)), cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)

    return frame