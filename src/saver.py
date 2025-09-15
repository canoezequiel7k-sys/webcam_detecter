# src/saver.py
from pathlib import Path
import time
import cv2
from concurrent.futures import ThreadPoolExecutor
import logging

class ImageSaver:
    def __init__(self, save_dir: Path, crop: bool = True, cooldown_seconds: int = 5, max_workers: int = 1):
        self.save_dir = Path(save_dir)
        self.save_dir.mkdir(parents=True, exist_ok=True)
        self.crop = crop
        self.cooldown = cooldown_seconds
        self.executor = ThreadPoolExecutor(max_workers=max_workers)
        self._last_saved = {}

    def _safe_crop(self, img, bbox, pad=10):
        x1, y1, x2, y2 = bbox
        h, w = img.shape[:2]
        x1 = max(0, x1 - pad)
        y1 = max(0, y1 - pad)
        x2 = min(w, x2 + pad)
        y2 = min(h, y2 + pad)
        return img[y1:y2, x1:x2]

    def _do_save(self, img, label, conf):
        ts = time.strftime("%Y%m%d_%H%M%S")
        filename = f"{label.replace(' ', '_')}_{ts}_{int(conf*100)}.jpg"
        path = self.save_dir / filename
        try:
            cv2.imwrite(str(path), img)
            logging.info(f"Guardado: {path}")
        except Exception as e:
            logging.exception("Error guardando imagen: %s", e)

    def save_if_needed(self, frame, detections, target_labels):
        now = time.time()
        for det in detections:
            label = det["label"]
            conf = det["conf"]
            if label.lower() not in target_labels:
                continue

            last = self._last_saved.get(label.lower(), 0)
            if now - last < self.cooldown:
                continue

            if self.crop:
                try:
                    img_to_save = self._safe_crop(frame, det["bbox"])
                except Exception:
                    img_to_save = frame
            else:
                img_to_save = frame

            self.executor.submit(self._do_save, img_to_save, label, conf)
            self._last_saved[label.lower()] = now

    def shutdown(self):
        self.executor.shutdown(wait=True)