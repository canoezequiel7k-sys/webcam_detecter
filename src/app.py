# src/app.py
import argparse
import logging
import cv2

from src.config import (
    MODEL_NAME,
    IMG_SIZE,
    CONF_THRESHOLD,
    TARGET_CLASSES,
    CAMERA_INDEX,
    FRAME_WIDTH,
    FRAME_HEIGHT,
    SAVE_DIR,
    SAVE_CROP,
    SAVE_COOLDOWN_SECONDS,
    WINDOW_NAME,
)
from src.detector import Detector
from src.visualizer import draw_detections
from src.saver import ImageSaver

def parse_args():
    p = argparse.ArgumentParser(description="Object Detector (YOLOv8) - Webcam")
    p.add_argument("--model", default=MODEL_NAME)
    p.add_argument("--conf", type=float, default=CONF_THRESHOLD)
    p.add_argument("--imgsz", type=int, default=IMG_SIZE)
    p.add_argument("--camera", type=int, default=CAMERA_INDEX)
    p.add_argument("--targets", default=','.join(TARGET_CLASSES), help="Lista separada por comas de clases a guardar/ destacar")
    p.add_argument("--save-dir", default=str(SAVE_DIR))
    p.add_argument("--save-crop", action="store_true", help="Guardar crops (si no se especifica, usa el valor de config)")
    p.add_argument("--cooldown", type=int, default=SAVE_COOLDOWN_SECONDS)
    return p.parse_args()

def main():
    args = parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
    targets = set([t.strip().lower() for t in args.targets.split(",") if t.strip()])
    detector = Detector(model_name=args.model, imgsz=args.imgsz, conf=args.conf)
    saver = ImageSaver(save_dir=args.save_dir, crop=(args.save_crop or SAVE_CROP), cooldown_seconds=args.cooldown)
    logging.info(f"Objetivos: {targets}")
    logging.info("Presiona 'q' para salir")

    try:
        for result in detector.stream(source=args.camera):
            frame = result.orig_img.copy()
            detections = detector.parse_result(result)
            frame = draw_detections(frame, detections, highlight_classes=targets)
            saver.save_if_needed(frame, detections, targets)
            cv2.imshow(WINDOW_NAME, frame)
            if cv2.waitKey(1) & 0xFF == ord("q"):
                logging.info("Salida por tecla 'q'.")
                break

    except KeyboardInterrupt:
        logging.info("Interrumpido por usuario")

    finally:
        saver.shutdown()
        cv2.destroyAllWindows()

if __name__ == "__main__":
    main()