

from ultralytics import YOLO
import os

# ── Paths ──────────────────────────────────────────────────────────────────
DATA_YAML   = os.path.join(os.path.dirname(__file__), "data.yaml")
BASE_MODEL  = os.path.join(os.path.dirname(__file__), "yolo11n.pt")  # pretrained weights

# ── Hyperparameters ────────────────────────────────────────────────────────
EPOCHS      = 5      # increase for better accuracy; use 50 for a quick test run
IMG_SIZE    = 640       # standard YOLO input size
BATCH_SIZE  = 16        # reduce to 8 if you run out of VRAM
WORKERS     = 4
LR0         = 0.01      # initial learning rate
PROJECT     = "runs/detect"
RUN_NAME    = "visionaid_yolo11n"

def main():
    # Load pretrained model (transfer learning from COCO weights)
    model = YOLO(BASE_MODEL)

    print(f"Starting training on: {DATA_YAML}")
    print(f"Epochs: {EPOCHS}  |  Image size: {IMG_SIZE}  |  Batch: {BATCH_SIZE}")

    results = model.train(
        data=DATA_YAML,
        epochs=EPOCHS,
        imgsz=IMG_SIZE,
        batch=BATCH_SIZE,
        workers=WORKERS,
        lr0=LR0,
        project=PROJECT,
        name=RUN_NAME,
        patience=20,        # stop early if no improvement after 20 epochs
        save=True,
        save_period=10,     # save checkpoint every 10 epochs
        val=True,
        plots=True,         # save training plots (precision, recall, mAP)
        verbose=True,
    )

    print("\n✅ Training complete!")
    best_weights = os.path.join(PROJECT, RUN_NAME, "weights", "best.pt")
    print(f"   Best model saved to: {best_weights}")
    print(f"\n👉 Update detect.py to use:\n   model = YOLO('{best_weights}')")
    return results


if __name__ == "__main__":
    main()

