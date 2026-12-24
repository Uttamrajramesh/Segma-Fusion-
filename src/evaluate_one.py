from pathlib import Path
import cv2
import numpy as np

PROJECT_DIR = Path(__file__).resolve().parent.parent

GT_PATH = PROJECT_DIR / "Dataaset" / "DeepGlobe" / "train" / "100694_mask.png"
PRED_PATH = PROJECT_DIR / "results" / "predicted_mask.png"

CLASS_COLORS = {
    "Agriculture land": (255, 255, 0),
    "Rangeland": (255, 0, 255)
}

ground_truth = cv2.imread(str(GT_PATH))
ground_truth = cv2.cvtColor(ground_truth, cv2.COLOR_BGR2RGB)

ground_truth = cv2.resize(
    ground_truth,
    (256, 256),
    interpolation=cv2.INTER_NEAREST
)

prediction = cv2.imread(str(PRED_PATH))
prediction = cv2.cvtColor(prediction, cv2.COLOR_BGR2RGB)

print("CLASS-WISE SEGMENTATION EVALUATION")

for class_name, color in CLASS_COLORS.items():

    gt = np.all(ground_truth == color, axis=-1)
    pred = np.all(prediction == color, axis=-1)

    intersection = np.logical_and(gt, pred).sum()
    union = np.logical_or(gt, pred).sum()

    iou = intersection / union if union > 0 else 0

    print(f"\n{class_name}")
    print(f"Ground Truth Pixels: {gt.sum()}")
    print(f"Predicted Pixels: {pred.sum()}")
    print(f"IoU: {iou * 100:.2f}%")