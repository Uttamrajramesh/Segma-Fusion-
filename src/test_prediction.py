from pathlib import Path
import cv2

from predict import predict_image

PROJECT_DIR = Path(__file__).resolve().parent.parent

IMAGE_PATH = (
    PROJECT_DIR / "Dataaset" / "DeepGlobe" /
    "train" / "100694_sat.jpg"
)

RESULT_DIR = PROJECT_DIR / "results"
RESULT_DIR.mkdir(exist_ok=True)

# Run U-Net prediction
result = predict_image(IMAGE_PATH)

# Save segmentation outputs
cv2.imwrite(
    str(RESULT_DIR / "predicted_mask.png"),
    cv2.cvtColor(result["mask"], cv2.COLOR_RGB2BGR)
)

cv2.imwrite(
    str(RESULT_DIR / "prediction_overlay.png"),
    cv2.cvtColor(result["overlay"], cv2.COLOR_RGB2BGR)
)

print("Prediction images saved successfully!")
print("Results folder:", RESULT_DIR)