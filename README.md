# SegmaFusion Lite

AI-powered satellite image segmentation with a trained **U-Net** model and the
**DeepGlobe Land Cover** dataset.

SegmaFusion Lite is a Flask web application that lets a signed-in user upload a
satellite image, run pixel-level land-cover segmentation, and inspect the
resulting mask, overlay and class distribution. It also includes a paginated
explorer for the DeepGlobe image/mask pairs.

---

## Features

- **Accounts** — registration, sign-in, sign-out; passwords hashed with
  Werkzeug, duplicate e-mail prevention, server-side validation and CSRF
  protection.
- **Dashboard** — real dataset size, your saved analysis count, model status,
  recent analyses and the project configuration.
- **Dataset explorer** — 803 matched satellite/mask pairs with search,
  pagination and server-cached thumbnails (full 2448 px images are only
  downloaded on demand).
- **Satellite segmentation** — drag-and-drop upload with preview, format and
  size validation, a processing indicator, and friendly error handling.
- **Results** — original image, predicted mask, blended overlay, dominant
  class, a class-by-class pixel distribution chart and the seven-class colour
  legend.
- **Responsive UI** — dark navy / white / purple palette with a cyan accent,
  collapsible sidebar on small screens, keyboard and focus support.
- **Safe by default** — 10 MB upload limit, image verification, path-traversal
  protection for dataset files, custom 400/404/413/500 pages.

### Land-cover classes

| Class | Colour |
| --- | --- |
| Urban land | Cyan |
| Agriculture land | Yellow |
| Rangeland | Magenta |
| Forest land | Green |
| Water | Blue |
| Barren land | White |
| Unknown | Black |

> Percentages on the results page describe the share of **predicted pixels** in
> each class. They are **not** model accuracy, precision or confidence.

---

## Tech stack

- Python 3.12
- Flask 3.1
- TensorFlow / Keras 2.21 (U-Net inference)
- OpenCV 5 and Pillow 13 (image processing)
- SQLite (users and prediction history)

---

## Project structure

```
SegmaFusion/
├── Dataset/
│   └── DeepGlobe/
│       ├── train/            # <id>_sat.jpg + <id>_mask.png pairs
│       ├── valid/
│       └── test/
├── models/
│   └── segmafusion_unet_weighted_final.keras
├── src/
│   ├── predict.py            # model loading + inference + statistics
│   ├── unet_model.py
│   └── train_unet.py
├── Website/
│   ├── app.py                # Flask application
│   ├── segmafusion.db        # SQLite database (created automatically)
│   ├── templates/            # base, auth, dashboard, dataset, satellite, results
│   ├── static/               # style.css, script.js, upload.js, loader, logo
│   ├── uploads/              # uploaded originals (runtime)
│   └── static/results/       # generated masks and overlays (runtime)
├── requirements.txt
└── README.md
```

---

## Installation

The project already ships with a `.venv`. If you need to recreate it:

```powershell
cd "C:\Users\uttam\OneDrive\ENGG\MINI-PROJECT\SegmaFusion"
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install --upgrade pip
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

If you cannot use the existing virtual environment, install the same
dependencies globally with `pip install -r requirements.txt`.

### Required files

These are large and are not committed to Git, so place them manually:

1. **Trained model** — `models/segmafusion_unet_weighted_final.keras`
2. **Dataset** — `Dataset/DeepGlobe/train/` containing matching
   `<id>_sat.jpg` and `<id>_mask.png` files.

The app still starts without them, but dataset pages will be empty and
segmentation will show a clear "model file missing" message.

---

## Run the application

From the project root (the folder that contains `.venv`, `Website`, `src` and
`models`):

```powershell
.\.venv\Scripts\python.exe Website\app.py
```

Then open:

```
http://127.0.0.1:5000
```

The SQLite database and required folders are created automatically on first
start. Register an account, sign in, and use the sidebar to open the dataset or
run a segmentation.

### Environment variables (optional)

| Variable | Default | Purpose |
| --- | --- | --- |
| `PORT` | `5000` | Port the development server listens on |
| `FLASK_DEBUG` | `1` | Set to `0` to disable the debugger/reloader |
| `SEGMAFUSION_SECRET_KEY` | dev value | **Set a random value before any real deployment** |

Example:

```powershell
$env:SEGMAFUSION_SECRET_KEY = "a-long-random-string"
$env:FLASK_DEBUG = "0"
.\.venv\Scripts\python.exe Website\app.py
```

To generate a secret:

```powershell
.\.venv\Scripts\python.exe -c "import secrets; print(secrets.token_urlsafe(48))"
```

---

## Using the app

1. **Create an account** and sign in.
2. The **Dashboard** shows live dataset/analysis statistics.
3. Open **Dataset Explorer** to compare satellite tiles with their
   ground-truth masks and read the class legend.
4. Open **Satellite Segmentation**, drag in a JPG/PNG (max 10 MB), preview it
   and run the model.
5. Review the **Results** page: original, predicted mask, overlay, dominant
   class, pixel distribution and legend. Past analyses stay in the dashboard.

---

## Run the model directly (optional)

```powershell
.\.venv\Scripts\python.exe -c "from src.predict import predict_image; r = predict_image('Dataset/DeepGlobe/train/100694_sat.jpg'); print(r['statistics'])"
```

---

## Troubleshooting

| Symptom | Fix |
| --- | --- |
| `ModuleNotFoundError: src` | Run `Website\app.py` from the project root, not from inside `Website`. |
| "The trained U-Net model file is missing" | Ensure `models/segmafusion_unet_weighted_final.keras` exists. |
| Dataset explorer is empty | Ensure `Dataset/DeepGlobe/train` contains `<id>_sat.jpg` and matching `<id>_mask.png` files. |
| TensorFlow warnings about oneDNN / CPU | Informational only; inference runs on CPU. |
| Upload rejected as "too large" | Images are limited to 10 MB. |
| "security token was invalid" | Refresh the page and submit the form again (the session expired). |

---

## Notes

- This is a development server. For production use a WSGI server (for example
  Waitress or Gunicorn) and a proper secret key.
- Uploaded originals are stored in `Website/uploads/`; generated masks and
  overlays in `Website/static/results/`. Dataset thumbnails are cached in
  `Website/static/dataset_thumbs/`.
