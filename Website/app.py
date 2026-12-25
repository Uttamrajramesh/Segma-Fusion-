"""SegmaFusion Lite — Flask web application.

Preserves the original authentication, dataset explorer and U-Net
prediction workflow while adding:
  * server-side validation and CSRF protection
  * paginated dataset explorer with cached thumbnails
  * saved prediction history per user
  * friendly error pages and flash messages
"""

import json
import logging
import math
import os
import re
import secrets
import sqlite3
import threading
import uuid
from contextlib import contextmanager
from datetime import datetime
from functools import wraps
from pathlib import Path

import cv2
from flask import (
    Flask,
    abort,
    flash,
    redirect,
    render_template,
    request,
    send_from_directory,
    session,
    url_for,
)
from PIL import Image
from werkzeug.security import check_password_hash, generate_password_hash
from werkzeug.utils import secure_filename

BASE_DIR = Path(__file__).resolve().parent
PROJECT_DIR = BASE_DIR.parent
DATABASE = BASE_DIR / "segmafusion.db"

DATASET_DIR = PROJECT_DIR / "Dataset" / "DeepGlobe"
TRAIN_DIR = DATASET_DIR / "train"

UPLOAD_DIR = BASE_DIR / "uploads"
UPLOAD_DIR.mkdir(parents=True, exist_ok=True)

RESULTS_DIR = BASE_DIR / "static" / "results"
RESULTS_DIR.mkdir(parents=True, exist_ok=True)

THUMB_DIR = BASE_DIR / "static" / "dataset_thumbs"
THUMB_DIR.mkdir(parents=True, exist_ok=True)

# Allow at most 10 MB per uploaded image.
MAX_UPLOAD_BYTES = 10 * 1024 * 1024
DATASET_PER_PAGE = 12

# Ignore absurdly large images while decoding thumbnails (decompression bombs).
Image.MAX_IMAGE_PIXELS = 50_000_000

# Make the project root importable so `src.predict` resolves.
import sys

sys.path.insert(0, str(PROJECT_DIR))

from src.predict import (  # noqa: E402  (path setup must happen first)
    CLASS_COLORS,
    CLASS_NAMES,
    MODEL_PATH,
    load_trained_model,
    predict_image,
)

EMAIL_PATTERN = re.compile(r"^[^@\s]+@[^@\s]+\.[^@\s]+$")
IMAGE_ID_PATTERN = re.compile(r"^[A-Za-z0-9_-]{1,80}$")
ALLOWED_EXTENSIONS = {"jpg", "jpeg", "png"}

MODEL = None
MODEL_LOCK = threading.Lock()

CLASS_DESCRIPTIONS = [
    "Built-up areas, roads and other artificial surfaces.",
    "Cropland, orchards and cultivated fields.",
    "Grassland, pasture and shrubland.",
    "Tree cover, plantations and dense vegetation.",
    "Rivers, lakes, ponds and other water bodies.",
    "Bare soil, sand, rock and exposed land.",
    "Pixels that do not belong to a defined class.",
]

LAND_COVER_CLASSES = [
    {
        "name": name,
        "color": "#{:02x}{:02x}{:02x}".format(
            int(CLASS_COLORS[index][0]),
            int(CLASS_COLORS[index][1]),
            int(CLASS_COLORS[index][2]),
        ),
        "description": CLASS_DESCRIPTIONS[index],
    }
    for index, name in enumerate(CLASS_NAMES)
]

app = Flask(__name__, template_folder="templates", static_folder="static")

# Use an environment variable in any real deployment.
app.config["SECRET_KEY"] = os.environ.get(
    "SEGMAFUSION_SECRET_KEY",
    "segmafusion-lite-dev-secret-change-before-deployment",
)
app.config["MAX_CONTENT_LENGTH"] = MAX_UPLOAD_BYTES
app.config["SESSION_COOKIE_HTTPONLY"] = True
app.config["SESSION_COOKIE_SAMESITE"] = "Lax"
app.config["TEMPLATES_AUTO_RELOAD"] = True

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
)
logger = logging.getLogger("segmafusion")


# ============================================================
# Database
# ============================================================

def get_db_connection():
    connection = sqlite3.connect(DATABASE)
    connection.row_factory = sqlite3.Row
    return connection


@contextmanager
def database():
    """Yield a connection, commit on success and always close it."""
    connection = sqlite3.connect(DATABASE)
    connection.row_factory = sqlite3.Row
    try:
        yield connection
        connection.commit()
    finally:
        connection.close()


def initialize_database():
    with database() as connection:
        connection.execute(
            """
            CREATE TABLE IF NOT EXISTS users (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                name TEXT NOT NULL,
                email TEXT NOT NULL UNIQUE,
                password_hash TEXT NOT NULL
            )
            """
        )
        connection.execute(
            """
            CREATE TABLE IF NOT EXISTS predictions (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                user_id INTEGER NOT NULL,
                original_file TEXT NOT NULL,
                mask_file TEXT NOT NULL,
                overlay_file TEXT NOT NULL,
                statistics TEXT NOT NULL DEFAULT '{}',
                pixel_counts TEXT NOT NULL DEFAULT '{}',
                created_at TEXT NOT NULL DEFAULT (datetime('now')),
                FOREIGN KEY (user_id) REFERENCES users (id)
            )
            """
        )
        connection.execute(
            """
            CREATE INDEX IF NOT EXISTS idx_predictions_user
            ON predictions (user_id, id DESC)
            """
        )


initialize_database()



# ============================================================
# Helpers
# ============================================================

def login_required(view):
    @wraps(view)
    def wrapped_view(*args, **kwargs):
        if "user_id" not in session:
            flash("Please sign in to continue.", "info")
            return redirect(url_for("login"))
        return view(*args, **kwargs)

    return wrapped_view



def csrf_token():
    token = session.get("_csrf_token")
    if not token:
        token = secrets.token_urlsafe(32)
        session["_csrf_token"] = token
    return token


app.jinja_env.globals["csrf_token"] = csrf_token


@app.before_request
def csrf_protect():
    if request.method != "POST":
        return None

    expected = session.get("_csrf_token")
    supplied = request.form.get("_csrf", "")

    if not expected or not supplied or not secrets.compare_digest(expected, supplied):
        logger.warning("Rejected POST with a missing or invalid CSRF token: %s", request.path)
        abort(
            400,
            description=(
                "Your form session expired or the security token was invalid. "
                "Please refresh the page and try again."
            ),
        )

    return None


@app.after_request
def add_security_headers(response):
    response.headers.setdefault("X-Content-Type-Options", "nosniff")
    response.headers.setdefault("X-Frame-Options", "SAMEORIGIN")
    response.headers.setdefault("Referrer-Policy", "strict-origin-when-cross-origin")
    return response


@app.context_processor
def inject_globals():
    return {
        "land_cover_classes": LAND_COVER_CLASSES,
        "model_available": MODEL_PATH.is_file(),
        "model_filename": MODEL_PATH.name,
        "last_prediction_id": session.get("last_prediction_id"),
    }


@app.template_filter("comma")
def comma_filter(value):
    try:
        return f"{int(value):,}"
    except (TypeError, ValueError):
        return value


def pretty_timestamp(value):
    if not value:
        return "Unknown time"

    try:
        parsed = datetime.strptime(str(value), "%Y-%m-%d %H:%M:%S")
        return parsed.strftime("%d %b %Y, %H:%M UTC")
    except ValueError:
        return str(value)


def scan_dataset_samples():
    """Return every DeepGlobe image/mask pair currently on disk."""
    if not TRAIN_DIR.is_dir():
        return []

    samples = []

    for image_path in sorted(TRAIN_DIR.glob("*_sat.jpg")):
        image_id = image_path.stem.removesuffix("_sat")
        mask_path = TRAIN_DIR / f"{image_id}_mask.png"

        if mask_path.is_file():
            samples.append(
                {
                    "id": image_id,
                    "image": image_path.name,
                    "mask": mask_path.name,
                }
            )

    return samples


def build_class_rows(statistics, pixel_counts):
    """Combine the class palette with actual prediction figures."""
    rows = []

    for item in LAND_COVER_CLASSES:
        percentage = float(statistics.get(item["name"], 0) or 0)
        pixels = int(pixel_counts.get(item["name"], 0) or 0)

        rows.append(
            {
                **item,
                "percentage": f"{percentage:.2f}",
                "pixels": pixels,
            }
        )

    dominant = max(rows, key=lambda row: float(row["percentage"]))
    return rows, dominant


def cleanup_files(*paths):
    for path in paths:
        if path is None:
            continue
        try:
            Path(path).unlink(missing_ok=True)
        except OSError:
            logger.warning("Could not remove temporary file: %s", path)


# ============================================================
# Authentication
# ============================================================

@app.route("/")
def home():
    if "user_id" in session:
        return redirect(url_for("dashboard"))
    return render_template("login.html")


@app.route("/register", methods=["GET", "POST"])
def register():
    if "user_id" in session:
        return redirect(url_for("dashboard"))

    if request.method == "POST":
        name = request.form.get("name", "").strip()
        email = request.form.get("email", "").strip().lower()
        password = request.form.get("password", "")
        confirm_password = request.form.get("confirm_password", "")

        errors = []

        if not (2 <= len(name) <= 80):
            errors.append("Please enter a full name between 2 and 80 characters.")

        if len(email) > 120 or not EMAIL_PATTERN.match(email):
            errors.append("Please enter a valid email address.")

        if not (8 <= len(password) <= 128):
            errors.append("Password must contain between 8 and 128 characters.")

        if password != confirm_password:
            errors.append("The two passwords do not match.")

        if errors:
            for message in errors:
                flash(message, "error")
            return render_template("register.html", name=name, email=email)

        password_hash = generate_password_hash(password)

        try:
            with database() as connection:
                connection.execute(
                    """
                    INSERT INTO users (name, email, password_hash)
                    VALUES (?, ?, ?)
                    """,
                    (name, email, password_hash),
                )
        except sqlite3.IntegrityError:
            flash("An account with this email already exists. Please sign in.", "error")
            return render_template("register.html", name=name, email=email)
        except sqlite3.Error:
            logger.exception("Database error while registering a user")
            flash(
                "We could not create your account because the database is unavailable. "
                "Please try again in a moment.",
                "error",
            )
            return render_template("register.html", name=name, email=email)

        flash("Account created successfully. Please sign in.", "success")
        return redirect(url_for("login"))

    return render_template("register.html")


@app.route("/login", methods=["GET", "POST"])
def login():
    if request.method == "GET":
        if "user_id" in session:
            return redirect(url_for("dashboard"))
        return render_template("login.html")

    if request.method == "POST":
        email = request.form.get("email", "").strip().lower()
        password = request.form.get("password", "")

        if not email or not password:
            flash("Please enter both your email address and password.", "error")
            return render_template("login.html", email=email)

        try:
            with database() as connection:
                user = connection.execute(
                    "SELECT * FROM users WHERE email = ?",
                    (email,),
                ).fetchone()
        except sqlite3.Error:
            logger.exception("Database error while signing in")
            flash(
                "We could not reach the account database. Please try again in a moment.",
                "error",
            )
            return render_template("login.html", email=email)

        if user and check_password_hash(user["password_hash"], password):
            session.clear()
            session["user_id"] = user["id"]
            session["user_name"] = user["name"]
            return redirect(url_for("dashboard"))

        flash("Invalid email or password. Please try again.", "error")
        return render_template("login.html", email=email)

    return redirect(url_for("login"))


@app.route("/logout")
def logout():
    session.clear()
    flash("You have been signed out.", "success")
    return redirect(url_for("login"))


# ============================================================
# Dashboard
# ============================================================

@app.route("/dashboard")
@login_required
def dashboard():
    dataset_count = len(scan_dataset_samples())
    prediction_count = 0
    recent_predictions = []

    try:
        with database() as connection:
            row = connection.execute(
                "SELECT COUNT(*) AS total FROM predictions WHERE user_id = ?",
                (session["user_id"],),
            ).fetchone()
            prediction_count = int(row["total"]) if row else 0

            recent_rows = connection.execute(
                """
                SELECT id, mask_file, statistics, pixel_counts, created_at
                FROM predictions
                WHERE user_id = ?
                ORDER BY id DESC
                LIMIT 5
                """,
                (session["user_id"],),
            ).fetchall()

        for row in recent_rows:
            try:
                statistics = json.loads(row["statistics"] or "{}")
                pixel_counts = json.loads(row["pixel_counts"] or "{}")
            except (TypeError, ValueError):
                statistics, pixel_counts = {}, {}

            _, dominant = build_class_rows(statistics, pixel_counts)

            recent_predictions.append(
                {
                    "id": row["id"],
                    "mask_image": row["mask_file"],
                    "dominant_class": dominant["name"],
                    "dominant_percent": dominant["percentage"],
                    "created_display": pretty_timestamp(row["created_at"]),
                }
            )
    except sqlite3.Error:
        logger.exception("Database error while loading the dashboard")
        flash(
            "Some dashboard statistics could not be loaded from the database.",
            "warning",
        )

    return render_template(
        "dashboard.html",
        active_page="dashboard",
        dataset_count=dataset_count,
        prediction_count=prediction_count,
        recent_predictions=recent_predictions,
    )


# ============================================================
# Dataset explorer
# ============================================================

@app.route("/dataset")
@login_required
def dataset():
    query = request.args.get("q", "").strip()[:80]

    all_samples = scan_dataset_samples()

    if query:
        needle = query.lower()
        filtered = [sample for sample in all_samples if needle in sample["id"].lower()]
    else:
        filtered = all_samples

    total = len(filtered)
    total_pages = max(1, math.ceil(total / DATASET_PER_PAGE))

    page = request.args.get("page", 1, type=int) or 1
    page = min(max(page, 1), total_pages)

    start = (page - 1) * DATASET_PER_PAGE
    samples = filtered[start:start + DATASET_PER_PAGE]

    window_start = max(1, page - 2)
    window_end = min(total_pages, page + 2)
    page_numbers = list(range(window_start, window_end + 1))

    return render_template(
        "dataset.html",
        active_page="dataset",
        samples=samples,
        total=total,
        dataset_total=len(all_samples),
        page=page,
        total_pages=total_pages,
        page_numbers=page_numbers,
        per_page=DATASET_PER_PAGE,
        q=query,
    )


@app.route("/dataset-files/<path:filename>")
@login_required
def dataset_files(filename):
    train_dir = TRAIN_DIR.resolve()
    requested_file = (train_dir / filename).resolve()

    if requested_file.parent != train_dir:
        abort(404)

    if not requested_file.is_file():
        abort(404)

    if requested_file.suffix.lower() not in {".jpg", ".jpeg", ".png"}:
        abort(404)

    return send_from_directory(train_dir, filename)


@app.route("/dataset-thumb/<image_id>/<kind>")
@login_required
def dataset_thumb(image_id, kind):
    if kind not in {"sat", "mask"}:
        abort(404)

    if not IMAGE_ID_PATTERN.match(image_id):
        abort(404)

    source_name = f"{image_id}_sat.jpg" if kind == "sat" else f"{image_id}_mask.png"
    source_path = TRAIN_DIR / source_name

    if not source_path.is_file():
        abort(404)

    extension = "jpg" if kind == "sat" else "png"
    cache_path = THUMB_DIR / f"{image_id}_{kind}.{extension}"

    if not cache_path.is_file():
        try:
            with Image.open(source_path) as image:
                image = image.convert("RGB")
                resampling = (
                    Image.Resampling.LANCZOS
                    if kind == "sat"
                    else Image.Resampling.NEAREST
                )
                image.thumbnail((420, 420), resampling)

                temp_path = cache_path.with_name(
                    f"{cache_path.stem}.{uuid.uuid4().hex}.tmp"
                )

                if kind == "sat":
                    image.save(temp_path, format="JPEG", quality=82, optimize=True)
                else:
                    image.save(temp_path, format="PNG", optimize=True)

                os.replace(temp_path, cache_path)
        except Exception:
            logger.exception("Could not create dataset thumbnail for %s", image_id)
            abort(500)

    return send_from_directory(THUMB_DIR, cache_path.name, max_age=86400)


# ============================================================
# Satellite segmentation
# ============================================================

@app.route("/satellite")
@login_required
def satellite():
    return render_template("satellite.html", active_page="satellite")


@app.route("/uploads/<filename>")
@login_required
def uploaded_file(filename):
    return send_from_directory(UPLOAD_DIR, filename)


@app.route("/upload", methods=["GET", "POST"])
@login_required
def upload_image():
    global MODEL

    if request.method == "GET":
        return redirect(url_for("satellite"))

    if "image" not in request.files:
        flash("Please select a satellite image before running segmentation.", "error")
        return redirect(url_for("satellite"))

    file = request.files["image"]

    if not file or file.filename == "":
        flash("Please select a satellite image before running segmentation.", "error")
        return redirect(url_for("satellite"))

    filename = secure_filename(file.filename)

    if "." not in filename:
        flash("The selected file has no valid image extension.", "error")
        return redirect(url_for("satellite"))

    extension = filename.rsplit(".", 1)[1].lower()

    if extension not in ALLOWED_EXTENSIONS:
        flash("Unsupported file type. Please upload a JPG, JPEG or PNG image.", "error")
        return redirect(url_for("satellite"))

    image_id = uuid.uuid4().hex
    saved_filename = f"{image_id}.{extension}"
    saved_path = UPLOAD_DIR / saved_filename

    try:
        file.save(saved_path)

        with Image.open(saved_path) as image:
            image.verify()

        with Image.open(saved_path) as image:
            width, height = image.size
            image_format = (image.format or "").upper()

        if image_format not in {"JPEG", "PNG"}:
            raise ValueError("Unsupported decoded image format")

        if width < 32 or height < 32:
            raise ValueError("Image dimensions are too small")
    except Exception:
        cleanup_files(saved_path)
        flash(
            "The uploaded file is not a valid JPG or PNG image, or it is too small "
            "to process. Please choose another image.",
            "error",
        )
        return redirect(url_for("satellite"))

    if not MODEL_PATH.is_file():
        cleanup_files(saved_path)
        flash(
            "The trained U-Net model file is missing. Place the model at "
            f"models/{MODEL_PATH.name} and try again.",
            "error",
        )
        return redirect(url_for("satellite"))

    mask_filename = f"{image_id}_mask.png"
    overlay_filename = f"{image_id}_overlay.png"
    mask_path = RESULTS_DIR / mask_filename
    overlay_path = RESULTS_DIR / overlay_filename

    try:
        if MODEL is None:
            with MODEL_LOCK:
                if MODEL is None:
                    MODEL = load_trained_model()

        # Keras models are not guaranteed to be thread-safe; serialise inference.
        with MODEL_LOCK:
            result = predict_image(saved_path, model=MODEL)

        mask_written = cv2.imwrite(
            str(mask_path),
            cv2.cvtColor(result["mask"], cv2.COLOR_RGB2BGR),
        )
        overlay_written = cv2.imwrite(
            str(overlay_path),
            cv2.cvtColor(result["overlay"], cv2.COLOR_RGB2BGR),
        )

        if not mask_written or not overlay_written:
            raise OSError("Could not write segmentation output files")

    except FileNotFoundError:
        logger.exception("Trained model file is missing during prediction")
        cleanup_files(saved_path, mask_path, overlay_path)
        flash(
            "The trained U-Net model could not be loaded because the model file "
            "is missing. Please check the models folder.",
            "error",
        )
        return redirect(url_for("satellite"))
    except Exception:
        logger.exception("Segmentation failed for %s", saved_filename)
        cleanup_files(saved_path, mask_path, overlay_path)
        flash(
            "Segmentation could not be completed for this image. The file may be "
            "damaged or unsupported. Please try a different satellite image.",
            "error",
        )
        return redirect(url_for("satellite"))

    statistics = result["statistics"]
    pixel_counts = result.get("class_counts", {})
    total_pixels = int(result.get("total_pixels", 0))

    try:
        with database() as connection:
            cursor = connection.execute(
                """
                INSERT INTO predictions
                    (user_id, original_file, mask_file, overlay_file,
                     statistics, pixel_counts)
                VALUES (?, ?, ?, ?, ?, ?)
                """,
                (
                    session["user_id"],
                    saved_filename,
                    f"results/{mask_filename}",
                    f"results/{overlay_filename}",
                    json.dumps(statistics),
                    json.dumps(pixel_counts),
                ),
            )
            prediction_id = cursor.lastrowid

        session["last_prediction_id"] = prediction_id
        return redirect(url_for("results", prediction_id=prediction_id))

    except sqlite3.Error:
        logger.exception("Could not save prediction history")
        flash(
            "Segmentation finished, but the result could not be saved to your "
            "history because the database is unavailable.",
            "warning",
        )

        class_rows, dominant = build_class_rows(statistics, pixel_counts)

        return render_template(
            "results.html",
            active_page="results",
            prediction=None,
            original_image=saved_filename,
            mask_image=f"results/{mask_filename}",
            overlay_image=f"results/{overlay_filename}",
            class_rows=class_rows,
            dominant_class=dominant,
            total_pixels=total_pixels,
        )


# ============================================================
# Results
# ============================================================

@app.route("/results")
@login_required
def latest_results():
    prediction_id = session.get("last_prediction_id")

    if not prediction_id:
        flash("No saved analysis yet. Upload an image to create one.", "info")
        return redirect(url_for("dashboard"))

    return redirect(url_for("results", prediction_id=prediction_id))


@app.route("/results/<int:prediction_id>")
@login_required
def results(prediction_id):
    try:
        with database() as connection:
            row = connection.execute(
                """
                SELECT id, original_file, mask_file, overlay_file,
                       statistics, pixel_counts, created_at
                FROM predictions
                WHERE id = ? AND user_id = ?
                """,
                (prediction_id, session["user_id"]),
            ).fetchone()
    except sqlite3.Error:
        logger.exception("Database error while loading prediction %s", prediction_id)
        flash("This result could not be loaded from the database.", "error")
        return redirect(url_for("dashboard"))

    if row is None:
        abort(404)

    try:
        statistics = json.loads(row["statistics"] or "{}")
        pixel_counts = json.loads(row["pixel_counts"] or "{}")
    except (TypeError, ValueError):
        statistics, pixel_counts = {}, {}

    class_rows, dominant = build_class_rows(statistics, pixel_counts)
    total_pixels = sum(row["pixels"] for row in class_rows)

    return render_template(
        "results.html",
        active_page="results",
        prediction={
            "id": row["id"],
            "created_display": pretty_timestamp(row["created_at"]),
        },
        original_image=row["original_file"],
        mask_image=row["mask_file"],
        overlay_image=row["overlay_file"],
        class_rows=class_rows,
        dominant_class=dominant,
        total_pixels=total_pixels,
    )


# ============================================================
# Error pages
# ============================================================

@app.errorhandler(400)
def bad_request(error):
    return (
        render_template(
            "error.html",
            code=400,
            title="Bad request",
            message=getattr(
                error,
                "description",
                "The request could not be processed. Please try again.",
            ),
        ),
        400,
    )


@app.errorhandler(404)
def not_found(error):
    return (
        render_template(
            "error.html",
            code=404,
            title="Page not found",
            message=(
                "The page or file you requested does not exist. It may have been "
                "moved, or the dataset image could be missing."
            ),
        ),
        404,
    )


@app.errorhandler(413)
def payload_too_large(error):
    return (
        render_template(
            "error.html",
            code=413,
            title="Image too large",
            message=(
                "The uploaded image is larger than the 10 MB limit. "
                "Please choose a smaller JPG or PNG file."
            ),
        ),
        413,
    )


@app.errorhandler(500)
def internal_error(error):
    logger.error("Unhandled server error: %s", error, exc_info=True)
    return (
        render_template(
            "error.html",
            code=500,
            title="Something went wrong",
            message=(
                "The server could not complete this request. Please try again. "
                "If the problem persists, check the server log for details."
            ),
        ),
        500,
    )


if __name__ == "__main__":
    port = int(os.environ.get("PORT", "5000"))
    debug = os.environ.get("FLASK_DEBUG", "1") == "1"
    app.run(host="127.0.0.1", port=port, debug=debug)
