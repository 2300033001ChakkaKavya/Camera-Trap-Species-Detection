
import csv
import io
import json
import logging
import queue
import re
import subprocess
import sys
import threading
import time

from collections import Counter
from datetime import date, datetime
from html import escape
from io import BytesIO
from pathlib import Path

from flask import (
    Flask,
    render_template,
    request,
    redirect,
    url_for,
    flash,
    send_from_directory,
    make_response,
    jsonify,
    send_file,
)
from flask_sqlalchemy import SQLAlchemy
from reportlab.lib import colors
from reportlab.lib.enums import TA_CENTER
from reportlab.lib.pagesizes import A4, landscape
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.lib.units import mm
from reportlab.platypus import (
    SimpleDocTemplate,
    Paragraph,
    Spacer,
    Table,
    TableStyle,
)
from sqlalchemy.exc import SQLAlchemyError
from werkzeug.utils import secure_filename


# --------------------------------------------------
# PROJECT CONFIGURATION
# --------------------------------------------------

PROJECT_DIR = Path(__file__).resolve().parent
DATABASE_DIR = PROJECT_DIR / "database"
UPLOAD_DIR = PROJECT_DIR / "uploads"
OUTPUT_ROOT = PROJECT_DIR / "output" / "dashboard_sessions"

for folder in (DATABASE_DIR, UPLOAD_DIR, OUTPUT_ROOT):
    folder.mkdir(parents=True, exist_ok=True)

app = Flask(__name__)
app.secret_key = "change-this-local-development-key"

app.config["SQLALCHEMY_DATABASE_URI"] = (
    "sqlite:///" + (DATABASE_DIR / "wildlife.db").as_posix()
)
app.config["SQLALCHEMY_TRACK_MODIFICATIONS"] = False
app.config["MAX_CONTENT_LENGTH"] = 1024 * 1024 * 1024

db = SQLAlchemy(app)

logging.basicConfig(level=logging.INFO)

ALLOWED_EXTENSIONS = {
    ".jpg",
    ".jpeg",
    ".png",
    ".bmp",
    ".tif",
    ".tiff",
}

PIPELINE_SCRIPT = PROJECT_DIR / "scripts" / "run_full_pipeline.py"

# Maximum time allowed for one pipeline run: six hours.
PIPELINE_TIMEOUT_SECONDS = 6 * 60 * 60

# Rare-species alert configuration.
RARE_SPECIES_FILE = PROJECT_DIR / "rare_species_watchlist.json"
DEFAULT_RARE_SPECIES = ["badger", "fox"]


# --------------------------------------------------
# DATABASE MODELS
# --------------------------------------------------

class MonitoringSession(db.Model):
    id = db.Column(db.Integer, primary_key=True)
    name = db.Column(db.String(120), nullable=False)
    session_date = db.Column(db.Date, nullable=False)
    status = db.Column(db.String(30), default="Created")
    image_count = db.Column(db.Integer, default=0)
    animal_count = db.Column(db.Integer, default=0)
    created_at = db.Column(
        db.DateTime,
        default=datetime.utcnow,
    )


class Detection(db.Model):
    id = db.Column(db.Integer, primary_key=True)

    session_id = db.Column(
        db.Integer,
        db.ForeignKey("monitoring_session.id"),
        nullable=False,
    )

    image_name = db.Column(db.String(255), nullable=False)
    annotated_path = db.Column(db.String(500))
    species = db.Column(db.String(100))
    confidence = db.Column(db.Float)
    detector_confidence = db.Column(db.Float)

    x1 = db.Column(db.Integer)
    y1 = db.Column(db.Integer)
    x2 = db.Column(db.Integer)
    y2 = db.Column(db.Integer)

    monitoring_session = db.relationship(
        "MonitoringSession",
        backref=db.backref("detections", lazy=True),
    )


# --------------------------------------------------
# IMAGE UPLOAD HELPERS
# --------------------------------------------------

def allowed_image(filename):
    return Path(filename).suffix.lower() in ALLOWED_EXTENSIONS


def safe_relative_path(filename):
    """Validate and preserve a folder-upload relative path."""
    if not filename:
        return None

    normalized = filename.replace("\\\\", "/")

    if normalized.startswith("/") or (
        len(normalized) >= 2 and normalized[1] == ":"
    ):
        return None

    parts = normalized.split("/")

    if any(part in ("", ".", "..") for part in parts):
        return None

    safe_parts = [secure_filename(part) for part in parts]

    if any(not part for part in safe_parts):
        return None

    relative_path = Path(*safe_parts)

    if not allowed_image(relative_path.name):
        return None

    return relative_path


def unique_destination(folder, relative_path, used_paths):
    """Avoid overwriting files with duplicate names."""
    relative_path = Path(relative_path)
    parent = relative_path.parent
    stem = relative_path.stem
    suffix = relative_path.suffix

    candidate = relative_path
    counter = 1

    while (
        candidate.as_posix().lower() in used_paths
        or (folder / candidate).exists()
    ):
        candidate = parent / f"{stem}_{counter}{suffix}"
        counter += 1

    used_paths.add(candidate.as_posix().lower())
    return folder / candidate


def find_saved_images(folder):
    return sorted(
        path
        for path in folder.rglob("*")
        if path.is_file() and allowed_image(path.name)
    )


def safe_result_path(result_folder, value):
    """Allow only result paths inside the session output folder."""
    if not value:
        return None

    path = Path(value)

    if not path.is_absolute():
        path = result_folder / path

    try:
        path = path.resolve()
        root = result_folder.resolve()

        if path == root or root not in path.parents:
            app.logger.warning(
                "Rejected path outside session output: %s", path
            )
            return None

        return path

    except (OSError, ValueError):
        return None


def load_json(path):
    try:
        with path.open("r", encoding="utf-8") as file:
            return json.load(file)

    except (OSError, json.JSONDecodeError):
        app.logger.exception("Could not read JSON file: %s", path)
        return None


def parse_coordinate(value):
    """Convert a numeric bounding-box coordinate to an integer."""
    if value is None:
        return None

    try:
        return int(round(float(value)))

    except (TypeError, ValueError, OverflowError):
        return None


# --------------------------------------------------
# LIVE PROGRESS HELPERS
# --------------------------------------------------

def write_progress(result_folder, data):
    """Write progress atomically so the browser can read it safely."""
    result_folder.mkdir(parents=True, exist_ok=True)

    progress_path = result_folder / "progress.json"
    temp_path = result_folder / "progress.tmp"

    temp_path.write_text(
        json.dumps(data, indent=2),
        encoding="utf-8",
    )

    temp_path.replace(progress_path)


def update_progress_from_line(line, progress, result_folder):
    """
    Read progress messages printed by the existing pipeline.
    Expected pipeline format: [30/75]
    """
    match = re.search(r"\[(\d+)/(\d+)\]", line)

    if not match:
        return

    current = int(match.group(1))
    total = int(match.group(2))

    progress.update({
        "status": "Processing",
        "current": current,
        "total": total,
        "percent": (
            min(99, int(current * 100 / total))
            if total > 0 else 0
        ),
        "message": f"Processing image {current} of {total}",
    })

    write_progress(result_folder, progress)


# --------------------------------------------------
# IMPORT PIPELINE DETECTIONS INTO DATABASE
# --------------------------------------------------

def import_session_detections(session_id, result_folder, summary):
    """Read image result JSON files and store animal detections."""
    saved_detection_count = 0

    for image_result in summary.get("image_results", []):
        if image_result.get("status") != "success":
            continue

        json_value = image_result.get("results_json")

        if not json_value:
            continue

        json_path = safe_result_path(result_folder, json_value)

        if json_path is None or not json_path.is_file():
            app.logger.warning(
                "Result JSON not found: %s", json_value
            )
            continue

        image_data = load_json(json_path)

        if not isinstance(image_data, dict):
            continue

        annotated_value = image_result.get("annotated_image", "")
        annotated_path = ""

        if annotated_value:
            resolved_annotated = safe_result_path(
                result_folder,
                annotated_value,
            )

            if (
                resolved_annotated is not None
                and resolved_annotated.is_file()
            ):
                try:
                    annotated_path = str(
                        resolved_annotated.relative_to(
                            result_folder.resolve()
                        )
                    )

                except ValueError:
                    annotated_path = ""

        image_value = image_result.get("image", "unknown.jpg")
        image_name = Path(
            str(image_value).replace("\\\\", "/")
        ).name or "unknown.jpg"

        for item in image_data.get("detections", []):
            # Preserve the existing MegaDetector animal class convention.
            if item.get("detector_class_id") != 0:
                continue

            box = item.get(
                "bounding_box_xyxy",
                [None, None, None, None],
            )

            if not isinstance(box, list) or len(box) != 4:
                box = [None, None, None, None]

            detection = Detection(
                session_id=session_id,
                image_name=image_name,
                annotated_path=annotated_path,
                species=item.get("species") or "Unclassified",
                confidence=item.get("species_confidence"),
                detector_confidence=item.get("detector_confidence"),
                x1=parse_coordinate(box[0]),
                y1=parse_coordinate(box[1]),
                x2=parse_coordinate(box[2]),
                y2=parse_coordinate(box[3]),
            )

            db.session.add(detection)
            saved_detection_count += 1

    return saved_detection_count


# --------------------------------------------------
# BACKGROUND PIPELINE PROCESSING
# --------------------------------------------------

def process_session_in_background(
    session_id,
    session_folder,
    result_folder,
    total_images,
):
    """Run the pipeline without blocking the upload request."""
    with app.app_context():
        progress = {
            "session_id": session_id,
            "status": "Starting",
            "current": 0,
            "total": total_images,
            "percent": 0,
            "message": "Preparing the AI models...",
            "error": None,
        }

        process = None

        try:
            write_progress(result_folder, progress)

            command = [
                sys.executable,
                str(PIPELINE_SCRIPT),
                str(session_folder),
                "--limit",
                "0",
                "--output-dir",
                str(result_folder),
            ]

            stdout_path = result_folder / "pipeline_stdout.log"
            stderr_path = result_folder / "pipeline_stderr.log"

            progress.update({
                "status": "Processing",
                "message": "Loading models and preparing images...",
            })

            write_progress(result_folder, progress)

            output_queue = queue.Queue()

            with (
                stdout_path.open("w", encoding="utf-8") as stdout_file,
                stderr_path.open("w", encoding="utf-8") as stderr_file,
            ):
                process = subprocess.Popen(
                    command,
                    cwd=str(PROJECT_DIR),
                    stdout=subprocess.PIPE,
                    stderr=subprocess.PIPE,
                    text=True,
                    encoding="utf-8",
                    errors="replace",
                    bufsize=1,
                )

                def read_stream(stream, label):
                    try:
                        for line in iter(stream.readline, ""):
                            output_queue.put((label, line))
                    finally:
                        stream.close()
                        output_queue.put((label, None))

                stdout_thread = threading.Thread(
                    target=read_stream,
                    args=(process.stdout, "stdout"),
                    daemon=True,
                )

                stderr_thread = threading.Thread(
                    target=read_stream,
                    args=(process.stderr, "stderr"),
                    daemon=True,
                )

                stdout_thread.start()
                stderr_thread.start()

                finished_streams = set()
                start_time = time.monotonic()
                timed_out = False

                while len(finished_streams) < 2:
                    if (
                        time.monotonic() - start_time
                        > PIPELINE_TIMEOUT_SECONDS
                    ):
                        timed_out = True
                        process.kill()
                        break

                    try:
                        label, line = output_queue.get(timeout=1)

                    except queue.Empty:
                        continue

                    if line is None:
                        finished_streams.add(label)
                        continue

                    if label == "stdout":
                        stdout_file.write(line)
                        stdout_file.flush()
                    else:
                        stderr_file.write(line)
                        stderr_file.flush()

                    if label == "stdout":
                        update_progress_from_line(
                            line,
                            progress,
                            result_folder,
                        )

                        if "Images selected:" in line:
                            match_total = re.search(
                                r"Images selected:\s*(\d+)",
                                line,
                            )

                            if match_total:
                                actual_total = int(match_total.group(1))
                                progress["total"] = actual_total
                                progress["message"] = (
                                    f"Found {actual_total} images. "
                                    "Starting analysis..."
                                )
                                write_progress(result_folder, progress)

                if timed_out:
                    process.kill()

                return_code = process.wait()

                stdout_thread.join(timeout=10)
                stderr_thread.join(timeout=10)

            if timed_out:
                raise TimeoutError(
                    "Processing exceeded the six-hour time limit."
                )

            summary_path = result_folder / "batch_summary.json"

            if not summary_path.is_file():
                raise RuntimeError(
                    "The pipeline did not create batch_summary.json. "
                    "Check pipeline_stdout.log and pipeline_stderr.log."
                )

            summary = load_json(summary_path)

            if not isinstance(summary, dict):
                raise RuntimeError(
                    "The pipeline summary contains invalid JSON."
                )

            session = db.session.get(MonitoringSession, session_id)

            if session is None:
                return

            session.image_count = int(
                summary.get("images_succeeded", 0) or 0
            )

            session.animal_count = import_session_detections(
                session_id,
                result_folder,
                summary,
            )

            if return_code == 0:
                session.status = "Completed"
            else:
                session.status = "Completed with errors"

            db.session.commit()

            total = int(
                summary.get("images_selected", total_images)
                or total_images
            )

            succeeded = int(
                summary.get("images_succeeded", 0) or 0
            )

            failed = int(
                summary.get("images_failed", 0) or 0
            )

            progress.update({
                "status": session.status,
                "current": total,
                "total": total,
                "percent": 100,
                "message": (
                    f"Finished! {succeeded} images processed, "
                    f"{failed} failed, and "
                    f"{session.animal_count} animal detections saved."
                ),
                "error": None,
            })

            write_progress(result_folder, progress)

        except Exception as error:
            if process is not None and process.poll() is None:
                process.kill()
                process.wait()

            db.session.rollback()

            app.logger.exception(
                "Background processing failed for session %s",
                session_id,
            )

            session = db.session.get(MonitoringSession, session_id)

            if session:
                session.status = (
                    "Timed out"
                    if isinstance(error, TimeoutError)
                    else "Failed"
                )
                db.session.commit()

            progress.update({
                "status": (
                    "Timed out"
                    if isinstance(error, TimeoutError)
                    else "Failed"
                ),
                "message": (
                    "Processing stopped. Check the saved pipeline logs."
                ),
                "error": str(error),
            })

            write_progress(result_folder, progress)

        finally:
            db.session.remove()


# --------------------------------------------------
# DASHBOARD
# --------------------------------------------------


# --------------------------------------------------
# DASHBOARD WITH SPECIES TREND ANALYSIS
# --------------------------------------------------

@app.route("/")
def dashboard():
    search_query = request.args.get("q", "").strip()
    start_date = request.args.get("start_date", "").strip()
    end_date = request.args.get("end_date", "").strip()
    selected_species = request.args.get("species", "").strip()

    start_date_value = None
    end_date_value = None

    if start_date:
        try:
            start_date_value = datetime.strptime(
                start_date, "%Y-%m-%d"
            ).date()
        except ValueError:
            start_date = ""
            flash("Please enter a valid start date.", "error")

    if end_date:
        try:
            end_date_value = datetime.strptime(
                end_date, "%Y-%m-%d"
            ).date()
        except ValueError:
            end_date = ""
            flash("Please enter a valid end date.", "error")

    if (
        start_date_value
        and end_date_value
        and start_date_value > end_date_value
    ):
        flash(
            "Start date must be on or before end date.",
            "error",
        )
        start_date = ""
        end_date = ""
        start_date_value = None
        end_date_value = None

    # Apply dashboard search and filters.
    sessions_query = MonitoringSession.query

    if search_query:
        sessions_query = sessions_query.filter(
            MonitoringSession.name.ilike(
                f"%{search_query}%"
            )
        )

    if start_date_value:
        sessions_query = sessions_query.filter(
            MonitoringSession.session_date >= start_date_value
        )

    if end_date_value:
        sessions_query = sessions_query.filter(
            MonitoringSession.session_date <= end_date_value
        )

    if selected_species:
        matching_session_ids = (
            db.session.query(Detection.session_id)
            .filter(
                Detection.species == selected_species
            )
            .distinct()
        )

        sessions_query = sessions_query.filter(
            MonitoringSession.id.in_(matching_session_ids)
        )

    sessions = sessions_query.order_by(
        MonitoringSession.session_date.desc(),
        MonitoringSession.id.desc(),
    ).all()

    # Available species for the dashboard filter.
    species_options = [
        row[0]
        for row in (
            db.session.query(Detection.species)
            .filter(
                Detection.species.isnot(None),
                Detection.species != "",
            )
            .distinct()
            .order_by(Detection.species.asc())
            .all()
        )
    ]

    # Overall species distribution.
    species_rows = (
        db.session.query(
            Detection.species,
            db.func.count(Detection.id).label(
                "detection_count"
            ),
        )
        .group_by(Detection.species)
        .order_by(
            db.func.count(Detection.id).desc()
        )
        .all()
    )

    species_labels = [
        species or "Unclassified"
        for species, count in species_rows
    ]

    species_counts = [
        int(count)
        for species, count in species_rows
    ]

    unique_species = len({
        species
        for species in species_labels
        if species.lower() != "unclassified"
    })

    # Dashboard summary cards.
    all_sessions_count = MonitoringSession.query.count()

    completed_sessions = MonitoringSession.query.filter(
        MonitoringSession.status.in_(
            ("Completed", "Completed with errors")
        )
    ).count()

    total_images = db.session.query(
        db.func.coalesce(
            db.func.sum(MonitoringSession.image_count), 0
        )
    ).scalar() or 0

    total_animals = db.session.query(
        db.func.coalesce(
            db.func.sum(MonitoringSession.animal_count), 0
        )
    ).scalar() or 0

    # --------------------------------------------------
    # SPECIES TREND ANALYSIS
    # --------------------------------------------------

    # Use completed sessions with saved results.
    trend_sessions = (
        MonitoringSession.query
        .filter(
            MonitoringSession.status.in_(
                ("Completed", "Completed with errors")
            )
        )
        .order_by(
            MonitoringSession.session_date.asc(),
            MonitoringSession.id.asc(),
        )
        .all()
    )

    # Find the five most frequently detected classified species.
    top_species_rows = (
        db.session.query(
            Detection.species,
            db.func.count(Detection.id).label("total"),
        )
        .join(
            MonitoringSession,
            Detection.session_id == MonitoringSession.id,
        )
        .filter(
            Detection.species.isnot(None),
            Detection.species != "",
            Detection.species != "Unclassified",
            MonitoringSession.status.in_(
                ("Completed", "Completed with errors")
            ),
        )
        .group_by(Detection.species)
        .order_by(
            db.func.count(Detection.id).desc()
        )
        .limit(5)
        .all()
    )

    trend_species = [
        row[0] for row in top_species_rows
    ]

    # Count detections for each species in each session.
    trend_count_rows = []

    if trend_species and trend_sessions:
        trend_count_rows = (
            db.session.query(
                Detection.session_id,
                Detection.species,
                db.func.count(Detection.id),
            )
            .join(
                MonitoringSession,
                Detection.session_id == MonitoringSession.id,
            )
            .filter(
                Detection.species.in_(trend_species),
                MonitoringSession.status.in_(
                    ("Completed", "Completed with errors")
                ),
            )
            .group_by(
                Detection.session_id,
                Detection.species,
            )
            .all()
        )

    trend_count_map = {
        (session_id, species): int(count)
        for session_id, species, count in trend_count_rows
    }

    # Keep chart labels readable.
    trend_labels = [
        (
            f"{session.name} "
            f"({session.session_date.strftime('%d %b %Y')})"
        )
        for session in trend_sessions
    ]

    # Chart.js line-chart datasets.
    trend_datasets = [
        {
            "label": species,
            "data": [
                trend_count_map.get(
                    (session.id, species), 0
                )
                for session in trend_sessions
            ],
        }
        for species in trend_species
    ]

    # Summary of total detections in each session.
    trend_session_totals = [
        {
            "name": session.name,
            "date": session.session_date.strftime("%d %b %Y"),
            "animal_count": int(session.animal_count or 0),
            "image_count": int(session.image_count or 0),
            "species_count": len({
                detection.species
                for detection in session.detections
                if detection.species
                and detection.species.strip()
                and detection.species.lower() != "unclassified"
            }),
        }
        for session in trend_sessions
    ]

    # Recent detections.
    recent_detections = (
        Detection.query
        .order_by(Detection.id.desc())
        .limit(8)
        .all()
    )

    recent_detection_items = []

    for detection in recent_detections:
        monitoring_session = detection.monitoring_session

        recent_detection_items.append({
            "species": detection.species or "Unclassified",
            "image_name": detection.image_name,
            "confidence": detection.confidence,
            "session_id": detection.session_id,
            "session_name": (
                monitoring_session.name
                if monitoring_session
                else "Unknown session"
            ),
            "session_date": (
                monitoring_session.session_date
                if monitoring_session
                else None
            ),
        })

    # Render dashboard with the existing data and new trend data.
    return render_template(
        "dashboard.html",
        sessions=sessions,
        total_sessions=all_sessions_count,
        completed_sessions=completed_sessions,
        total_images=total_images,
        total_animals=total_animals,
        species_labels=species_labels,
        species_counts=species_counts,
        unique_species=unique_species,
        recent_detections=recent_detection_items,
        today=date.today(),
        search_query=search_query,
        start_date=start_date,
        end_date=end_date,
        selected_species=selected_species,
        species_options=species_options,
        filtered_session_count=len(sessions),

        # New trend-analysis data.
        trend_labels=trend_labels,
        trend_datasets=trend_datasets,
        trend_species=trend_species,
        trend_session_totals=trend_session_totals,
    )


# --------------------------------------------------
# FOLDER UPLOAD AND NEW MONITORING SESSION
# --------------------------------------------------

@app.route("/upload", methods=["GET", "POST"])
def upload():
    if request.method == "GET":
        return render_template("upload.html")

    name = request.form.get("session_name", "").strip()
    date_text = request.form.get("session_date", "").strip()
    files = request.files.getlist("images")

    if not name or not date_text:
        flash("Enter a session name and monitoring date.", "error")
        return redirect(url_for("upload"))

    if len(name) > 120:
        flash("Session name must not exceed 120 characters.", "error")
        return redirect(url_for("upload"))

    try:
        session_date = datetime.strptime(
            date_text, "%Y-%m-%d"
        ).date()

    except ValueError:
        flash("Please enter a valid monitoring date.", "error")
        return redirect(url_for("upload"))

    valid_uploads = []

    for uploaded_file in files:
        if not uploaded_file.filename:
            continue

        relative_path = safe_relative_path(uploaded_file.filename)

        if relative_path is not None:
            valid_uploads.append((uploaded_file, relative_path))

    if not valid_uploads:
        flash(
            "Select a folder containing supported images: "
            "JPG, JPEG, PNG, BMP, TIF or TIFF.",
            "error",
        )
        return redirect(url_for("upload"))

    if not PIPELINE_SCRIPT.is_file():
        flash(
            "Pipeline script not found. Check scripts/run_full_pipeline.py.",
            "error",
        )
        return redirect(url_for("upload"))

    session = MonitoringSession(
        name=name,
        session_date=session_date,
        status="Processing",
        image_count=0,
        animal_count=0,
    )

    try:
        db.session.add(session)
        db.session.commit()

    except SQLAlchemyError:
        db.session.rollback()
        app.logger.exception("Could not create monitoring session")
        flash("Could not create the monitoring session.", "error")
        return redirect(url_for("upload"))

    session_id = session.id
    session_folder = UPLOAD_DIR / f"session_{session_id}"
    result_folder = OUTPUT_ROOT / f"session_{session_id}"

    try:
        session_folder.mkdir(parents=True, exist_ok=True)
        result_folder.mkdir(parents=True, exist_ok=True)

        used_paths = set()

        for uploaded_file, relative_path in valid_uploads:
            destination = unique_destination(
                session_folder,
                relative_path,
                used_paths,
            )

            destination.parent.mkdir(
                parents=True,
                exist_ok=True,
            )

            uploaded_file.save(destination)

        saved_images = find_saved_images(session_folder)

        if not saved_images:
            session.status = "Failed"
            db.session.commit()
            flash("No valid images were saved.", "error")
            return redirect(url_for("dashboard"))

        app.logger.info(
            "Session %s: saved %s images",
            session_id,
            len(saved_images),
        )

        write_progress(result_folder, {
            "session_id": session_id,
            "status": "Queued",
            "current": 0,
            "total": len(saved_images),
            "percent": 0,
            "message": (
                f"Uploaded {len(saved_images)} images. "
                "Preparing processing..."
            ),
            "error": None,
        })

        worker = threading.Thread(
            target=process_session_in_background,
            args=(
                session_id,
                session_folder,
                result_folder,
                len(saved_images),
            ),
            daemon=True,
        )

        worker.start()

        return redirect(
            url_for("processing_status", session_id=session_id)
        )

    except Exception:
        db.session.rollback()

        app.logger.exception(
            "Could not start processing for session %s",
            session_id,
        )

        session = db.session.get(MonitoringSession, session_id)

        if session:
            session.status = "Failed"
            db.session.commit()

        flash(
            "Could not start processing. Check the VS Code terminal.",
            "error",
        )

        return redirect(url_for("dashboard"))


# --------------------------------------------------
# PROCESSING PROGRESS PAGE AND API
# --------------------------------------------------

@app.route("/session/<int:session_id>/processing")
def processing_status(session_id):
    session = db.get_or_404(
        MonitoringSession,
        session_id,
    )

    return render_template(
        "processing.html",
        session=session,
    )


@app.route("/session/<int:session_id>/progress")
def session_progress(session_id):
    session = db.get_or_404(
        MonitoringSession,
        session_id,
    )

    result_folder = OUTPUT_ROOT / f"session_{session.id}"
    progress_path = result_folder / "progress.json"

    progress = (
        load_json(progress_path)
        if progress_path.is_file()
        else None
    )

    if not isinstance(progress, dict):
        progress = {
            "session_id": session.id,
            "status": session.status,
            "current": 0,
            "total": 0,
            "percent": 0,
            "message": "Waiting for processing to start...",
            "error": None,
        }

    response = jsonify(progress)
    response.headers["Cache-Control"] = "no-store"

    return response


# --------------------------------------------------
# SESSION RESULTS
# --------------------------------------------------

@app.route("/session/<int:session_id>")
def session_results(session_id):
    session = db.get_or_404(
        MonitoringSession,
        session_id,
    )

    detections = (
        Detection.query
        .filter_by(session_id=session.id)
        .order_by(Detection.id.desc())
        .all()
    )

    return render_template(
        "session_results.html",
        session=session,
        detections=detections,
    )


# --------------------------------------------------
# SERVE ANNOTATED SESSION IMAGES
# --------------------------------------------------

@app.route("/session-image/<int:session_id>/<path:filename>")
def session_image(session_id, filename):
    session = db.get_or_404(
        MonitoringSession,
        session_id,
    )

    folder = (
        OUTPUT_ROOT / f"session_{session.id}"
    ).resolve()

    safe_path = (folder / filename).resolve()

    if (
        safe_path == folder
        or folder not in safe_path.parents
        or not safe_path.is_file()
    ):
        return "Image not found", 404

    return send_from_directory(folder, filename)


# --------------------------------------------------
# RARE-SPECIES ALERTS
# --------------------------------------------------

def load_rare_species_watchlist():
    """Load the saved species watchlist."""
    if not RARE_SPECIES_FILE.is_file():
        return DEFAULT_RARE_SPECIES.copy()

    try:
        with RARE_SPECIES_FILE.open("r", encoding="utf-8") as file:
            saved_species = json.load(file)

        if not isinstance(saved_species, list):
            return DEFAULT_RARE_SPECIES.copy()

        return sorted({
            species.strip().lower()
            for species in saved_species
            if isinstance(species, str) and species.strip()
        })

    except (OSError, json.JSONDecodeError):
        app.logger.exception(
            "Could not load rare-species watchlist."
        )
        return DEFAULT_RARE_SPECIES.copy()


def save_rare_species_watchlist(species_list):
    """Save the selected species watchlist."""
    cleaned_species = sorted({
        species.strip().lower()
        for species in species_list
        if isinstance(species, str) and species.strip()
    })

    temporary_file = RARE_SPECIES_FILE.with_suffix(".tmp")

    temporary_file.write_text(
        json.dumps(cleaned_species, indent=2),
        encoding="utf-8",
    )

    temporary_file.replace(RARE_SPECIES_FILE)


@app.route("/rare-species-alerts", methods=["GET", "POST"])
def rare_species_alerts():
    """Show saved detections matching the species watchlist."""

    species_rows = (
        db.session.query(Detection.species)
        .filter(
            Detection.species.isnot(None),
            Detection.species != "",
            Detection.species != "Unclassified",
        )
        .distinct()
        .order_by(Detection.species.asc())
        .all()
    )

    species_options = sorted({
        row[0].strip()
        for row in species_rows
        if row[0] and row[0].strip()
    }, key=str.lower)

    valid_species = {
        species.lower(): species.lower()
        for species in species_options
    }

    if request.method == "POST":
        selected_species = request.form.getlist("watch_species")

        # Accept only species already present in saved detections.
        cleaned_species = sorted({
            valid_species[value.strip().lower()]
            for value in selected_species
            if value.strip().lower() in valid_species
        })

        try:
            save_rare_species_watchlist(cleaned_species)

            flash(
                "Species watchlist saved successfully.",
                "success",
            )

        except OSError:
            app.logger.exception(
                "Could not save the species watchlist."
            )

            flash(
                "Could not save the watchlist. Check folder permissions.",
                "error",
            )

        return redirect(url_for("rare_species_alerts"))

    watchlist = load_rare_species_watchlist()
    watched_species = set(watchlist)

    detections = (
        Detection.query
        .order_by(Detection.id.desc())
        .all()
    )

    alerts = []

    for detection in detections:
        species = (detection.species or "").strip()

        if species.lower() not in watched_species:
            continue

        session = detection.monitoring_session

        alerts.append({
            "id": detection.id,
            "species": species,
            "image_name": detection.image_name,
            "confidence": detection.confidence,
            "session_id": detection.session_id,
            "session_name": (
                session.name if session else "Unknown session"
            ),
            "session_date": (
                session.session_date if session else None
            ),
            "annotated_path": detection.annotated_path,
        })

    alert_counts = dict(
        Counter(alert["species"] for alert in alerts)
    )

    return render_template(
        "rare_species_alerts.html",
        alerts=alerts,
        watchlist=watchlist,
        species_options=species_options,
        alert_counts=alert_counts,
        total_alerts=len(alerts),
    )


# --------------------------------------------------
# EXPORT MONITORING SESSIONS TO CSV
# --------------------------------------------------

@app.route("/export/sessions.csv")
def export_sessions():
    sessions = MonitoringSession.query.order_by(
        MonitoringSession.session_date.desc(),
        MonitoringSession.id.desc(),
    ).all()

    output = io.StringIO()
    writer = csv.writer(output)

    writer.writerow([
        "Session ID",
        "Session Name",
        "Monitoring Date",
        "Status",
        "Images Processed",
        "Animal Detections",
    ])

    for session in sessions:
        writer.writerow([
            session.id,
            session.name,
            session.session_date.isoformat(),
            session.status,
            session.image_count,
            session.animal_count,
        ])

    response = make_response(output.getvalue())

    response.headers["Content-Type"] = "text/csv; charset=utf-8"
    response.headers["Content-Disposition"] = (
        "attachment; filename=wildlife_monitoring_sessions.csv"
    )

    return response


# --------------------------------------------------
# PDF SESSION REPORT
# --------------------------------------------------

@app.route("/session/<int:session_id>/download-pdf")
def download_session_pdf(session_id):
    session = db.get_or_404(
        MonitoringSession,
        session_id,
    )

    detections = (
        Detection.query
        .filter_by(session_id=session.id)
        .order_by(Detection.id.asc())
        .all()
    )

    buffer = BytesIO()

    document = SimpleDocTemplate(
        buffer,
        pagesize=landscape(A4),
        rightMargin=15 * mm,
        leftMargin=15 * mm,
        topMargin=15 * mm,
        bottomMargin=15 * mm,
    )

    styles = getSampleStyleSheet()

    title_style = ParagraphStyle(
        "ReportTitle",
        parent=styles["Title"],
        alignment=TA_CENTER,
        textColor=colors.HexColor("#245c42"),
        fontSize=20,
        spaceAfter=16,
    )

    story = []

    story.append(
        Paragraph("Wildlife Monitoring Report", title_style)
    )

    session_name = escape(str(session.name or "Unnamed Session"))

    session_date = (
        session.session_date.strftime("%d %b %Y")
        if session.session_date
        else "Not available"
    )

    story.append(
        Paragraph(
            f"<b>Session:</b> {session_name}",
            styles["Normal"],
        )
    )

    story.append(
        Paragraph(
            f"<b>Monitoring Date:</b> {session_date}",
            styles["Normal"],
        )
    )

    story.append(
        Paragraph(
            f"<b>Status:</b> {escape(str(session.status or 'Unknown'))}",
            styles["Normal"],
        )
    )

    story.append(Spacer(1, 12))

    story.append(
        Paragraph("Session Summary", styles["Heading2"])
    )

    summary_data = [
        ["Metric", "Value"],
        ["Total Images Processed", str(session.image_count or 0)],
        ["Animal Detections", str(session.animal_count or 0)],
        ["Detection Records", str(len(detections))],
    ]

    summary_table = Table(
        summary_data,
        colWidths=[65 * mm, 45 * mm],
    )

    summary_table.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, 0),
         colors.HexColor("#245c42")),
        ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
        ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
        ("GRID", (0, 0), (-1, -1), 0.5, colors.lightgrey),
        ("PADDING", (0, 0), (-1, -1), 7),
        ("VALIGN", (0, 0), (-1, -1), "TOP"),
    ]))

    story.append(summary_table)
    story.append(Spacer(1, 18))

    species_counts = Counter(
        item.species or "Unknown"
        for item in detections
    )

    story.append(
        Paragraph("Species Statistics", styles["Heading2"])
    )

    species_data = [["Species", "Detection Count"]]

    for species, count in species_counts.most_common():
        species_data.append([
            Paragraph(escape(str(species)), styles["Normal"]),
            str(count),
        ])

    if not species_counts:
        species_data.append(["No detections", "0"])

    species_table = Table(
        species_data,
        colWidths=[70 * mm, 45 * mm],
        repeatRows=1,
    )

    species_table.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, 0),
         colors.HexColor("#245c42")),
        ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
        ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
        ("GRID", (0, 0), (-1, -1), 0.5, colors.lightgrey),
        ("PADDING", (0, 0), (-1, -1), 6),
        ("VALIGN", (0, 0), (-1, -1), "TOP"),
    ]))

    story.append(species_table)
    story.append(Spacer(1, 18))

    story.append(
        Paragraph("Detection Details", styles["Heading2"])
    )

    details_data = [[
        "S. No.",
        "Image Filename",
        "Species",
        "Confidence",
    ]]

    for index, item in enumerate(detections, start=1):
        confidence = item.confidence

        if confidence is None:
            confidence_text = "N/A"
        else:
            confidence = float(confidence)

            if 0 <= confidence <= 1:
                confidence *= 100

            confidence_text = f"{confidence:.2f}%"

        details_data.append([
            str(index),
            Paragraph(
                escape(str(item.image_name or "Unknown")),
                styles["Normal"],
            ),
            Paragraph(
                escape(str(item.species or "Unknown")),
                styles["Normal"],
            ),
            confidence_text,
        ])

    if not detections:
        details_data.append([
            "-", "No detection records", "-", "-"
        ])

    details_table = Table(
        details_data,
        colWidths=[18 * mm, 110 * mm, 55 * mm, 35 * mm],
        repeatRows=1,
    )

    details_table.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, 0),
         colors.HexColor("#245c42")),
        ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
        ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
        ("GRID", (0, 0), (-1, -1), 0.5, colors.lightgrey),
        ("ROWBACKGROUNDS", (0, 1), (-1, -1),
         [colors.white, colors.HexColor("#f2f7f3")]),
        ("PADDING", (0, 0), (-1, -1), 6),
        ("VALIGN", (0, 0), (-1, -1), "TOP"),
    ]))

    story.append(details_table)

    document.build(story)
    buffer.seek(0)

    filename = f"wildlife_session_{session.id}_report.pdf"

    return send_file(
        buffer,
        mimetype="application/pdf",
        as_attachment=True,
        download_name=filename,
    )


# --------------------------------------------------
# HANDLE LARGE UPLOAD ERRORS
# --------------------------------------------------

@app.errorhandler(413)
def upload_too_large(error):
    flash(
        "The selected upload exceeds the 1 GB limit. "
        "Choose a smaller folder or upload images in batches.",
        "error",
    )

    return redirect(url_for("upload"))


# --------------------------------------------------
# INITIALIZE DATABASE
# --------------------------------------------------

with app.app_context():
    db.create_all()


# --------------------------------------------------
# RUN APPLICATION
# --------------------------------------------------

if __name__ == "__main__":
    app.run(debug=True, use_reloader=False)
