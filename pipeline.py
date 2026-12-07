"""Vehicle speed pipeline: detection + tracking + homography speed + live CSV report.

Used by the CLI (`python pipeline.py`) and by the Streamlit UI (`app.py`).
"""
import argparse
import csv
import json
import re
import shutil
import subprocess
import time
from collections import deque
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Iterator, NamedTuple

import cv2
import numpy as np

# ----------------------------------------------------------------------------
# Paths
# ----------------------------------------------------------------------------
BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = BASE_DIR / "weights" / "best.pt"
VIDEO_PATH = BASE_DIR / "videos" / "sample_traffic.mp4"
OUTPUTS_DIR = BASE_DIR / "outputs"
RUNS_DIR = OUTPUTS_DIR / "runs"          # one sub-folder per processed video
CALIB_PATH = BASE_DIR / "calibration.json"

RUNS_DIR.mkdir(parents=True, exist_ok=True)

CLEAN_LABELS = {0: "car", 1: "van", 2: "truck", 3: "bus"}
CSV_FIELDS = ["vehicle_id", "class", "entry_time", "speed_kmh", "method", "status", "snapshot"]

# ----------------------------------------------------------------------------
# Default calibration (used only if calibration.json does not exist).
# Points are NORMALIZED (fractions of frame size); they may lie outside 0..1.
# Order: top-left, top-right, bottom-right, bottom-left.
# Rough guess that follows the converging road edges of the sample video.
# ----------------------------------------------------------------------------
DEFAULT_SRC_NORM = [[0.274, 0.30], [0.817, 0.30], [1.264, 0.95], [-0.114, 0.95]]
DEFAULT_ROAD_WIDTH_M = 14.6    # rough: 4 lanes x 3.65 m
DEFAULT_ROAD_LENGTH_M = 15.3   # rough estimate between the two rows; measure for accuracy

# ----------------------------------------------------------------------------
# Default tuning values
# ----------------------------------------------------------------------------
SPEED_LIMIT_KMH = 80.0
CONF_THRESH = 0.35
MIN_VALID_SPEED_KMH = 2.0
MAX_VALID_SPEED_KMH = 130.0

FAR_FRACTION = 0.05         # skip the top 5% of the ROI (largest perspective error)
SMOOTH_ALPHA = 0.4          # EMA for the foot point (lower = smoother)
WINDOW_SEC = 0.5            # time window used for the speed regression
MIN_WINDOW_POINTS = 5       # min points inside the window
MIN_PIXEL_MOVE = 12.0       # min pixel movement over the window
EDGE_MARGIN = 3             # boxes touching the frame edge are truncated
MIN_SPEED_SAMPLES = 3       # min valid samples to report a speed
MIN_TRACK_FRAMES = 5
DISPLAY_SAMPLES = 10        # rolling median size for on-screen speed
LOST_AFTER_FRAMES = 15

SNAP_MIN_Y_FRAC = 0.70      # box bottom must be below 70% of frame height
SNAP_MIN_H_FRAC = 0.12      # box height must be at least 12% of frame height
SNAP_NORM_WIDTH = 160       # crops are resized to this width before sharpness scoring

# Overlay colors (BGR)
GREEN = (80, 200, 60)
RED = (60, 60, 240)
AMBER = (0, 190, 255)
FONT = cv2.FONT_HERSHEY_SIMPLEX


@dataclass
class Settings:
    """Everything the UI can tune for one run."""
    speed_limit: float = SPEED_LIMIT_KMH
    conf: float = CONF_THRESH
    far_fraction: float = FAR_FRACTION
    window_sec: float = WINDOW_SEC
    snap_min_y_frac: float = SNAP_MIN_Y_FRAC
    snap_min_h_frac: float = SNAP_MIN_H_FRAC
    road_width_m: float | None = None     # override calibration.json when set
    road_length_m: float | None = None
    show_debug: bool = False


# ----------------------------------------------------------------------------
# Calibration
# ----------------------------------------------------------------------------
@dataclass
class Calibration:
    homography: np.ndarray
    roi_poly: np.ndarray
    far_y: int
    source: str = "default"
    width_m: float = DEFAULT_ROAD_WIDTH_M
    length_m: float = DEFAULT_ROAD_LENGTH_M


def build_calibration(src_norm, width_m, length_m, frame_w, frame_h,
                      far_fraction=FAR_FRACTION, source="default") -> Calibration:
    src = np.float32(src_norm) * np.float32([frame_w, frame_h])
    dst = np.float32([[0, 0], [width_m, 0], [width_m, length_m], [0, length_m]])
    top, bottom = float(src[:, 1].min()), float(src[:, 1].max())
    return Calibration(
        homography=cv2.getPerspectiveTransform(src, dst),
        roi_poly=src.astype(np.int32),
        far_y=int(top + far_fraction * (bottom - top)),
        source=source,
        width_m=float(width_m),
        length_m=float(length_m),
    )


def read_calibration_file() -> dict | None:
    if not CALIB_PATH.exists():
        return None
    try:
        data = json.loads(CALIB_PATH.read_text())
        _ = data["src_norm"], data["road_width_m"], data["road_length_m"]
        return data
    except (OSError, ValueError, KeyError):
        return None


def save_calibration(src_norm, width_m: float, length_m: float) -> None:
    data = {
        "src_norm": [[round(float(x), 5), round(float(y), 5)] for x, y in src_norm],
        "road_width_m": float(width_m),
        "road_length_m": float(length_m),
    }
    CALIB_PATH.write_text(json.dumps(data, indent=2))


def load_calibration(frame_w: int, frame_h: int, far_fraction=FAR_FRACTION,
                     width_m=None, length_m=None) -> Calibration:
    data = read_calibration_file()
    if data:
        src, w_m, l_m, source = data["src_norm"], data["road_width_m"], data["road_length_m"], "calibration.json"
    else:
        src, w_m, l_m, source = DEFAULT_SRC_NORM, DEFAULT_ROAD_WIDTH_M, DEFAULT_ROAD_LENGTH_M, "default"
    return build_calibration(src, width_m or w_m, length_m or l_m, frame_w, frame_h, far_fraction, source)


CAL_STEPS = [
    "1/6 LEFT road line/edge: click a point FAR (upper part)",
    "2/6 LEFT road line/edge: click a point NEAR (lower part)",
    "3/6 RIGHT road line/edge: click a point FAR (upper part)",
    "4/6 RIGHT road line/edge: click a point NEAR (lower part)",
    "5/6 TOP measuring row: click anywhere on that row",
    "6/6 BOTTOM measuring row: click anywhere on that row",
]


def _x_at(p1, p2, y: float) -> float:
    """x of the line through p1, p2 at height y."""
    if p2[1] == p1[1]:
        raise ValueError("Click the FAR and NEAR points at different heights.")
    return p1[0] + (y - p1[1]) * (p2[0] - p1[0]) / (p2[1] - p1[1])


def quad_from_clicks(pts: list[list[int]]) -> np.ndarray:
    """Perspective-correct quad: two real road lines + two measuring rows."""
    left_far, left_near, right_far, right_near = pts[:4]
    y_top, y_bot = sorted([pts[4][1], pts[5][1]])
    return np.float32([
        [_x_at(left_far, left_near, y_top), y_top],
        [_x_at(right_far, right_near, y_top), y_top],
        [_x_at(right_far, right_near, y_bot), y_bot],
        [_x_at(left_far, left_near, y_bot), y_bot],
    ])


def calibrate() -> None:
    """CLI calibration tool (the Streamlit UI has its own calibration tab)."""
    cap = cv2.VideoCapture(str(VIDEO_PATH))
    ret, frame = cap.read()
    cap.release()
    if not ret:
        raise FileNotFoundError(f"Could not read video: {VIDEO_PATH}")

    h, w = frame.shape[:2]
    points: list[list[int]] = []

    def on_click(event, x, y, flags, param):
        if event == cv2.EVENT_LBUTTONDOWN and len(points) < 6:
            points.append([x, y])

    cv2.namedWindow("Calibrate")
    cv2.setMouseCallback("Calibrate", on_click)
    print("Use lines that FOLLOW the road direction (lane edges / curbs): they must converge upward.")
    print("Keys: u = undo, r = reset, s = save, q = quit.")

    quad = None
    saved = False
    while True:
        view = frame.copy()
        for p in points:
            cv2.circle(view, tuple(p), 5, (0, 0, 255), -1)

        quad = None
        if len(points) == 6:
            try:
                quad = quad_from_clicks(points)
                cv2.polylines(view, [quad.astype(np.int32)], True, (255, 200, 0), 2)
            except ValueError as e:
                cv2.putText(view, str(e), (10, 60), FONT, 0.7, (0, 0, 255), 2)

        msg = CAL_STEPS[len(points)] if len(points) < 6 else "Press s to save (u = undo)"
        cv2.putText(view, msg, (10, 30), FONT, 0.7, (0, 255, 255), 2)
        cv2.imshow("Calibrate", view)

        key = cv2.waitKey(30) & 0xFF
        if key == ord("r"):
            points.clear()
        elif key == ord("u") and points:
            points.pop()
        elif key == ord("q"):
            break
        elif key == ord("s") and quad is not None:
            saved = True
            break

    cv2.destroyAllWindows()
    if not saved or quad is None:
        print("Calibration not saved.")
        return

    top_w = float(quad[1][0] - quad[0][0])
    bot_w = float(quad[2][0] - quad[3][0])
    if top_w <= 0 or bot_w <= 0:
        print("Invalid quad (left/right lines cross). Calibration not saved.")
        return
    if top_w / bot_w > 0.85:
        print("WARNING: the road barely narrows toward the top. Your lines probably do not follow")
        print("the road direction, so near/far speeds will be inconsistent. Consider redoing it.")

    width_m = float(input("Real road width between the left and right lines (meters): "))
    length_m = float(input("Real distance between TOP and BOTTOM rows along the road (meters): "))
    save_calibration([[x / w, y / h] for x, y in quad], width_m, length_m)
    print(f"Saved: {CALIB_PATH}")


# ----------------------------------------------------------------------------
# Tracking data
# ----------------------------------------------------------------------------
@dataclass
class Track:
    veh_id: str
    cls: str
    entry_time_str: str
    last_seen_frame: int = 0
    frames_seen: int = 0
    smooth_xy: tuple | None = None
    window: deque = field(default_factory=deque)         # (wx, wy, sec, px, py) inside ROI
    speeds: list = field(default_factory=list)
    window_loose: deque = field(default_factory=deque)   # fallback, anywhere on the road
    loose_speeds: list = field(default_factory=list)
    best_sharpness: float = -1.0                         # best crop inside the snapshot zone
    best_crop: np.ndarray | None = None
    fb_sharpness: float = -1.0                           # fallback if the zone is never reached
    fb_crop: np.ndarray | None = None
    finalized: bool = False
    reason: str = ""


# ----------------------------------------------------------------------------
# Helpers
# ----------------------------------------------------------------------------
def to_world_xy(px: float, py: float, cal: Calibration) -> tuple[float, float]:
    pt = np.array([[[px, py]]], dtype=np.float32)
    mapped = cv2.perspectiveTransform(pt, cal.homography)[0][0]
    return float(mapped[0]), float(mapped[1])


def in_roi(x: float, y: float, cal: Calibration) -> bool:
    return cv2.pointPolygonTest(cal.roi_poly, (float(x), float(y)), False) >= 0


def sharpness_score(img: np.ndarray) -> float:
    if img is None or img.size == 0:
        return -1.0
    h, w = img.shape[:2]
    scale = SNAP_NORM_WIDTH / float(w)
    small = cv2.resize(img, (SNAP_NORM_WIDTH, max(1, int(h * scale))), interpolation=cv2.INTER_AREA)
    gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)
    return float(cv2.Laplacian(gray, cv2.CV_64F).var())


def robust_speed(speeds: list[float]) -> float | None:
    """Median after rejecting outliers (MAD). None if not enough samples."""
    if len(speeds) < MIN_SPEED_SAMPLES:
        return None
    arr = np.asarray(speeds, dtype=np.float64)
    med = np.median(arr)
    mad = np.median(np.abs(arr - med))
    keep = arr[np.abs(arr - med) <= 3.0 * max(mad, 2.0)]
    return float(np.median(keep)) if keep.size else float(med)


def estimate_window_speed(win: deque) -> float | None:
    """Regression speed (km/h) over the recent time window; robust to y2 jitter."""
    if len(win) < MIN_WINDOW_POINTS:
        return None

    wx, wy, ts, px, py = np.asarray(win, dtype=np.float64).T
    if ts[-1] - ts[0] <= 0:
        return None
    if np.hypot(px[-1] - px[0], py[-1] - py[0]) < MIN_PIXEL_MOVE:
        return None

    vx = np.polyfit(ts, wx, 1)[0]
    vy = np.polyfit(ts, wy, 1)[0]
    speed = float(np.hypot(vx, vy) * 3.6)
    return speed if MIN_VALID_SPEED_KMH <= speed <= MAX_VALID_SPEED_KMH else None


def best_speed(t: Track, last: int | None = None) -> tuple[float | None, str]:
    """Prefer accurate in-ROI speed; fall back to approximate speed (anywhere on the road)."""
    strict = t.speeds[-last:] if last else t.speeds
    speed = robust_speed(strict)
    if speed is not None:
        return speed, "roi"
    loose = t.loose_speeds[-last:] if last else t.loose_speeds
    speed = robust_speed(loose)
    if speed is not None:
        return speed, "approx"
    return None, ""


def classify(speed: float | None, limit: float = SPEED_LIMIT_KMH) -> str:
    if speed is None:
        return "Unknown"
    return "Overspeeding" if speed > limit else "Normal"


def finalize_vehicle(t: Track, written: set, writer: csv.DictWriter, csv_file, limit: float,
                     snap_dir: Path) -> dict | None:
    """Save the snapshot and append the vehicle's row to the CSV immediately."""
    if t.finalized or t.veh_id in written or t.frames_seen < MIN_TRACK_FRAMES:
        return None
    t.finalized = True

    crop = t.best_crop if t.best_crop is not None else t.fb_crop
    snap_name = f"{t.veh_id}_crop.jpg"
    if crop is not None:
        cv2.imwrite(str(snap_dir / snap_name), crop)

    speed, method = best_speed(t)
    row = {
        "vehicle_id": t.veh_id,
        "class": t.cls,
        "entry_time": t.entry_time_str,
        "speed_kmh": round(speed, 1) if speed is not None else "N/A",
        "method": method or "none",
        "status": classify(speed, limit),
        "snapshot": f"snapshots/{snap_name}" if crop is not None else "",
    }
    writer.writerow(row)
    csv_file.flush()
    written.add(t.veh_id)
    return row


def create_run_dir(video_name: str) -> Path:
    """New folder for one run: outputs/runs/<date_time>_<video>/ (with a snapshots/ sub-folder)."""
    stem = re.sub(r"[^A-Za-z0-9._-]+", "_", Path(video_name).stem)[:40] or "video"
    base = time.strftime("%Y%m%d_%H%M%S") + "_" + stem
    run_dir, n = RUNS_DIR / base, 1
    while run_dir.exists():
        run_dir = RUNS_DIR / f"{base}_{n}"
        n += 1
    (run_dir / "snapshots").mkdir(parents=True)
    return run_dir


def read_run_meta(run_dir: Path) -> dict:
    try:
        return json.loads((Path(run_dir) / "run.json").read_text())
    except (OSError, ValueError):
        return {}


def write_run_meta(run_dir: Path, **fields) -> None:
    data = read_run_meta(run_dir)
    data.update(fields)
    try:
        (Path(run_dir) / "run.json").write_text(json.dumps(data, indent=2))
    except OSError:
        pass


def reset_tracker(model) -> None:
    """Forget the tracker state of any previous video (new IDs, no carry-over)."""
    try:
        model.predictor = None
    except Exception:
        pass


def find_ffmpeg() -> str | None:
    """ffmpeg on PATH, or the binary bundled with the `imageio-ffmpeg` pip package."""
    exe = shutil.which("ffmpeg")
    if exe:
        return exe
    try:
        import imageio_ffmpeg
        return imageio_ffmpeg.get_ffmpeg_exe()
    except Exception:
        return None


class VideoSink:
    """Annotated-video writer.

    With ffmpeg available, frames are piped straight into an H.264 encoder, so the final
    `<name>.mp4` plays everywhere (Windows player, browsers) and no raw file is produced.
    Without ffmpeg it falls back to MJPG in `<name>.avi`, which Windows players can open."""

    def __init__(self, base_path: Path, fps: float, size: tuple[int, int]):
        base_path = Path(base_path)
        for ext in (".mp4", ".avi"):
            base_path.with_suffix(ext).unlink(missing_ok=True)

        self.proc = None
        self.writer = None
        self.playable = False          # True = H.264 mp4 (browser friendly)
        width, height = size
        ffmpeg = find_ffmpeg()
        if ffmpeg:
            self.path = base_path.with_suffix(".mp4")
            cmd = [
                ffmpeg, "-y", "-f", "rawvideo", "-pix_fmt", "bgr24", "-s", f"{width}x{height}",
                "-r", f"{fps:.3f}", "-i", "-", "-an",
                "-vf", "pad=ceil(iw/2)*2:ceil(ih/2)*2",
                "-vcodec", "libx264", "-preset", "veryfast", "-pix_fmt", "yuv420p",
                "-movflags", "+faststart", str(self.path),
            ]
            try:
                self.proc = subprocess.Popen(cmd, stdin=subprocess.PIPE,
                                             stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
                self.playable = True
                return
            except OSError:
                self.proc = None
        self.path = base_path.with_suffix(".avi")
        self.writer = cv2.VideoWriter(str(self.path), cv2.VideoWriter_fourcc(*"MJPG"), fps, size)

    def write(self, frame: np.ndarray) -> None:
        if self.proc is not None:
            try:
                self.proc.stdin.write(frame.tobytes())
            except (BrokenPipeError, OSError):
                self.proc = None
                self.playable = False
        elif self.writer is not None:
            self.writer.write(frame)

    def close(self) -> None:
        if self.proc is not None:
            try:
                self.proc.stdin.close()
                self.proc.wait(timeout=120)
            except (OSError, subprocess.TimeoutExpired):
                self.proc.kill()
                self.playable = False
            self.proc = None
        if self.writer is not None:
            self.writer.release()
            self.writer = None


# ----------------------------------------------------------------------------
# Drawing
# ----------------------------------------------------------------------------
def draw_roi(img: np.ndarray, cal: Calibration, show_debug: bool) -> None:
    overlay = img.copy()
    cv2.fillPoly(overlay, [cal.roi_poly], (255, 200, 0))
    cv2.addWeighted(overlay, 0.10, img, 0.90, 0, img)
    cv2.polylines(img, [cal.roi_poly], True, (255, 200, 0), 2, cv2.LINE_AA)
    if show_debug:
        cv2.line(img, (0, cal.far_y), (img.shape[1], cal.far_y), (0, 165, 255), 1, cv2.LINE_AA)


def draw_vehicle(img, x1, y1, x2, y2, text, color) -> None:
    cv2.rectangle(img, (x1, y1), (x2, y2), color, 2, cv2.LINE_AA)
    (tw, th), _ = cv2.getTextSize(text, FONT, 0.52, 1)
    top = y1 - th - 10
    if top < 0:
        top = y1
    cv2.rectangle(img, (x1, top), (x1 + tw + 10, top + th + 10), color, -1)
    text_color = (255, 255, 255) if color == RED else (0, 0, 0)
    cv2.putText(img, text, (x1 + 5, top + th + 3), FONT, 0.52, text_color, 1, cv2.LINE_AA)


def draw_hud(img: np.ndarray, logged: int, violations: int, limit: float) -> None:
    text = f"Logged {logged}  |  Overspeed {violations}  |  Limit {limit:.0f} km/h"
    (tw, th), _ = cv2.getTextSize(text, FONT, 0.6, 2)
    x2, y2 = min(img.shape[1], tw + 30), min(img.shape[0], th + 30)
    img[10:y2, 10:x2] = (img[10:y2, 10:x2] * 0.35).astype(np.uint8)
    cv2.putText(img, text, (20, 20 + th), FONT, 0.6, (255, 255, 255), 2, cv2.LINE_AA)


# ----------------------------------------------------------------------------
# Core processing (generator: one result per frame)
# ----------------------------------------------------------------------------
class FrameResult(NamedTuple):
    frame: np.ndarray        # annotated BGR frame
    frame_idx: int
    total_frames: int
    video_sec: float
    new_rows: list           # rows finalized (written to the CSV) on this frame
    active: int              # vehicles visible in this frame
    logged: int              # total rows written so far
    violations: int          # overspeeding rows so far


def process_video(
    video_path,
    model,
    settings: Settings | None = None,
    run_dir: Path | None = None,
    save_video: bool = True,
    video_info: dict | None = None,
    stop_check: Callable[[], bool] | None = None,
) -> Iterator[FrameResult]:
    """Run detection + tracking + speed estimation, yielding every annotated frame.

    Everything is stored in `run_dir` (created if not given): speed_report.csv (appended live),
    snapshots/, annotated_video.mp4|avi and run.json. Earlier runs are never touched.
    `video_info` receives the final video path and whether it is browser-playable.
    When `stop_check()` returns True the loop ends normally: remaining vehicles are
    finalized and the files are closed properly."""
    s = settings or Settings()
    run_dir = Path(run_dir) if run_dir else create_run_dir(Path(video_path).name)
    (run_dir / "snapshots").mkdir(parents=True, exist_ok=True)
    csv_path = run_dir / "speed_report.csv"
    snap_dir = run_dir / "snapshots"
    limit = s.speed_limit

    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise FileNotFoundError(f"Could not open video: {video_path}")

    fps = cap.get(cv2.CAP_PROP_FPS)
    if not fps or fps <= 1:
        fps = 25.0
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) or 0
    frame_w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    frame_h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    cal = load_calibration(frame_w, frame_h, s.far_fraction, s.road_width_m, s.road_length_m)

    reset_tracker(model)

    sink = None
    if save_video:
        sink = VideoSink(run_dir / "annotated_video", fps, (frame_w, frame_h))
        if video_info is not None:
            video_info.update(path=str(sink.path), playable=sink.playable)

    csv_file = open(csv_path, mode="w", newline="", encoding="utf-8")
    writer = csv.DictWriter(csv_file, fieldnames=CSV_FIELDS)
    writer.writeheader()
    csv_file.flush()

    write_run_meta(run_dir, video=Path(video_path).name, started=time.strftime("%Y-%m-%d %H:%M:%S"),
                   speed_limit=limit, frames_total=total_frames, status="running")

    tracks: dict[str, Track] = {}
    written: set[str] = set()
    stats = {"logged": 0, "violations": 0}
    frame_idx = 0
    canvas = None
    status = "error"

    def finalize(t: Track) -> dict | None:
        row = finalize_vehicle(t, written, writer, csv_file, limit, snap_dir)
        if row:
            stats["logged"] += 1
            stats["violations"] += row["status"] == "Overspeeding"
        return row

    try:
        while True:
            if stop_check is not None and stop_check():
                break
            ret, raw = cap.read()
            if not ret:
                break

            frame_idx += 1
            video_sec = frame_idx / fps
            h, w = raw.shape[:2]
            canvas = raw.copy()
            draw_roi(canvas, cal, s.show_debug)

            results = model.track(raw, persist=True, conf=s.conf, verbose=False)
            boxes = results[0].boxes
            active = 0

            if boxes is not None and boxes.id is not None:
                xyxy = boxes.xyxy.cpu().numpy()
                ids = boxes.id.int().cpu().tolist()
                clss = boxes.cls.int().cpu().tolist()

                for box, raw_id, cls_id in zip(xyxy, ids, clss):
                    veh_id = f"v_{raw_id:03d}"
                    label = CLEAN_LABELS.get(cls_id, str(cls_id))
                    x1, y1, x2, y2 = map(int, box)

                    x1, y1 = max(0, x1), max(0, y1)
                    x2, y2 = min(w, x2), min(h, y2)
                    if x2 <= x1 or y2 <= y1:
                        continue
                    active += 1

                    t = tracks.get(veh_id)
                    if t is None:
                        t = Track(
                            veh_id=veh_id,
                            cls=label,
                            entry_time_str=time.strftime("%H:%M:%S", time.gmtime(video_sec)),
                        )
                        tracks[veh_id] = t
                    t.last_seen_frame = frame_idx
                    t.frames_seen += 1
                    t.finalized = False

                    # Smoothed foot point (reduces y2 jitter)
                    raw_x, raw_y = (x1 + x2) / 2.0, float(y2)
                    if t.smooth_xy is None:
                        t.smooth_xy = (raw_x, raw_y)
                    else:
                        sx, sy = t.smooth_xy
                        t.smooth_xy = (
                            sx + SMOOTH_ALPHA * (raw_x - sx),
                            sy + SMOOTH_ALPHA * (raw_y - sy),
                        )
                    foot_x, foot_y = t.smooth_xy

                    touches_edge = (
                        x1 <= EDGE_MARGIN or y1 <= EDGE_MARGIN
                        or x2 >= w - EDGE_MARGIN or y2 >= h - EDGE_MARGIN
                    )

                    # Accurate measurement: complete box, inside the ROI, not too far
                    if touches_edge:
                        t.reason = "edge"
                    elif foot_y < cal.far_y:
                        t.reason = "far"
                    elif not in_roi(foot_x, foot_y, cal):
                        t.reason = "outside ROI"
                    else:
                        t.reason = ""
                        wx, wy = to_world_xy(foot_x, foot_y, cal)
                        t.window.append((wx, wy, video_sec, foot_x, foot_y))
                        while t.window and video_sec - t.window[0][2] > s.window_sec:
                            t.window.popleft()
                        speed = estimate_window_speed(t.window)
                        if speed is not None:
                            t.speeds.append(speed)
                        else:
                            t.reason = "no valid speed"

                    # Fallback measurement: anywhere on the road plane, only y2 must be intact
                    if y2 < h - EDGE_MARGIN:
                        lwx, lwy = to_world_xy(foot_x, foot_y, cal)
                        t.window_loose.append((lwx, lwy, video_sec, foot_x, foot_y))
                        while t.window_loose and video_sec - t.window_loose[0][2] > s.window_sec:
                            t.window_loose.popleft()
                        loose = estimate_window_speed(t.window_loose)
                        if loose is not None:
                            t.loose_speeds.append(loose)

                    # Snapshot (from the clean frame): sharpest crop while close and fully visible
                    crop = raw[y1:y2, x1:x2]
                    score = sharpness_score(crop)
                    in_snap_zone = (
                        not touches_edge
                        and y2 >= s.snap_min_y_frac * h
                        and (y2 - y1) >= s.snap_min_h_frac * h
                    )
                    if in_snap_zone and score > t.best_sharpness:
                        t.best_sharpness = score
                        t.best_crop = crop.copy()
                    fb_score = score * (0.5 if touches_edge else 1.0)
                    if fb_score > t.fb_sharpness:
                        t.fb_sharpness = fb_score
                        t.fb_crop = crop.copy()

                    # Overlay
                    shown, method = best_speed(t, DISPLAY_SAMPLES)
                    if shown is not None:
                        mark = "~" if method == "approx" else ""
                        text = f"{veh_id} {label} {mark}{shown:.0f} km/h"
                        color = RED if classify(shown, limit) == "Overspeeding" else GREEN
                    else:
                        extra = f" ({t.reason})" if s.show_debug and t.reason else ""
                        text = f"{veh_id} {label} ...{extra}"
                        color = AMBER
                    draw_vehicle(canvas, x1, y1, x2, y2, text, color)

            new_rows = []
            for t in tracks.values():
                if not t.finalized and (frame_idx - t.last_seen_frame) > LOST_AFTER_FRAMES:
                    row = finalize(t)
                    if row:
                        new_rows.append(row)

            draw_hud(canvas, stats["logged"], stats["violations"], limit)
            if sink is not None:
                sink.write(canvas)

            yield FrameResult(canvas, frame_idx, total_frames, video_sec, new_rows,
                              active, stats["logged"], stats["violations"])

        # Normal end or stop: finalize everything still being tracked
        status = "stopped" if (stop_check is not None and stop_check()) else "done"
        tail = []
        for t in tracks.values():
            row = finalize(t)
            if row:
                tail.append(row)
        if tail and canvas is not None:
            yield FrameResult(canvas, frame_idx, total_frames, frame_idx / fps, tail,
                              0, stats["logged"], stats["violations"])
    finally:
        cap.release()
        if sink is not None:
            sink.close()
            if video_info is not None:
                video_info.update(path=str(sink.path), playable=sink.playable)
        csv_file.close()
        write_run_meta(run_dir, status=status, vehicles=stats["logged"], violations=stats["violations"],
                       frames=frame_idx, finished=time.strftime("%Y-%m-%d %H:%M:%S"))


# ----------------------------------------------------------------------------
# CLI
# ----------------------------------------------------------------------------
def run_pipeline() -> None:
    from ultralytics import RTDETR

    model = RTDETR(str(MODEL_PATH))
    stop = {"flag": False}
    last = None

    run_dir = create_run_dir(VIDEO_PATH.name)
    for res in process_video(VIDEO_PATH, model, Settings(), run_dir=run_dir,
                             stop_check=lambda: stop["flag"]):
        last = res
        for row in res.new_rows:
            print(f"[saved] {row['vehicle_id']} {row['class']} {row['speed_kmh']} km/h ({row['status']})")
        cv2.imshow("Vehicle Speed Tracking", res.frame)
        if cv2.waitKey(1) & 0xFF == ord("q"):
            stop["flag"] = True

    cv2.destroyAllWindows()
    total = last.logged if last else 0
    print(f"Done! Results saved in: {run_dir} (Total vehicles: {total})")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--calibrate", action="store_true", help="Pick road points and save calibration.json")
    args = parser.parse_args()

    if args.calibrate:
        calibrate()
    else:
        run_pipeline()