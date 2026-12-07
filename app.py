"""Traffic Speed Control Room (Streamlit UI).

Run with:  streamlit run app.py        (needs streamlit >= 1.37)
Processing runs in a background thread, so the page stays responsive and Stop works cleanly.
"""
import threading
import time
import tempfile
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import streamlit as st

import pipeline as pl

st.set_page_config(page_title="Traffic Speed Control Room", page_icon="🚦", layout="wide")

VIDEO_EXTS = {".mp4", ".avi", ".mov", ".mkv"}
FINISHED_STATES = {"done", "stopped", "error"}
DISPLAY_MAX_WIDTH = 960

CSS = """
<style>
.block-container {padding-top: 4.5rem; padding-bottom: 3rem; max-width: 1500px;}
.hero h1 {font-size: 1.75rem; line-height: 1.3; margin: 0 0 .6rem 0; padding: 0;}
.kpi {border: 1px solid rgba(128,128,128,.28); border-radius: 14px; padding: .85rem 1.1rem;
      background: rgba(128,128,128,.07);}
.kpi .label {font-size: .72rem; opacity: .65; text-transform: uppercase; letter-spacing: .07em;}
.kpi .value {font-size: 1.85rem; font-weight: 700; line-height: 1.25;}
.kpi .sub {font-size: .74rem; opacity: .55; min-height: 1rem;}
.kpi.ok .value {color: #22c55e;}
.kpi.bad .value {color: #ef4444;}
.kpi.bad {border-color: rgba(239,68,68,.45);}
.pill {display: inline-block; padding: .18rem .75rem; border-radius: 999px; font-size: .74rem;
       font-weight: 700; letter-spacing: .06em; border: 1px solid rgba(128,128,128,.4);}
.pill.run {color: #22c55e; border-color: rgba(34,197,94,.55); background: rgba(34,197,94,.12);}
.pill.enc {color: #f59e0b; border-color: rgba(245,158,11,.55); background: rgba(245,158,11,.12);}
.pill.done {color: #3b82f6; border-color: rgba(59,130,246,.55); background: rgba(59,130,246,.12);}
.pill.err {color: #ef4444; border-color: rgba(239,68,68,.55); background: rgba(239,68,68,.12);}
.feed {display: flex; gap: .6rem; align-items: center; padding: .45rem .7rem; margin-bottom: .35rem;
       border-radius: 10px; border: 1px solid rgba(128,128,128,.22); background: rgba(128,128,128,.06);
       font-size: .86rem;}
.feed .vid {font-family: monospace; font-weight: 700;}
.feed .spd {margin-left: auto; font-weight: 700;}
.feed .tag {font-size: .68rem; padding: .08rem .5rem; border-radius: 999px; border: 1px solid;}
.feed.ok {border-left: 4px solid #22c55e;}
.feed.ok .tag {color: #22c55e;}
.feed.bad {border-left: 4px solid #ef4444; background: rgba(239,68,68,.08);}
.feed.bad .tag {color: #ef4444;}
.feed.na {border-left: 4px solid #9ca3af;}
.feed.na .tag {color: #9ca3af;}
.placeholder {border: 2px dashed rgba(128,128,128,.35); border-radius: 16px; padding: 4.5rem 1rem;
              text-align: center; opacity: .75;}
</style>
"""


# ----------------------------------------------------------------------------
# Streamlit version compatibility
# ----------------------------------------------------------------------------
def _st_version() -> tuple[int, int]:
    try:
        major, minor = st.__version__.split(".")[:2]
        return int(major), int(minor)
    except (ValueError, AttributeError):
        return (0, 0)


def stretch() -> dict:
    """`width="stretch"` on new Streamlit, `use_container_width=True` on older ones."""
    return {"width": "stretch"} if _st_version() >= (1, 50) else {"use_container_width": True}


# ----------------------------------------------------------------------------
# Cached helpers
# ----------------------------------------------------------------------------
@st.cache_resource(show_spinner=False)
def load_model(model_path: str):
    from ultralytics import RTDETR
    return RTDETR(model_path)


@st.cache_data(show_spinner=False)
def probe_video(path: str, mtime: float) -> dict:
    cap = cv2.VideoCapture(path)
    fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
    frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) or 0
    info = {
        "width": int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)),
        "height": int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)),
        "fps": fps,
        "frames": frames,
        "duration": frames / fps if frames else 0.0,
    }
    cap.release()
    return info


@st.cache_data(show_spinner=False)
def grab_frame(path: str, mtime: float, pos_pct: int):
    """RGB frame at pos_pct % of the video (for the calibration preview)."""
    cap = cv2.VideoCapture(path)
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) or 0
    if total > 0:
        cap.set(cv2.CAP_PROP_POS_FRAMES, int(total * pos_pct / 100.0))
    ok, frame = cap.read()
    cap.release()
    return cv2.cvtColor(frame, cv2.COLOR_BGR2RGB) if ok else None


# ----------------------------------------------------------------------------
# Background job
# ----------------------------------------------------------------------------
class Job:
    """State shared between the worker thread and the UI."""

    def __init__(self, source_name: str, run_dir: Path):
        self.id = time.time_ns()
        self.source_name = source_name
        self.run_dir = run_dir
        self.lock = threading.Lock()
        self.stop_event = threading.Event()
        self.thread: threading.Thread | None = None
        self.state = "starting"
        self.frame = None            # latest RGB frame for display
        self.frame_idx = 0
        self.total = 0
        self.sec = 0.0
        self.proc_fps = 0.0
        self.rows: list[dict] = []
        self.error: str | None = None
        self.video_path: str | None = None
        self.video_ok = False        # browser-playable (H.264)?

    @property
    def finished(self) -> bool:
        return self.state in FINISHED_STATES

    def update(self, **kwargs) -> None:
        with self.lock:
            for key, value in kwargs.items():
                setattr(self, key, value)

    def snapshot(self) -> dict:
        with self.lock:
            return {
                "state": self.state, "frame": self.frame, "frame_idx": self.frame_idx,
                "total": self.total, "sec": self.sec, "proc_fps": self.proc_fps,
                "rows": list(self.rows), "error": self.error,
                "video_path": self.video_path, "video_ok": self.video_ok,
                "source_name": self.source_name,
            }


def to_display(frame_bgr: np.ndarray) -> np.ndarray:
    h, w = frame_bgr.shape[:2]
    if w > DISPLAY_MAX_WIDTH:
        frame_bgr = cv2.resize(frame_bgr, (DISPLAY_MAX_WIDTH, int(h * DISPLAY_MAX_WIDTH / w)),
                               interpolation=cv2.INTER_AREA)
    return cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)


def run_job(job: Job, model, video_path: Path, settings: pl.Settings) -> None:
    """Worker thread. Never touches st.* (no script context here)."""
    video_info: dict = {}
    started = time.time()
    try:
        job.update(state="running")
        for res in pl.process_video(video_path, model, settings,
                                    run_dir=job.run_dir,
                                    video_info=video_info, stop_check=job.stop_event.is_set):
            display = to_display(res.frame) if (res.frame_idx % 2 == 0 or res.new_rows) else None
            elapsed = max(time.time() - started, 1e-6)
            with job.lock:
                if display is not None:
                    job.frame = display
                job.frame_idx = res.frame_idx
                job.total = res.total_frames
                job.sec = res.video_sec
                job.proc_fps = res.frame_idx / elapsed
                job.rows.extend(res.new_rows)

        job.update(video_path=video_info.get("path"), video_ok=bool(video_info.get("playable")),
                   state="stopped" if job.stop_event.is_set() else "done")
    except Exception as exc:  # shown in the UI
        job.update(state="error", error=f"{type(exc).__name__}: {exc}")


# ----------------------------------------------------------------------------
# Data helpers
# ----------------------------------------------------------------------------
def read_csv_rows(run_dir: Path) -> list[dict]:
    path = Path(run_dir) / "speed_report.csv"
    if not path.exists():
        return []
    try:
        return pd.read_csv(path, dtype=str, keep_default_na=False).to_dict("records")
    except (OSError, pd.errors.ParserError, pd.errors.EmptyDataError):
        return []


def rows_to_df(rows: list[dict]) -> pd.DataFrame:
    df = pd.DataFrame(rows, columns=pl.CSV_FIELDS)
    df["speed"] = pd.to_numeric(df["speed_kmh"], errors="coerce")
    return df


def list_runs() -> list[Path]:
    """All saved runs, newest first (folder names start with the timestamp)."""
    if not pl.RUNS_DIR.exists():
        return []
    return sorted((d for d in pl.RUNS_DIR.iterdir() if d.is_dir()), key=lambda d: d.name, reverse=True)


def latest_run_dir() -> Path | None:
    job: Job | None = st.session_state.get("job")
    if job is not None:
        return job.run_dir
    runs = list_runs()
    return runs[0] if runs else None


def run_df(run_dir: Path | None) -> pd.DataFrame:
    """Rows of one run: live from the running job, otherwise from that run's CSV."""
    if run_dir is None:
        return rows_to_df([])
    job: Job | None = st.session_state.get("job")
    if job is not None and job.run_dir == run_dir:
        return rows_to_df(job.snapshot()["rows"])
    return rows_to_df(read_csv_rows(run_dir))


def run_label(run_dir: Path) -> str:
    meta = pl.read_run_meta(run_dir)
    job: Job | None = st.session_state.get("job")
    if job is not None and job.run_dir == run_dir and not job.finished:
        detail = f"{len(job.snapshot()['rows'])} vehicles · running"
    elif meta.get("vehicles") is not None:
        detail = f"{meta['vehicles']} vehicles · {meta.get('violations', 0)} violations"
        if meta.get("status") == "stopped":
            detail += " · stopped"
    else:
        detail = f"{len(read_csv_rows(run_dir))} vehicles · incomplete"
    when = str(meta.get("started", run_dir.name[:15]))[:16]
    return f"{when} · {meta.get('video', run_dir.name)} · {detail}"


def materialize_upload(uploaded) -> Path:
    """Write the uploaded video to disk once per upload, keeping its original file name."""
    key = (uploaded.name, uploaded.size)
    if st.session_state.get("upload_key") != key:
        job: Job | None = st.session_state.get("job")
        old = st.session_state.get("upload_path")
        if old and not (job and not job.finished):
            Path(old).unlink(missing_ok=True)
            try:
                Path(old).parent.rmdir()
            except OSError:
                pass
        target = Path(tempfile.mkdtemp(prefix="trafficvid_")) / Path(uploaded.name).name
        target.write_bytes(uploaded.getbuffer())
        st.session_state["upload_key"] = key
        st.session_state["upload_path"] = str(target)
    return Path(st.session_state["upload_path"])


# ----------------------------------------------------------------------------
# Small UI components
# ----------------------------------------------------------------------------
def kpi_html(label: str, value, tone: str = "", sub: str = "") -> str:
    return (f'<div class="kpi {tone}"><div class="label">{label}</div>'
            f'<div class="value">{value}</div><div class="sub">{sub}</div></div>')


def render_kpis(df: pd.DataFrame) -> None:
    total = len(df)
    over = int((df["status"] == "Overspeeding").sum())
    normal = int((df["status"] == "Normal").sum())
    unknown = total - over - normal
    speeds = df["speed"].dropna()
    avg = f"{speeds.mean():.1f}" if len(speeds) else "–"
    top = f"{speeds.max():.1f}" if len(speeds) else "–"
    rate = f"{over / total * 100:.0f}% of logged" if total else ""

    cols = st.columns(5)
    cards = [
        kpi_html("Vehicles logged", total, sub=f"{unknown} without speed" if unknown else ""),
        kpi_html("Within limit", normal, "ok"),
        kpi_html("Overspeeding", over, "bad" if over else "", rate),
        kpi_html("Average speed", avg, sub="km/h"),
        kpi_html("Top speed", top, sub="km/h"),
    ]
    for col, card in zip(cols, cards):
        col.markdown(card, unsafe_allow_html=True)


def render_feed(df: pd.DataFrame) -> None:
    st.markdown("##### Live log")
    if df.empty:
        st.caption("Vehicles appear here as soon as they leave the frame.")
        return
    items = []
    for _, r in df.tail(8).iloc[::-1].iterrows():
        tone = {"Overspeeding": "bad", "Normal": "ok"}.get(r["status"], "na")
        speed = f"{r['speed']:.1f} km/h" if pd.notna(r["speed"]) else "N/A"
        approx = " ~" if r["method"] == "approx" else ""
        items.append(
            f'<div class="feed {tone}"><span class="vid">{r["vehicle_id"]}</span>'
            f'<span>{r["class"]}</span><span class="spd">{speed}{approx}</span>'
            f'<span class="tag">{r["status"]}</span></div>'
        )
    st.markdown("".join(items), unsafe_allow_html=True)


PILLS = {
    None: ("IDLE", ""), "starting": ("STARTING", "run"), "running": ("● PROCESSING", "run"),
    "encoding": ("ENCODING VIDEO", "enc"), "done": ("COMPLETED", "done"),
    "stopped": ("STOPPED", "done"), "error": ("ERROR", "err"),
}


def pill(state) -> str:
    text, tone = PILLS.get(state, ("IDLE", ""))
    return f'<span class="pill {tone}">{text}</span>'


# ----------------------------------------------------------------------------
# Live panel (auto-refreshing fragment while a job runs)
# ----------------------------------------------------------------------------
def live_panel_body() -> None:
    job: Job | None = st.session_state.get("job")
    snap = job.snapshot() if job else None
    run_dir = job.run_dir if job else latest_run_dir()
    df = run_df(run_dir)

    render_kpis(df)
    st.write("")
    left, right = st.columns([0.64, 0.36], gap="large")

    with left:
        head_l, head_r = st.columns([0.4, 0.6])
        head_l.markdown(pill(snap["state"] if snap else None), unsafe_allow_html=True)
        if snap:
            head_r.caption(f"Source: {snap['source_name']}")

        if snap and snap["total"] > 0:
            pct = min(1.0, snap["frame_idx"] / snap["total"])
            st.progress(pct, text=f"Frame {snap['frame_idx']:,} / {snap['total']:,} · "
                                  f"{snap['sec']:.1f}s · {snap['proc_fps']:.1f} fps processing")
        elif snap:
            st.caption(f"Frame {snap['frame_idx']:,} · {snap['sec']:.1f}s")

        if snap and snap["state"] == "error":
            st.error(f"Processing failed: {snap['error']}")

        playable = (snap and snap["state"] in ("done", "stopped") and snap["video_ok"]
                    and snap["video_path"] and Path(snap["video_path"]).exists())
        if playable:
            st.video(snap["video_path"])
        elif snap and snap["frame"] is not None:
            st.image(snap["frame"], **stretch())
            if snap["state"] in ("done", "stopped") and not snap["video_ok"]:
                st.caption("ffmpeg not found, so the annotated video was saved as .avi (opens in Windows "
                           "players, but no browser preview). For an H.264 .mp4 run "
                           "`pip install imageio-ffmpeg` and process the video again.")
        else:
            st.markdown('<div class="placeholder">Choose a video in the sidebar and press '
                        '<b>▶ Start</b></div>', unsafe_allow_html=True)

    with right:
        render_feed(df)
        violations = df[df["status"] == "Overspeeding"]
        if not violations.empty:
            last = violations.iloc[-1]
            snap_path = run_dir / last["snapshot"] if run_dir and last["snapshot"] else None
            if snap_path and snap_path.exists():
                st.markdown("##### Latest violation")
                st.image(str(snap_path), caption=f"{last['vehicle_id']} · {last['class']} · "
                                                 f"{last['speed']:.1f} km/h", **stretch())

    # One full rerun when a job ends, so the sidebar and the report tab refresh
    if job is not None and job.finished and st.session_state.get("final_rerun_for") != job.id:
        st.session_state["final_rerun_for"] = job.id
        st.rerun()


# ----------------------------------------------------------------------------
# Report tab
# ----------------------------------------------------------------------------
def style_status(df: pd.DataFrame):
    def color(v):
        if v == "Overspeeding":
            return "background-color: rgba(239,68,68,.28)"
        if v == "Normal":
            return "background-color: rgba(34,197,94,.18)"
        return ""
    styler = df.style
    apply = getattr(styler, "map", None) or styler.applymap
    return apply(color, subset=["Status"])


def report_tab(limit: float) -> None:
    runs = list_runs()
    if not runs:
        st.info("No report yet. Run a video to generate vehicle speeds and snapshots.")
        st.button("🔄 Refresh", key="refresh_report_empty", help="Reload the latest results")
        return

    names = [r.name for r in runs]
    if st.session_state.get("report_run") not in names:
        st.session_state["report_run"] = names[0]
    run_name = st.selectbox("Saved run", names, key="report_run",
                            format_func=lambda n: run_label(pl.RUNS_DIR / n),
                            help="Every processed video is kept in its own folder, newest first.")
    run_dir = pl.RUNS_DIR / run_name
    st.caption(f"Folder: `{run_dir.relative_to(pl.BASE_DIR)}` (CSV, snapshots and annotated video)")

    df = run_df(run_dir)
    if df.empty:
        st.info("This run has no finished vehicles yet.")
        st.button("🔄 Refresh", key="refresh_report_empty", help="Reload the latest results")
        return

    f1, f2, f3, f4 = st.columns([1.1, 1.1, 1, 1])
    statuses = f1.multiselect("Status", ["Overspeeding", "Normal", "Unknown"],
                              default=["Overspeeding", "Normal", "Unknown"])
    classes = sorted(df["class"].unique())
    class_sel = f2.multiselect("Vehicle class", classes, default=classes)
    query = f3.text_input("Search ID", placeholder="e.g. v_012")
    order = f4.selectbox("Sort", ["Log order", "Fastest first", "Slowest first"])

    view = df[df["status"].isin(statuses) & df["class"].isin(class_sel)]
    if query.strip():
        view = view[view["vehicle_id"].str.contains(query.strip(), case=False, regex=False)]
    if order == "Fastest first":
        view = view.sort_values("speed", ascending=False, na_position="last")
    elif order == "Slowest first":
        view = view.sort_values("speed", ascending=True, na_position="last")

    table_col, inspect_col = st.columns([0.62, 0.38], gap="large")

    with table_col:
        info_col, refresh_col = st.columns([0.76, 0.24], vertical_alignment="center")
        info_col.caption(f"{len(view)} of {len(df)} vehicles · `~` speeds are approximate (measured outside the ROI)")
        # Any button click reruns the script, which re-reads the latest results
        refresh_col.button("🔄 Refresh", key="refresh_report", help="Reload the latest results", **stretch())
        shown = view.rename(columns={
            "vehicle_id": "ID", "class": "Class", "entry_time": "Entry", "speed": "Speed (km/h)",
            "method": "Method", "status": "Status",
        })[["ID", "Class", "Entry", "Speed (km/h)", "Method", "Status"]]
        st.dataframe(
            style_status(shown), hide_index=True, height=420, **stretch(),
            column_config={"Speed (km/h)": st.column_config.NumberColumn(format="%.1f")},
        )

    with inspect_col:
        if view.empty:
            st.info("No vehicles match the filters.")
        else:
            chosen = st.selectbox("Inspect vehicle", view["vehicle_id"].tolist())
            row = view[view["vehicle_id"] == chosen].iloc[0]
            snap_path = run_dir / row["snapshot"] if row["snapshot"] else None
            if snap_path and snap_path.exists():
                st.image(str(snap_path), **stretch())
            else:
                st.warning("No snapshot available for this vehicle.")
            speed_txt = f"{row['speed']:.1f} km/h" if pd.notna(row["speed"]) else "N/A"
            st.markdown(
                f"**Class:** `{row['class']}` · **Entry:** `{row['entry_time']}`  \n"
                f"**Speed:** `{speed_txt}` ({row['method']}) · **Status:** `{row['status']}`"
            )

    st.markdown("---")
    c1, c2 = st.columns(2, gap="large")
    speeds = df["speed"].dropna()
    with c1:
        st.markdown("##### Speed distribution")
        if len(speeds) >= 2:
            top = max(float(speeds.max()), float(limit)) + 10
            bins = np.arange(0, top + 10, 10)
            counts, _ = np.histogram(speeds, bins=bins)
            hist = pd.DataFrame({"Vehicles": counts},
                                index=[f"{int(b)}-{int(b) + 10}" for b in bins[:-1]])
            st.bar_chart(hist)
            st.caption(f"Speed limit: {limit:.0f} km/h")
        else:
            st.caption("Not enough measured vehicles yet.")
    with c2:
        st.markdown("##### Vehicles by class")
        st.bar_chart(df["class"].value_counts().rename("Vehicles"))

    violations = df[df["status"] == "Overspeeding"].sort_values("speed", ascending=False)
    with st.expander(f"🚨 Violation gallery ({len(violations)})", expanded=len(violations) > 0):
        if violations.empty:
            st.caption("No overspeeding vehicles.")
        else:
            cols = st.columns(4)
            for i, (_, r) in enumerate(violations.head(12).iterrows()):
                p = run_dir / r["snapshot"] if r["snapshot"] else None
                with cols[i % 4]:
                    if p and p.exists():
                        st.image(str(p), caption=f"{r['vehicle_id']} · {r['speed']:.1f} km/h", **stretch())

    st.markdown("---")
    d1, d2, d3 = st.columns(3)
    d1.download_button("📥 Full report (CSV)", df[pl.CSV_FIELDS].to_csv(index=False).encode("utf-8"),
                       f"speed_report_{run_name}.csv", "text/csv", **stretch())
    d2.download_button("📥 Violations only (CSV)",
                       violations[pl.CSV_FIELDS].to_csv(index=False).encode("utf-8"),
                       f"violations_{run_name}.csv", "text/csv", disabled=violations.empty, **stretch())

    job: Job | None = st.session_state.get("job")
    still_writing = bool(job and job.run_dir == run_dir and not job.finished)
    video = None if still_writing else next(
        (p for p in (run_dir / "annotated_video.mp4", run_dir / "annotated_video.avi") if p.exists()), None)
    if video is not None:
        mime = "video/mp4" if video.suffix == ".mp4" else "video/x-msvideo"
        d3.download_button(f"📥 Annotated video ({video.suffix[1:].upper()})", video.read_bytes(),
                           video.name, mime, **stretch())


# ----------------------------------------------------------------------------
# Calibration tab
# ----------------------------------------------------------------------------
def init_cal_state(force: bool = False) -> None:
    if force or "cal_ready" not in st.session_state:
        data = pl.read_calibration_file()
        if data:
            src, w_m, l_m = data["src_norm"], data["road_width_m"], data["road_length_m"]
        else:
            src, w_m, l_m = pl.DEFAULT_SRC_NORM, pl.DEFAULT_ROAD_WIDTH_M, pl.DEFAULT_ROAD_LENGTH_M
        st.session_state.update(
            cal_xtl=float(src[0][0]), cal_ytop=float(src[0][1]),
            cal_xtr=float(src[1][0]), cal_xbr=float(src[2][0]), cal_ybot=float(src[2][1]),
            cal_xbl=float(src[3][0]), cal_w=float(w_m), cal_l=float(l_m), cal_ready=True,
        )


def draw_cal_preview(frame_rgb: np.ndarray, src_norm: list, width_m: float, length_m: float) -> np.ndarray:
    img = frame_rgb.copy()
    h, w = img.shape[:2]
    pts = (np.float32(src_norm) * np.float32([w, h]))
    pts_i = pts.astype(np.int32)

    overlay = img.copy()
    cv2.fillPoly(overlay, [pts_i], (255, 200, 0))
    img = cv2.addWeighted(overlay, 0.18, img, 0.82, 0)
    cv2.polylines(img, [pts_i], True, (255, 200, 0), 3, cv2.LINE_AA)

    # Guide lines equally spaced in REAL meters: they should bunch up toward the far end
    try:
        dst = np.float32([[0, 0], [width_m, 0], [width_m, length_m], [0, length_m]])
        h_inv = np.linalg.inv(cv2.getPerspectiveTransform(pts, dst))
        for k in range(1, 4):
            y_m = length_m * k / 4.0
            seg = np.float32([[[0, y_m], [width_m, y_m]]])
            a, b = cv2.perspectiveTransform(seg, h_inv)[0]
            cv2.line(img, tuple(int(v) for v in a), tuple(int(v) for v in b), (255, 255, 255), 1, cv2.LINE_AA)
    except (cv2.error, np.linalg.LinAlgError):
        pass

    for i, p in enumerate(pts_i):
        cv2.circle(img, (int(p[0]), int(p[1])), 9, (255, 60, 60), -1)
        cv2.putText(img, str(i + 1), (int(p[0]) + 12, int(p[1]) - 8), pl.FONT, 0.8, (255, 255, 255), 2, cv2.LINE_AA)
    return img


def calibration_tab(video_path: Path | None) -> None:
    init_cal_state()
    st.markdown("Align the quad with the **real road lines** (curbs / lane edges), so its sides converge "
                "toward the top like the road does. Then enter the real-world size of that quad.")

    if st.session_state.pop("cal_saved", False):
        st.success("calibration.json saved. New runs will use it.")
    if video_path is None:
        st.info("Select a video in the sidebar to preview the calibration on a real frame.")
        return

    pos = st.slider("Preview frame position", 0, 100, 10, format="%d%%")
    frame = grab_frame(str(video_path), video_path.stat().st_mtime, pos)
    if frame is None:
        st.error("Could not read a frame from this video.")
        return

    left, right = st.columns([0.62, 0.38], gap="large")

    with right:
        st.markdown("**Measuring rows** (height in frame)")
        r1, r2 = st.columns(2)
        r1.slider("Top row", 0.0, 1.0, step=0.005, key="cal_ytop")
        r2.slider("Bottom row", 0.0, 1.0, step=0.005, key="cal_ybot")
        st.markdown("**Left / right road lines** (position across the frame)")
        a, b = st.columns(2)
        a.slider("① Top-left x", -1.0, 2.0, step=0.005, key="cal_xtl")
        b.slider("② Top-right x", -1.0, 2.0, step=0.005, key="cal_xtr")
        c, d = st.columns(2)
        c.slider("④ Bottom-left x", -1.0, 2.0, step=0.005, key="cal_xbl")
        d.slider("③ Bottom-right x", -1.0, 2.0, step=0.005, key="cal_xbr")
        st.markdown("**Real-world size of the quad**")
        m1, m2 = st.columns(2)
        m1.number_input("Width (m)", 1.0, 100.0, step=0.5, key="cal_w")
        m2.number_input("Length (m)", 1.0, 200.0, step=0.5, key="cal_l")

    s = st.session_state
    src = [[s.cal_xtl, s.cal_ytop], [s.cal_xtr, s.cal_ytop], [s.cal_xbr, s.cal_ybot], [s.cal_xbl, s.cal_ybot]]
    valid = True
    top_w, bot_w = s.cal_xtr - s.cal_xtl, s.cal_xbr - s.cal_xbl

    with left:
        st.image(draw_cal_preview(frame, src, s.cal_w, s.cal_l), **stretch())
        st.caption("White lines are equally spaced in real meters. If your geometry is right they get "
                   "closer together toward the far end of the road.")

    with right:
        if s.cal_ytop >= s.cal_ybot - 0.02:
            st.error("Top row must be above the bottom row.")
            valid = False
        if top_w <= 0 or bot_w <= 0:
            st.error("Left lines must be left of the right lines.")
            valid = False
        if valid and top_w / bot_w > 0.85:
            st.warning("The road barely narrows toward the top, so near/far speeds will be inconsistent. "
                       "Align the sides with the real converging road lines.")
        save_col, reset_col = st.columns(2)
        if save_col.button("💾 Save calibration", type="primary", disabled=not valid, **stretch()):
            pl.save_calibration(src, s.cal_w, s.cal_l)
            st.session_state["cal_saved"] = True
            st.rerun()
        reset_col.button("↺ Reload saved", on_click=init_cal_state, kwargs={"force": True}, **stretch())

        with st.expander("How to get the real size right"):
            st.markdown(
                "- **Width**: lanes × lane width (usually 3.3 – 3.7 m), between your left and right lines.\n"
                "- **Length**: put the top row at the start of one lane dash and the bottom row at the start "
                "of another dash. Length = number of dash cycles × one cycle (dash + gap, commonly about "
                "12 m, but check your road).\n"
                "- Wrong meters scale **all** speeds up or down by the same factor."
            )


# ----------------------------------------------------------------------------
# Sidebar
# ----------------------------------------------------------------------------
def render_sidebar():
    sb = st.sidebar
    sb.markdown("## 🚦 Control Panel")

    sb.markdown("**1 · Video source**")
    source = sb.radio("Source", ["Upload", "videos/ folder"], horizontal=True, label_visibility="collapsed")
    video_path: Path | None = None
    if source == "Upload":
        uploaded = sb.file_uploader("Traffic video", type=[e.strip(".") for e in VIDEO_EXTS],
                                    label_visibility="collapsed")
        if uploaded is not None:
            video_path = materialize_upload(uploaded)
    else:
        folder = pl.BASE_DIR / "videos"
        names = sorted(p.name for p in folder.glob("*.*") if p.suffix.lower() in VIDEO_EXTS) if folder.exists() else []
        if names:
            video_path = folder / sb.selectbox("Video file", names, label_visibility="collapsed")
        else:
            sb.info("Put video files inside the videos/ folder.")
    if video_path is not None:
        info = probe_video(str(video_path), video_path.stat().st_mtime)
        sb.caption(f"{info['width']}×{info['height']} · {info['fps']:.0f} fps · {info['duration']:.0f}s")

    sb.markdown("**2 · Detection**")
    limit = sb.slider("Speed limit (km/h)", 20, 160, int(pl.SPEED_LIMIT_KMH), 5)
    conf = sb.slider("Detection confidence", 0.15, 0.80, float(pl.CONF_THRESH), 0.05)

    sb.markdown("**3 · Calibration**")
    cal = pl.read_calibration_file()
    if cal:
        sb.success("calibration.json loaded")
        default_w, default_l = float(cal["road_width_m"]), float(cal["road_length_m"])
    else:
        sb.warning("Default calibration (rough). Use the 🎯 Calibration tab for accurate speeds.")
        default_w, default_l = pl.DEFAULT_ROAD_WIDTH_M, pl.DEFAULT_ROAD_LENGTH_M
    override = sb.checkbox("Override road size for this run")
    c1, c2 = sb.columns(2)
    width_in = c1.number_input("Width (m)", 1.0, 100.0, default_w, 0.5, disabled=not override)
    length_in = c2.number_input("Length (m)", 1.0, 200.0, default_l, 0.5, disabled=not override)

    with sb.expander("Advanced"):
        far_fraction = st.slider("Ignore far part of the ROI", 0.0, 0.4, float(pl.FAR_FRACTION), 0.01)
        window_sec = st.slider("Speed window (s)", 0.3, 1.5, float(pl.WINDOW_SEC), 0.1)
        snap_y = st.slider("Snapshot zone starts at (frame height)", 0.4, 0.95, float(pl.SNAP_MIN_Y_FRAC), 0.05)
        debug = st.checkbox("Debug overlay (far line, rejection reasons)")

    job: Job | None = st.session_state.get("job")
    running = bool(job and not job.finished)
    b1, b2 = sb.columns(2)
    start = b1.button("▶ Start", type="primary", disabled=running or video_path is None, **stretch())
    stop = b2.button("⏹ Stop", disabled=not running, **stretch())

    settings = pl.Settings(
        speed_limit=float(limit), conf=float(conf), far_fraction=float(far_fraction),
        window_sec=float(window_sec), snap_min_y_frac=float(snap_y), show_debug=debug,
        road_width_m=float(width_in) if override else None,
        road_length_m=float(length_in) if override else None,
    )
    return video_path, settings, start, stop


def handle_actions(video_path: Path | None, settings: pl.Settings, start: bool, stop: bool) -> None:
    job: Job | None = st.session_state.get("job")
    if stop and job and not job.finished:
        job.stop_event.set()

    if start and video_path is not None and not (job and not job.finished):
        if not pl.MODEL_PATH.exists():
            st.sidebar.error(f"Model weights not found: {pl.MODEL_PATH}")
            return
        with st.spinner("Loading detection model…"):
            model = load_model(str(pl.MODEL_PATH))
        run_dir = pl.create_run_dir(video_path.name)
        new_job = Job(video_path.name, run_dir)
        st.session_state["report_run"] = run_dir.name
        new_job.thread = threading.Thread(target=run_job, args=(new_job, model, video_path, settings), daemon=True)
        st.session_state["job"] = new_job
        new_job.thread.start()


# ----------------------------------------------------------------------------
# Main
# ----------------------------------------------------------------------------
def main() -> None:
    st.markdown(CSS, unsafe_allow_html=True)
    video_path, settings, start, stop = render_sidebar()
    handle_actions(video_path, settings, start, stop)

    st.markdown('<div class="hero"><h1>🚦 Traffic Speed Control Room</h1></div>', unsafe_allow_html=True)

    tab_live, tab_report, tab_cal = st.tabs(["📡 Live monitor", "📊 Report & snapshots", "🎯 Calibration"])

    job: Job | None = st.session_state.get("job")
    running = bool(job and not job.finished)

    with tab_live:
        # Refresh every 0.5 s only while a job is running
        st.fragment(run_every=0.5 if running else None)(live_panel_body)()
    with tab_report:
        report_tab(settings.speed_limit)
    with tab_cal:
        calibration_tab(video_path)


if __name__ == "__main__":
    main()