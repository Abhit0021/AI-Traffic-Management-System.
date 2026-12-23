"""AI-Based Predictive and Adaptive Traffic Management System.

Python export of the executable cells in the Colab notebook.
For the intended interactive workflow (video upload, camera capture and rich
notebook output), run the notebook in Google Colab.
"""


# ===== Original notebook code cell 3 =====
import subprocess, sys
subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", "ultralytics==8.4.254", "lap>=0.5.12"])


# ===== Original notebook code cell 5 =====
import os, sys, math, json, time, shutil, base64, subprocess, html, warnings
from pathlib import Path
from datetime import datetime, timedelta
from collections import Counter, defaultdict

import numpy as np
import pandas as pd
import cv2
import joblib
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle, Circle, FancyBboxPatch
from IPython.display import display, HTML, Markdown, Image as IPImage
from sklearn.linear_model import LinearRegression
from sklearn.tree import DecisionTreeRegressor
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

try:
    import google.colab  # noqa: F401
    IN_COLAB = True
except ImportError:
    IN_COLAB = False
print("Running in Google Colab:", IN_COLAB)


# ===== Original notebook code cell 7 =====
PROJECT_NAME = "AI_Traffic_Management_System"

def get_base_dir():
    if IN_COLAB:
        try:
            from google.colab import drive
            drive.mount("/content/drive")
            return Path("/content/drive/MyDrive") / PROJECT_NAME, True
        except Exception as e:
            print(f"WARNING: Google Drive not connected ({e}).")
    print("WARNING: using LOCAL storage. It is NOT persistent in Colab: download your results before the session ends.")
    return Path.cwd() / PROJECT_NAME, False

BASE_DIR, DRIVE_OK = get_base_dir()
DIRS = {n: BASE_DIR / n for n in ["Images", "Processed_Images", "Dataset", "Results", "Models", "Reports", "Backups"]}
for d in DIRS.values():
    d.mkdir(parents=True, exist_ok=True)
print("Project folder:", BASE_DIR)


# ===== Original notebook code cell 9 =====
#@title Mode selection { run: "auto" }
OPERATING_MODE = "TESTING"  #@param ["TESTING", "COLLECTION"]
OPERATING_MODE = os.environ.get("TRAFFIC_MODE", OPERATING_MODE).upper()
assert OPERATING_MODE in ("TESTING", "COLLECTION"), "OPERATING_MODE must be TESTING or COLLECTION"
print("Selected mode:", OPERATING_MODE)


# ===== Original notebook code cell 10 =====
# ---------------- Detection and video ----------------
MODEL_PATH         = "yolov8n.pt"
CONF_THRESHOLD     = 0.30
VEHICLE_CLASSES    = {2: "Car", 3: "Motorcycle", 5: "Bus", 7: "Truck"}   # COCO IDs
VIDEO_PATH         = os.environ.get("TRAFFIC_VIDEO", "")  # leave empty to upload; or give a Drive path
FRAME_STRIDE       = 2       # process every Nth frame (higher = faster, weaker tracking)
MAX_SECONDS        = 180     # longest part of the video to process
WINDOW_SECONDS     = 10      # one traffic observation per time window
COUNT_LINE_AXIS    = "horizontal"   # "horizontal" for traffic moving up/down, "vertical" for left/right
COUNT_LINE_POS     = 0.55    # line position as a fraction of frame height (or width)
MIN_TRACK_FRAMES   = 3       # a track must appear in this many processed frames to count as a vehicle

# ---------------- Density (EXPERIMENTAL thresholds: calibrate on your own road) ----------------
LOW_MAX            = 5       # average vehicles visible in frame <= LOW_MAX            -> LOW
MEDIUM_MAX         = 15      # <= MEDIUM_MAX -> MEDIUM, above -> HIGH

# ---------------- Collection ----------------
CAPTURE_INTERVAL_MIN  = 10
COLLECTION_HOURS      = 48
ROLLING_WINDOW_HOURS  = 48
CAMERA_DEMO           = True   # True: a few quick captures into a SEPARATE demo file
DEMO_INTERVAL_SEC     = 10
DEMO_CAPTURES         = 3

# ---------------- Prediction ----------------
PREDICTION_HORIZON    = 1      # steps ahead (1 step = one window / capture interval)
MIN_REAL_SAMPLES      = 30     # fewer usable rows than this -> no ML claim on real data
RANDOM_SEED           = 42

# ---------------- Intersection and signals ----------------
APPROACHES         = ["North", "South", "East", "West"]
PHASES             = {"North-South": ["North", "South"], "East-West": ["East", "West"]}
OBSERVED_APPROACH  = "North"   # the approach your camera/video is looking at
# Demand in vehicles/hour for the OTHER approaches. None = simulated.
USER_DEMAND_VPH    = {"North": None, "South": None, "East": None, "West": None}
FIXED_GREEN        = {"North-South": 30, "East-West": 30}
YELLOW_SEC         = 3
ALL_RED_SEC        = 2
CYCLE_SEC          = 70        # same total cycle as the fixed plan, for a fair comparison
MIN_GREEN, MAX_GREEN = 10, 50
CURRENT_WEIGHT     = 0.6       # demand score = w*current + (1-w)*predicted
SAT_FLOW           = 0.5       # vehicles/second/approach while discharging (assumed, ~1800 veh/h)
STARTUP_LOST       = 2         # seconds lost at the start of each green
SIM_SECONDS        = 3600
SIM_SEEDS          = range(10) # results are averaged over these random arrival patterns

assert 2 * MIN_GREEN <= CYCLE_SEC - 2 * (YELLOW_SEC + ALL_RED_SEC), "Cycle too short for the minimum greens"
assert COUNT_LINE_AXIS in ("horizontal", "vertical") and OBSERVED_APPROACH in APPROACHES
RUN_ID = datetime.now().strftime("%Y%m%d_%H%M%S")
STATUS = {}
print("Configuration loaded. Run ID:", RUN_ID)


# ===== Original notebook code cell 12 =====
def flow_diagram(rows, title, ax):
    ax.set_title(title, fontweight="bold")
    n = len(rows)
    for i, text in enumerate(rows):
        y = n - i - 1
        ax.add_patch(FancyBboxPatch((0.05, y + 0.18), 0.9, 0.62, boxstyle="round,pad=0.02",
                                    fc="#e8f1fb", ec="#2b6cb0"))
        ax.text(0.5, y + 0.49, text, ha="center", va="center", fontsize=9, color="black")
        if i < n - 1:
            ax.annotate("", xy=(0.5, y - 0.19), xytext=(0.5, y + 0.15), arrowprops=dict(arrowstyle="->"))
    ax.set_xlim(0, 1); ax.set_ylim(0, n); ax.axis("off")

fig, axes = plt.subplots(1, 2, figsize=(12, 6))
flow_diagram(["Input layer: webcam snapshots / uploaded video",
              "Vision layer: YOLOv8n + ByteTrack (OpenCV)",
              "Data layer: CSV observations on Drive",
              "Intelligence layer: regression forecasting",
              "Decision layer: adaptive signal timing",
              "Evaluation layer: queue simulation + dashboard"], "System architecture", axes[0])
flow_diagram(["Capture / upload", "Detect and classify vehicles", "Count and estimate density",
              "Store and analyse observations", "Predict upcoming demand",
              "Allocate green time", "Compare with fixed-time control"], "Workflow", axes[1])
plt.tight_layout(); plt.show()


# ===== Original notebook code cell 14 =====
from ultralytics import YOLO

def load_model():
    try:
        return YOLO(MODEL_PATH)
    except Exception as e:
        raise RuntimeError(f"Could not load YOLO model '{MODEL_PATH}'. Check the internet connection, "
                           f"or upload yolov8n.pt and set MODEL_PATH to it. Details: {e}") from e

def density_label(vehicles_visible):
    if vehicles_visible <= LOW_MAX:
        return "LOW"
    return "MEDIUM" if vehicles_visible <= MEDIUM_MAX else "HIGH"

def detect_image(model, image):
    # image: BGR array. Returns (annotated image, counts dict)
    r = model.predict(image, conf=CONF_THRESHOLD, classes=list(VEHICLE_CLASSES), verbose=False)[0]
    counts = {name: 0 for name in VEHICLE_CLASSES.values()}
    for c in r.boxes.cls.cpu().numpy().astype(int):
        counts[VEHICLE_CLASSES[c]] += 1
    return r.plot(), counts

# A missing model stops the notebook here with a clear message.
_ = load_model()
print("YOLOv8n ready.")


# ===== Original notebook code cell 16 =====
BASE_COLUMNS = ["timestamp", "source_file", "car_count", "motorcycle_count", "bus_count", "truck_count",
                "total_count", "density", "hour", "day", "day_of_week", "mode"]
MAIN_CSV    = DIRS["Dataset"] / "traffic_48h.csv"
DEMO_CSV    = DIRS["Dataset"] / "demo_camera_observations.csv"
ARCHIVE_CSV = DIRS["Backups"] / "archive_observations.csv"

def read_observations(path):
    path = Path(path)
    if not path.exists() or path.stat().st_size == 0:
        return pd.DataFrame(columns=BASE_COLUMNS)
    try:
        df = pd.read_csv(path)
        missing = set(BASE_COLUMNS) - set(df.columns)
        if missing:
            raise ValueError(f"missing columns {sorted(missing)}")
        df["timestamp"] = pd.to_datetime(df["timestamp"], format="ISO8601")
    except Exception as e:
        bad = DIRS["Backups"] / f"corrupt_{RUN_ID}_{path.name}"
        shutil.copy(path, bad)
        raise RuntimeError(f"Cannot read {path}: {e}. A copy was saved to {bad}; fix or move the original.") from e
    return df

def write_csv(df, path):
    tmp = Path(str(path) + ".tmp")
    df.to_csv(tmp, index=False, date_format="%Y-%m-%dT%H:%M:%S")
    os.replace(tmp, path)

def make_row(ts, source, counts, total, density, mode):
    return {"timestamp": ts, "source_file": source,
            "car_count": counts["Car"], "motorcycle_count": counts["Motorcycle"],
            "bus_count": counts["Bus"], "truck_count": counts["Truck"],
            "total_count": total, "density": density, "hour": ts.hour, "day": ts.day,
            "day_of_week": ts.strftime("%A"), "mode": mode}

def merge_dedupe(old, new):
    frames = [f for f in (old, new) if len(f)]
    if not frames:
        return old
    df = pd.concat(frames, ignore_index=True)
    df["timestamp"] = pd.to_datetime(df["timestamp"], format="ISO8601")
    return df.drop_duplicates(subset="timestamp", keep="first").sort_values("timestamp").reset_index(drop=True)

def apply_rolling_window(df, now, hours=ROLLING_WINDOW_HOURS):
    cutoff = now - timedelta(hours=hours)
    return df[df["timestamp"] > cutoff].reset_index(drop=True), df[df["timestamp"] <= cutoff]

def append_primary(row):
    df = merge_dedupe(read_observations(MAIN_CSV), pd.DataFrame([row]))
    active, expired = apply_rolling_window(df, datetime.now())
    if len(expired):
        write_csv(merge_dedupe(read_observations(ARCHIVE_CSV), expired), ARCHIVE_CSV)
    write_csv(active, MAIN_CSV)


# ===== Original notebook code cell 18 =====
JS_CAPTURE = '''
async function snap() {
  const stream = await navigator.mediaDevices.getUserMedia({video: true});
  try {
    const video = document.createElement('video');
    video.srcObject = stream;
    await video.play();
    await new Promise(r => setTimeout(r, 1500));   // let exposure settle
    const c = document.createElement('canvas');
    c.width = video.videoWidth; c.height = video.videoHeight;
    c.getContext('2d').drawImage(video, 0, 0);
    return c.toDataURL('image/jpeg', 0.92);
  } finally {
    stream.getTracks().forEach(t => t.stop());
  }
}
'''

def capture_frame():
    if IN_COLAB:
        from google.colab.output import eval_js
        from IPython.display import Javascript
        display(Javascript(JS_CAPTURE))
        data = eval_js("snap()", timeout_sec=60)
        frame = cv2.imdecode(np.frombuffer(base64.b64decode(data.split(",")[1]), np.uint8), cv2.IMREAD_COLOR)
    else:  # local computer / edge device
        cap = cv2.VideoCapture(0)
        try:
            if not cap.isOpened():
                raise RuntimeError("No webcam found or permission denied.")
            for _ in range(10):
                ok, frame = cap.read()
            if not ok:
                frame = None
        finally:
            cap.release()
    if frame is None:
        raise RuntimeError("Captured image is empty or corrupted.")
    return frame

def slot_start(ts, seconds):
    midnight = ts.replace(hour=0, minute=0, second=0, microsecond=0)
    return midnight + timedelta(seconds=int((ts - midnight).total_seconds() // seconds) * seconds)

def collect(model, hours=COLLECTION_HOURS, demo=CAMERA_DEMO):
    interval = DEMO_INTERVAL_SEC if demo else CAPTURE_INTERVAL_MIN * 60
    target = DEMO_CSV if demo else MAIN_CSV
    start = datetime.now()
    end = start + timedelta(hours=hours)
    taken = failures = 0
    try:
        while datetime.now() < end and not (demo and taken >= DEMO_CAPTURES):
            slot = slot_start(datetime.now(), interval)
            existing = read_observations(target)
            if not (existing["timestamp"] == slot).any():
                try:
                    frame = capture_frame()
                    name = f"{'demo' if demo else 'cam'}_{datetime.now():%Y%m%d_%H%M%S}.jpg"
                    annotated, counts = detect_image(model, frame)
                    if not (cv2.imwrite(str(DIRS["Images"] / name), frame) and
                            cv2.imwrite(str(DIRS["Processed_Images"] / name), annotated)):
                        raise IOError("Could not save the image files.")
                    total = sum(counts.values())
                    row = make_row(slot, name, counts, total, density_label(total), "DEMO" if demo else "MAIN")
                    if demo:
                        write_csv(merge_dedupe(existing, pd.DataFrame([row])), DEMO_CSV)
                    else:
                        append_primary(row)
                    taken += 1; failures = 0
                    print(f"[{slot:%Y-%m-%d %H:%M:%S}] {total} vehicles ({row['density']}) -> {name}")
                    display(IPImage(data=cv2.imencode(".jpg", annotated)[1].tobytes(), width=480))
                except Exception as e:
                    failures += 1
                    print(f"CAPTURE FAILED: {e}")
                    if failures >= 3:
                        raise RuntimeError("Three consecutive capture failures. Check webcam permission.") from e
                    time.sleep(5)
                    continue
            if demo and taken >= DEMO_CAPTURES:
                break
            nxt = slot + timedelta(seconds=interval)
            time.sleep(max(0, (min(nxt, end) - datetime.now()).total_seconds()))
    except KeyboardInterrupt:
        print("Interrupted. Saved observations are kept; run again to resume.")
    print(f"{taken} new observation(s) saved to {target}")

if OPERATING_MODE == "COLLECTION":
    try:
        collect(load_model())
        STATUS["collection"] = "OK"
    except Exception as e:
        STATUS["collection"] = f"FAILED: {e}"
        print("COLLECTION FAILED:", e)
else:
    print("Skipped: TESTING mode selected.")


# ===== Original notebook code cell 20 =====
SUPPORTED = {".mp4", ".avi", ".mov", ".mkv", ".webm", ".m4v"}
VIDEO_RECORDED_AT = ""   # optional, e.g. "2026-12-20 18:00"; otherwise window clock times are only nominal
TEST_RESULTS = DIRS["Results"] / "testing" / RUN_ID
TEST_REPORTS = DIRS["Reports"] / RUN_ID
TEST_DATA    = DIRS["Dataset"] / "testing"
video_info, VIDEO_RESULT = None, None

def banner(text, ok=True):
    color = "#1b7f3b" if ok else "#b42318"
    display(HTML(f'<div style="background:{color};color:#fff;padding:10px 14px;border-radius:6px;'
                 f'font-weight:600">{html.escape(text)}</div>'))

def probe_video(path):
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(f"Video not found: {path}")
    if path.suffix.lower() not in SUPPORTED:
        raise ValueError(f"Unsupported format '{path.suffix}'. Use one of {sorted(SUPPORTED)}.")
    cap = cv2.VideoCapture(str(path))
    try:
        ok, _ = cap.read() if cap.isOpened() else (False, None)
        if not ok:
            raise ValueError("The file is not a readable video (corrupted or unsupported codec).")
        fps = cap.get(cv2.CAP_PROP_FPS)
        if not fps or fps <= 0 or fps > 240:
            print("WARNING: invalid frame rate in file; assuming 25 fps.")
            fps = 25.0
        frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        return {"path": path, "name": path.name, "fps": fps, "frames": frames,
                "duration": frames / fps if frames > 0 else None,
                "width": int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)),
                "height": int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))}
    finally:
        cap.release()

def to_h264(src, dst, max_seconds=None):
    cmd = ["ffmpeg", "-y", "-loglevel", "error", "-i", str(src)]
    if max_seconds:
        cmd += ["-t", str(max_seconds)]
    cmd += ["-vf", "scale='min(960,iw)':-2", "-vcodec", "libx264", "-pix_fmt", "yuv420p", "-an", str(dst)]
    try:
        subprocess.run(cmd, check=True, capture_output=True)
        return True
    except (subprocess.CalledProcessError, FileNotFoundError) as e:
        print("Could not convert video for browser playback:", e)
        return False

def show_video(path, limit_mb=40):
    size = Path(path).stat().st_size / 1e6
    if size > limit_mb:
        print(f"Video is {size:.0f} MB, too large to embed. Open it from: {path}")
        return
    data = base64.b64encode(Path(path).read_bytes()).decode()
    display(HTML(f'<video width="720" controls><source src="data:video/mp4;base64,{data}" type="video/mp4"></video>'))

if OPERATING_MODE == "TESTING":
    for d in (TEST_RESULTS, TEST_REPORTS, TEST_DATA):
        d.mkdir(parents=True, exist_ok=True)
    try:
        if VIDEO_PATH:
            chosen = VIDEO_PATH
        elif IN_COLAB:
            from google.colab import files
            uploaded = files.upload()
            if not uploaded:
                raise ValueError("No video was uploaded. Run this cell again and choose a file.")
            chosen = list(uploaded)[0]
        else:
            raise ValueError("Set VIDEO_PATH to a video file (upload widget is only available in Colab).")
        video_info = probe_video(chosen)
        dur = f"{video_info['duration']:.1f} s" if video_info["duration"] else "unknown"
        display(pd.DataFrame({"Property": ["File name", "Duration", "Resolution", "Frame rate", "Status"],
                              "Value": [video_info["name"], dur, f"{video_info['width']} x {video_info['height']}",
                                        f"{video_info['fps']:.2f} fps", "Loaded"]}).style.hide(axis="index"))
        preview = TEST_RESULTS / "input_preview.mp4"
        if to_h264(video_info["path"], preview, max_seconds=60):
            print("Input video (preview, first 60 s at most):")
            show_video(preview)
        STATUS["video_input"] = "OK"
    except Exception as e:
        video_info = None
        STATUS["video_input"] = f"FAILED: {e}"
        banner(f"VIDEO INPUT FAILED: {e}", ok=False)


# ===== Original notebook code cell 22 =====
def process_video(info):
    model = load_model()      # a fresh model resets tracker state
    cap = cv2.VideoCapture(str(info["path"]))
    W, H, fps = info["width"], info["height"], info["fps"]
    horizontal = COUNT_LINE_AXIS == "horizontal"
    line_px = int((H if horizontal else W) * COUNT_LINE_POS)
    raw_out = Path("/tmp") / f"annotated_{RUN_ID}.mp4"
    writer = cv2.VideoWriter(str(raw_out), cv2.VideoWriter_fourcc(*"mp4v"), fps / FRAME_STRIDE, (W, H))
    if not writer.isOpened():
        cap.release()
        raise RuntimeError("Could not create the output video.")
    tracks, frame_rows = {}, []
    tracking_ok, tracking_error = True, None
    idx = processed = 0
    limit = int(MAX_SECONDS * fps)
    truncated = False
    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            if idx >= limit:
                truncated = True
                break
            if idx % FRAME_STRIDE:
                idx += 1
                continue
            t = idx / fps
            kw = dict(conf=CONF_THRESHOLD, classes=list(VEHICLE_CLASSES), verbose=False)
            if tracking_ok:
                try:
                    r = model.track(frame, persist=True, tracker="bytetrack.yaml", **kw)[0]
                except Exception as e:
                    tracking_ok, tracking_error = False, str(e)
                    print("WARNING: tracking failed, continuing with detection only:", e)
                    model = load_model()
            if not tracking_ok:
                r = model.predict(frame, **kw)[0]
            cls = r.boxes.cls.cpu().numpy().astype(int)
            conf = r.boxes.conf.cpu().numpy()
            xyxy = r.boxes.xyxy.cpu().numpy()
            row = {"time_s": t, **{n: 0 for n in VEHICLE_CLASSES.values()}}
            for c in cls:
                row[VEHICLE_CLASSES[c]] += 1
            frame_rows.append(row)
            if tracking_ok and r.boxes.id is not None:
                for tid, c, p, box in zip(r.boxes.id.cpu().numpy().astype(int), cls, conf, xyxy):
                    tr = tracks.setdefault(int(tid), {"frames": 0, "votes": Counter(), "first_t": t,
                                                      "side": None, "cross_t": None})
                    tr["frames"] += 1
                    tr["votes"][VEHICLE_CLASSES[c]] += float(p)
                    centre = (box[1] + box[3]) / 2 if horizontal else (box[0] + box[2]) / 2
                    side = bool(centre > line_px)
                    if tr["side"] is not None and side != tr["side"] and tr["cross_t"] is None:
                        tr["cross_t"] = t
                    tr["side"] = side
            out = r.plot()
            p1, p2 = ((0, line_px), (W, line_px)) if horizontal else ((line_px, 0), (line_px, H))
            cv2.line(out, p1, p2, (0, 255, 255), 2)
            crossed = sum(1 for v in tracks.values() if v["cross_t"] is not None and v["frames"] >= MIN_TRACK_FRAMES)
            label = f"In frame: {len(cls)}   Line crossings: {crossed if tracking_ok else 'n/a'}"
            cv2.putText(out, label, (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 0), 4)
            cv2.putText(out, label, (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)
            writer.write(out)
            processed += 1
            idx += 1
            if processed % 100 == 0:
                print(f"  processed {processed} frames ({t:.0f} s of video)")
    finally:
        cap.release()
        writer.release()
    if processed == 0:
        raise RuntimeError("No frames could be processed.")
    final_out = TEST_RESULTS / "annotated_video.mp4"
    if not to_h264(raw_out, final_out):
        shutil.copy(raw_out, final_out)
    raw_out.unlink(missing_ok=True)

    names = list(VEHICLE_CLASSES.values())
    confirmed = {i: v for i, v in tracks.items() if v["frames"] >= MIN_TRACK_FRAMES}
    for v in confirmed.values():
        v["class"] = v["votes"].most_common(1)[0][0]
    fdf = pd.DataFrame(frame_rows)
    fdf["total_visible"] = fdf[names].sum(axis=1)
    return {"frames": fdf, "tracks": confirmed, "tracking_ok": tracking_ok, "tracking_error": tracking_error,
            "processed": processed, "duration": idx / fps, "truncated": truncated, "output": final_out}

if OPERATING_MODE == "TESTING" and video_info:
    try:
        VIDEO_RESULT = process_video(video_info)
        STATUS["video_processing"] = "OK"
        STATUS["tracking"] = "OK" if VIDEO_RESULT["tracking_ok"] else f"FAILED: {VIDEO_RESULT['tracking_error']}"
        banner(f"Processed {VIDEO_RESULT['processed']} frames successfully.")
        if VIDEO_RESULT["truncated"]:
            print(f"NOTE: only the first {MAX_SECONDS} s were processed (MAX_SECONDS).")
        if VIDEO_RESULT["frames"]["total_visible"].sum() == 0:
            banner("No vehicles were detected. Check the footage or lower CONF_THRESHOLD.", ok=False)
        show_video(VIDEO_RESULT["output"])
    except Exception as e:
        VIDEO_RESULT = None
        STATUS["video_processing"] = f"FAILED: {e}"
        banner(f"VIDEO PROCESSING FAILED: {e}", ok=False)


# ===== Original notebook code cell 24 =====
NAMES = list(VEHICLE_CLASSES.values())
observations = count_table = None
observed = {}

def build_observations(res):
    fdf, tracks = res["frames"].copy(), res["tracks"]
    start = pd.to_datetime(VIDEO_RECORDED_AT).to_pydatetime() if VIDEO_RECORDED_AT else datetime.now().replace(microsecond=0)
    fdf["window"] = (fdf["time_s"] // WINDOW_SECONDS).astype(int)
    rows = []
    for w, g in fdf.groupby("window"):
        a, b = w * WINDOW_SECONDS, min((w + 1) * WINDOW_SECONDS, res["duration"])
        means = {n: round(float(g[n].mean()), 2) for n in NAMES}
        total = round(float(g["total_visible"].mean()), 2)
        row = make_row(start + timedelta(seconds=int(a)), video_info["name"], means, total, density_label(total), "TESTING")
        row.update(window_start_s=a, window_seconds=round(b - a, 2), peak_visible=int(g["total_visible"].max()),
                   new_unique=sum(a <= v["first_t"] < b for v in tracks.values()) if res["tracking_ok"] else np.nan,
                   line_crossings=sum(v["cross_t"] is not None and a <= v["cross_t"] < b for v in tracks.values())
                                  if res["tracking_ok"] else np.nan,
                   clock_source="user" if VIDEO_RECORDED_AT else "nominal (processing time)")
        rows.append(row)
    return pd.DataFrame(rows)

if VIDEO_RESULT:
    observations = build_observations(VIDEO_RESULT)
    write_csv(observations, TEST_DATA / f"testing_observations_{RUN_ID}.csv")
    fdf, tracks, tok = VIDEO_RESULT["frames"], VIDEO_RESULT["tracks"], VIDEO_RESULT["tracking_ok"]
    uniq = Counter(v["class"] for v in tracks.values())
    cross = Counter(v["class"] for v in tracks.values() if v["cross_t"] is not None)
    count_table = pd.DataFrame({
        "Vehicle category": NAMES,
        "Unique tracked": [uniq[n] if tok else "n/a" for n in NAMES],
        "Line crossings": [cross[n] if tok else "n/a" for n in NAMES],
        "Peak in one frame": [int(fdf[n].max()) for n in NAMES],
        "Accumulated detections (NOT vehicles)": [int(fdf[n].sum()) for n in NAMES]})
    count_table.loc[len(count_table)] = ["Total", len(tracks) if tok else "n/a", sum(cross.values()) if tok else "n/a",
                                         int(fdf["total_visible"].max()), int(fdf["total_visible"].sum())]
    count_table.to_csv(TEST_RESULTS / "vehicle_counts.csv", index=False)
    display(count_table.style.hide(axis="index"))

    avg = float(fdf["total_visible"].mean())
    observed.update(avg_visible=avg, density=density_label(avg), unique=len(tracks) if tok else None,
                    crossings=sum(cross.values()) if tok else None)
    display(Markdown(f"**Current traffic density: {observed['density']}** "
                     f"(average {avg:.1f} vehicles visible). Thresholds are experimental, not road capacity."))
    cols = ["window_start_s", "car_count", "motorcycle_count", "bus_count", "truck_count",
            "total_count", "new_unique", "line_crossings", "density"]
    display(observations[cols].style.hide(axis="index").format(precision=2))

    fig, ax = plt.subplots(1, 3, figsize=(16, 4))
    ax[0].plot(fdf["time_s"], fdf["total_visible"], lw=1, label="per frame")
    ax[0].step(observations["window_start_s"], observations["total_count"], where="post", label="window average")
    ax[0].axhline(LOW_MAX, ls=":", c="green"); ax[0].axhline(MEDIUM_MAX, ls=":", c="red")
    ax[0].set(title="Vehicles visible over time", xlabel="seconds", ylabel="vehicles"); ax[0].legend()
    shares = [uniq[n] if tok else fdf[n].mean() for n in NAMES]
    ax[1].bar(NAMES, shares)
    ax[1].set_title("Category distribution (unique tracked)" if tok else "Average visible by category")
    ax[2].bar(observations["density"].value_counts().reindex(["LOW", "MEDIUM", "HIGH"], fill_value=0).index,
              observations["density"].value_counts().reindex(["LOW", "MEDIUM", "HIGH"], fill_value=0).values,
              color=["#2f9e44", "#f59f00", "#e03131"])
    ax[2].set_title("Observation windows per density level")
    plt.tight_layout(); plt.savefig(TEST_RESULTS / "traffic_observations.png", dpi=120); plt.show()


# ===== Original notebook code cell 26 =====
def regular_series(df, freq_seconds):
    s = df.drop_duplicates("timestamp").set_index("timestamp")["total_count"].astype(float).sort_index()
    return s.resample(f"{freq_seconds}s").mean()      # gaps stay NaN (no invented values)

def make_features(s):
    hod = (s.index.hour + s.index.minute / 60) * 2 * np.pi / 24
    return pd.DataFrame({"current": s, "lag1": s.shift(1), "lag2": s.shift(2), "roll3": s.rolling(3).mean(),
                         "hour_sin": np.sin(hod), "hour_cos": np.cos(hod)}, index=s.index)

def scores(y, p):
    mse = mean_squared_error(y, p)
    return {"MAE": mean_absolute_error(y, p), "MSE": mse, "RMSE": math.sqrt(mse),
            "R2": r2_score(y, p) if len(y) >= 10 and np.ptp(y) > 0 else np.nan}

def candidates():
    return {"Linear Regression": LinearRegression(),
            "Decision Tree": DecisionTreeRegressor(max_depth=4, min_samples_leaf=5, random_state=RANDOM_SEED),
            "Random Forest": RandomForestRegressor(n_estimators=100, min_samples_leaf=3, random_state=RANDOM_SEED),
            "Gradient Boosting": GradientBoostingRegressor(n_estimators=100, max_depth=2, learning_rate=0.05,
                                                           random_state=RANDOM_SEED)}

def train_compare(series, horizon, label, save_name):
    data = make_features(series)
    data["target"] = series.shift(-horizon)
    data = data.dropna()
    n = len(data)
    if n < MIN_REAL_SAMPLES:
        raise ValueError(f"Insufficient data: {n} usable rows, at least {MIN_REAL_SAMPLES} needed.")
    i_val, i_test = int(n * 0.6), int(n * 0.8)
    train, val = data.iloc[:i_val - horizon], data.iloc[i_val:i_test - horizon]
    trainval, test = data.iloc[:i_test - horizon], data.iloc[i_test:]
    X = [c for c in data.columns if c != "target"]
    val_rmse = {k: scores(val.target, m.fit(train[X], train.target).predict(val[X]))["RMSE"]
                for k, m in candidates().items()}
    best = min(val_rmse, key=val_rmse.get)
    fitted = {k: m.fit(trainval[X], trainval.target) for k, m in candidates().items()}
    preds = {k: m.predict(test[X]) for k, m in fitted.items()}
    table = pd.DataFrame([{"Model": k, "Validation RMSE": val_rmse[k], **scores(test.target, preds[k])} for k in fitted])
    table.loc[len(table)] = {"Model": "Naive baseline (next = current)", "Validation RMSE":
                             scores(val.target, val.current)["RMSE"], **scores(test.target, test.current)}
    path = DIRS["Models"] / save_name
    joblib.dump({"model": fitted[best], "features": X, "horizon": horizon, "data": label}, path)

    display(Markdown(f"**Data used: {label}** | rows: {n} | selected on validation: **{best}**"))
    display(table.style.hide(axis="index").format(precision=3, na_rep="n/a"))
    fig, ax = plt.subplots(1, 2, figsize=(15, 4))
    ax[0].bar(table["Model"], table["RMSE"]); ax[0].set_title("Test RMSE (lower is better)")
    ax[0].tick_params(axis="x", rotation=30)
    when = test.index[:150] + horizon * pd.Timedelta(series.index.freq)
    ax[1].plot(when, test.target.iloc[:150], label="actual"); ax[1].plot(when, preds[best][:150], label=f"predicted ({best})")
    ax[1].set_title(f"Historical vs predicted: {label}"); ax[1].legend(); ax[1].tick_params(axis="x", rotation=30)
    plt.tight_layout(); plt.savefig(DIRS["Results"] / f"prediction_{Path(save_name).stem}_{RUN_ID}.png", dpi=120); plt.show()
    beats = table.RMSE.iloc[list(fitted).index(best)] < table.RMSE.iloc[-1]
    if not beats:
        print("NOTE: the selected model does NOT beat the naive baseline on the test data.")
    return {"model": fitted[best], "name": best, "features": X, "table": table, "label": label, "beats_naive": beats}

def predict_next(bundle, series):
    row = make_features(series).iloc[[-1]][bundle["features"]]
    if row.isna().any().any():
        raise ValueError("The latest observations have gaps; cannot build prediction features.")
    return max(0.0, float(bundle["model"].predict(row)[0]))

def simulated_series(seed, periods=7 * 144):
    # SIMULATED relative demand index (mean about 1) at 10-minute steps. Not measured data.
    rng = np.random.default_rng(seed)
    idx = pd.date_range(end=pd.Timestamp.now().floor("10min"), periods=periods, freq="10min")
    h = (idx.hour + idx.minute / 60).to_numpy()
    profile = 0.45 + 0.55 * ((h > 6) & (h < 22)) + 0.7 * np.exp(-((h - 9) ** 2) / 3) + 0.8 * np.exp(-((h - 18) ** 2) / 4)
    noise = np.zeros(periods)
    for i in range(1, periods):
        noise[i] = 0.6 * noise[i - 1] + rng.normal(0, 0.08)
    s = pd.Series(np.clip(profile * (1 + noise), 0.05, None), index=idx)
    return s / s.mean()

sim_bundle = real_bundle = None
try:
    print("CONTROLLED SIMULATION (used for approaches that have no real history)")
    sim_bundle = train_compare(simulated_series(RANDOM_SEED), PREDICTION_HORIZON,
                               "SIMULATED demand index", "simulation_model.joblib")
    STATUS["prediction_simulation"] = "OK"
except Exception as e:
    STATUS["prediction_simulation"] = f"FAILED: {e}"
    banner(f"PREDICTION TRAINING FAILED: {e}", ok=False)

if OPERATING_MODE == "COLLECTION":
    try:
        main = read_observations(MAIN_CSV)
        if main.empty:
            print("No primary data yet (demo captures are kept separate).")
        else:
            main.plot(x="timestamp", y="total_count", figsize=(12, 3), title="Primary dataset: vehicles per snapshot")
            plt.show()
            display(main[["car_count", "motorcycle_count", "bus_count", "truck_count"]].sum().to_frame("snapshot detections"))
            display(main["density"].value_counts().to_frame("observations"))
            step = CAPTURE_INTERVAL_MIN * 60
            series = regular_series(main, step)
            real_bundle = train_compare(series, PREDICTION_HORIZON, "REAL camera observations", "main_model.joblib")
            nxt = predict_next(real_bundle, series)
            print(f"Latest measured: {series.iloc[-1]:.0f} | predicted {PREDICTION_HORIZON * CAPTURE_INTERVAL_MIN} "
                  f"min ahead: {nxt:.1f} ({density_label(nxt)}) using {real_bundle['name']}")
    except Exception as e:
        print("Real-data prediction not available:", e)


# ===== Original notebook code cell 28 =====
demand_table = None

def observed_flow():
    # returns (current veh/h, predicted veh/h, basis, method, horizon text), or None
    if not VIDEO_RESULT or not VIDEO_RESULT["tracking_ok"]:
        return None
    col, basis = ("line_crossings", "line crossings") if observed["crossings"] else ("new_unique", "tracked IDs (no line crossings)")
    flow = observations[col] / observations["window_seconds"].clip(lower=0.1) * 3600
    full = observations["window_seconds"] >= 0.5 * WINDOW_SECONDS
    total = observed["crossings"] or observed["unique"]
    current = total / VIDEO_RESULT["duration"] * 3600
    series = pd.Series(flow[full].values, index=pd.date_range(observations["timestamp"].iloc[0],
                       periods=int(full.sum()), freq=f"{WINDOW_SECONDS}s"))
    horizon = f"{PREDICTION_HORIZON * WINDOW_SECONDS} s"
    try:
        bundle = train_compare(series, PREDICTION_HORIZON, "REAL video windows (one short clip)", "video_model.joblib")
        return current, predict_next(bundle, series), basis, bundle["name"], horizon
    except ValueError as e:
        print("No ML model for the video data:", e)
        pred = float(series.tail(3).mean()) if len(series) else current
        return current, pred, basis, "3-window moving average (not ML)", "next window"

def approach_demand():
    rng = np.random.default_rng(RANDOM_SEED)
    obs = observed_flow()
    rows = []
    for k, a in enumerate(APPROACHES):
        entered = USER_DEMAND_VPH.get(a)
        if a == OBSERVED_APPROACH and obs:
            cur, pred, basis, method, horizon = obs
            source = f"VIDEO ({basis})"
        else:
            cur = float(entered) if entered is not None else float(rng.integers(150, 700))
            if cur < 0:
                raise ValueError("Demand cannot be negative.")
            source = "USER-ENTERED" if entered is not None else "SIMULATED"
            if sim_bundle:
                hist = simulated_series(RANDOM_SEED + k + 1)
                pred = cur * predict_next(sim_bundle, hist) / hist.iloc[-1]
                method = f"{sim_bundle['name']} on simulated history"
                horizon = f"{PREDICTION_HORIZON * 10} min (simulated)"
            else:
                pred, method, horizon = cur, "none (prediction failed)", "n/a"
        if a == OBSERVED_APPROACH and observed:
            density = observed["density"]        # measured from vehicles visible
            vis = observed["avg_visible"]
            pred_density = density_label(vis * pred / cur) if cur > 0 else density
        else:
            # rough equivalent queue for a 30 s arrival period, only to label simulated demand
            density, pred_density = density_label(cur * 30 / 3600), density_label(pred * 30 / 3600)
        rows.append({"Approach": a, "Source": source, "Current (veh/h)": round(cur), "Predicted (veh/h)": round(pred),
                     "Current density": density, "Predicted density": pred_density,
                     "Horizon": horizon, "Method": method})
    return pd.DataFrame(rows)

if OPERATING_MODE == "TESTING" and not VIDEO_RESULT:
    STATUS["approach_prediction"] = "SKIPPED: no processed video"
    print("Skipped: no video was processed.")
elif OPERATING_MODE == "TESTING":
    try:
        demand_table = approach_demand()
        demand_table.to_csv(TEST_RESULTS / "approach_demand.csv", index=False)
        display(demand_table.style.hide(axis="index"))
        ax = demand_table.set_index("Approach")[["Current (veh/h)", "Predicted (veh/h)"]].plot.bar(figsize=(9, 3.5), rot=0)
        ax.set_title(f"Current vs predicted demand ({OBSERVED_APPROACH}: video if available; others simulated/user)")
        plt.tight_layout(); plt.savefig(TEST_RESULTS / "demand_prediction.png", dpi=120); plt.show()
        if VIDEO_RESULT and VIDEO_RESULT["duration"] < 60:
            print("WARNING: clip is under 60 s, so the hourly flow is a rough extrapolation.")
        if not VIDEO_RESULT or not VIDEO_RESULT["tracking_ok"]:
            banner(f"No video-derived flow: the {OBSERVED_APPROACH} value is NOT from your video.", ok=False)
        STATUS["approach_prediction"] = "OK"
    except Exception as e:
        demand_table = None
        STATUS["approach_prediction"] = f"FAILED: {e}"
        banner(f"PREDICTION FAILED: {e}", ok=False)


# ===== Original notebook code cell 30 =====
assert len(PHASES) == 2, "This allocator is written for two phases."
PHASE_NAMES = list(PHASES)
LOST = YELLOW_SEC + ALL_RED_SEC

def phase_scores(current, predicted):
    return {p: max(CURRENT_WEIGHT * current[a] + (1 - CURRENT_WEIGHT) * predicted[a] for a in m)
            for p, m in PHASES.items()}

def allocate_green(sc):
    G = CYCLE_SEC - len(PHASES) * LOST
    a, b = PHASE_NAMES
    total = sc[a] + sc[b]
    share = sc[a] / total if total > 0 else 0.5
    lo, hi = max(MIN_GREEN, G - MAX_GREEN), min(MAX_GREEN, G - MIN_GREEN)
    if lo > hi:                                  # cycle longer than both maxima allow
        return {a: MAX_GREEN, b: MAX_GREEN}
    g = int(round(min(max(MIN_GREEN + (G - 2 * MIN_GREEN) * share, lo), hi)))
    return {a: g, b: int(G - g)}

class FixedController:
    name = "Fixed-time"
    def greens(self):
        return dict(FIXED_GREEN)
    def observe(self, counts, seconds):
        pass

class AdaptiveController:
    # Reactive: re-estimates demand after every cycle from arrivals already measured (never future ones).
    name = "Predictive adaptive"
    def __init__(self, prior=300.0, alpha=0.35):
        self.alpha = alpha
        self.level = {a: prior for a in APPROACHES}
        self.pred = dict(self.level)
    def greens(self):
        return allocate_green(phase_scores(self.level, self.pred))
    def observe(self, counts, seconds):
        for a in APPROACHES:
            old = self.level[a]
            self.level[a] = self.alpha * counts[a] * 3600 / seconds + (1 - self.alpha) * old
            self.pred[a] = max(0.0, self.level[a] + (self.level[a] - old))   # short-term trend forecast

def draw_intersection(table, greens, ax):
    ax.add_patch(Rectangle((-10, -2), 20, 4, color="#666")); ax.add_patch(Rectangle((-2, -10), 4, 20, color="#666"))
    pos = {"North": (0, 7), "South": (0, -7), "East": (7, 0), "West": (-7, 0)}
    info = table.set_index("Approach")
    for a, (x, y) in pos.items():
        r = info.loc[a]
        phase = next(p for p, m in PHASES.items() if a in m)
        kind = r["Source"].split()[0]
        ax.text(x, y, f"{a.upper()} [{kind}]\n{r['Current (veh/h)']} veh/h\npred. {r['Predicted (veh/h)']}\ngreen {greens[phase]} s",
                ha="center", va="center", fontsize=9, color="black",
                bbox=dict(fc="#d3f9d8" if kind == "VIDEO" else "#fff3bf", ec="black", boxstyle="round"))
    for x, y in [(2.6, 2.6), (-2.6, -2.6), (2.6, -2.6), (-2.6, 2.6)]:
        ax.add_patch(Circle((x, y), 0.45, color="#e03131"))
    ax.set(xlim=(-10, 10), ylim=(-10, 10), aspect="equal", title="Four-way intersection (simulation)")
    ax.axis("off")

signal_table = recommended = None
if OPERATING_MODE == "TESTING" and demand_table is not None:
    cur = dict(zip(demand_table["Approach"], demand_table["Current (veh/h)"]))
    pred = dict(zip(demand_table["Approach"], demand_table["Predicted (veh/h)"]))
    sc = phase_scores(cur, pred)
    recommended = allocate_green(sc)
    signal_table = pd.DataFrame([{"Phase": p,
        "Critical current demand (veh/h)": max(cur[a] for a in m),
        "Critical predicted demand (veh/h)": max(pred[a] for a in m),
        "Demand score": round(sc[p], 1), "Fixed green (s)": FIXED_GREEN[p],
        "Adaptive green (s)": recommended[p], "Yellow (s)": YELLOW_SEC, "All-red (s)": ALL_RED_SEC}
        for p, m in PHASES.items()])
    signal_table.to_csv(TEST_RESULTS / "signal_timings.csv", index=False)
    fig, ax = plt.subplots(figsize=(7, 7))
    draw_intersection(demand_table, recommended, ax)
    plt.savefig(TEST_RESULTS / "intersection.png", dpi=120); plt.show()
    display(signal_table.style.hide(axis="index"))
    print(f"Recommended cycle: {sum(recommended.values()) + 2 * LOST} s. Prototype simulation only.")


# ===== Original notebook code cell 32 =====
def make_arrivals(rate_fn, seed):
    rng = np.random.default_rng(seed)
    rates = np.array([[rate_fn(t)[a] for a in APPROACHES] for t in range(SIM_SECONDS)], float) / 3600
    return rng.poisson(rates), rates

def simulate(ctrl, arrivals, rates):
    queue, credit = np.zeros(4), np.zeros(4)
    t = served = wait = 0
    max_q, green_total, eff, history = 0, 0, [], []
    index = {a: i for i, a in enumerate(APPROACHES)}
    while t < SIM_SECONDS:
        greens = ctrl.greens()
        true = [max(rates[t][index[a]] for a in PHASES[p]) for p in PHASE_NAMES]
        if sum(true) > 0:
            eff.append(1 - abs(greens[PHASE_NAMES[0]] / sum(greens.values()) - true[0] / sum(true)))
        history.append({"time": t, **greens})
        plan = []
        for p in PHASE_NAMES:
            plan += [(p, k) for k in range(greens[p])] + [(None, 0)] * LOST
        start, counts = t, np.zeros(4)
        for phase, k in plan:
            if t >= SIM_SECONDS:
                break
            queue += arrivals[t]; counts += arrivals[t]
            if phase:
                green_total += len(PHASES[phase])
                for a in PHASES[phase]:
                    i = index[a]
                    if k >= STARTUP_LOST:
                        credit[i] += SAT_FLOW
                        n = min(queue[i], math.floor(credit[i]))
                        queue[i] -= n; credit[i] -= n; served += n
                    if queue[i] == 0:
                        credit[i] = 0
            else:
                credit[:] = 0
            wait += queue.sum(); max_q = max(max_q, queue.sum())
            t += 1
        ctrl.observe(dict(zip(APPROACHES, counts)), max(1, t - start))
    total = arrivals.sum()
    metrics = {"Average wait (s/veh)": wait / total if total else 0.0,
               "Average queue (veh)": wait / SIM_SECONDS, "Maximum queue (veh)": max_q,
               "Vehicles served": served, "Served per cycle": served / len(history),
               "Green utilization (%)": 100 * served / (SAT_FLOW * green_total),
               "Allocation efficiency (%)": 100 * float(np.mean(eff)) if eff else np.nan}
    return metrics, pd.DataFrame(history)

def const(n, s, e, w):
    d = {"North": n, "South": s, "East": e, "West": w}
    return lambda t: d

def peak(t):
    m = 0.6 + 0.7 * math.exp(-((t - SIM_SECONDS / 2) / (SIM_SECONDS / 5)) ** 2)
    return {"North": 800 * m, "South": 700 * m, "East": 550 * m, "West": 500 * m}

def shifting(t):
    hi, lo = 700, 180
    a, b = (hi, lo) if t < SIM_SECONDS / 2 else (lo, hi)
    return {"North": a, "South": a, "East": b, "West": b}

SCENARIOS = {"Low": const(180, 160, 170, 150), "Medium": const(400, 380, 370, 390),
             "High": const(650, 620, 640, 600), "Peak hour": peak,
             "Uneven": const(750, 650, 150, 120), "Demand shift": shifting}
if demand_table is not None:
    d = dict(zip(demand_table["Approach"], demand_table["Current (veh/h)"]))
    SCENARIOS["This demonstration"] = lambda t, d=d: d

comparison, shift_history = None, None
try:
    rows = []
    for name, fn in SCENARIOS.items():
        for seed in SIM_SEEDS:
            arr, rates = make_arrivals(fn, seed)
            for ctrl in (FixedController(), AdaptiveController()):
                m, hist = simulate(ctrl, arr, rates)
                rows.append({"Scenario": name, "Method": ctrl.name, **m})
                if name == "Demand shift" and seed == 0 and ctrl.name != "Fixed-time":
                    shift_history = hist
    comparison = pd.DataFrame(rows).groupby(["Scenario", "Method"], sort=False).mean().reset_index()
    out = TEST_RESULTS if OPERATING_MODE == "TESTING" and TEST_RESULTS.exists() else DIRS["Results"]
    comparison.to_csv(out / f"signal_comparison_{RUN_ID}.csv", index=False)
    display(comparison.style.hide(axis="index").format(precision=1))

    metrics = ["Average wait (s/veh)", "Average queue (veh)", "Vehicles served", "Green utilization (%)"]
    fig, axes = plt.subplots(2, 2, figsize=(15, 9))
    for ax, m in zip(axes.flat, metrics):
        comparison.pivot(index="Scenario", columns="Method", values=m).reindex(list(SCENARIOS)).plot.bar(ax=ax, rot=25)
        ax.set_title(m + " (simulated)"); ax.set_xlabel("")
    plt.tight_layout(); plt.savefig(out / f"signal_comparison_{RUN_ID}.png", dpi=120); plt.show()

    wait = comparison.pivot(index="Scenario", columns="Method", values="Average wait (s/veh)").reindex(list(SCENARIOS))
    wait["Wait change with adaptive (%)"] = (100 * (wait["Predictive adaptive"] / wait["Fixed-time"].replace(0, np.nan) - 1))
    display(Markdown("**Negative = adaptive waits less. Positive = adaptive is worse.**"))
    display(wait.style.format(precision=1, na_rep="n/a"))

    ax = shift_history.set_index("time")[PHASE_NAMES].plot(figsize=(12, 3), drawstyle="steps-post")
    ax.axvline(SIM_SECONDS / 2, ls="--", c="grey")
    ax.set(title="Reactive correction: green times adapt when demand shifts (dashed line)", ylabel="green (s)")
    plt.show()
    STATUS["signal_simulation"] = "OK"
except Exception as e:
    STATUS["signal_simulation"] = f"FAILED: {e}"
    banner(f"SIGNAL SIMULATION FAILED: {e}", ok=False)


# ===== Original notebook code cell 34 =====
LIMITATIONS = [
    "One camera sees one approach; the other approaches are user-entered or simulated.",
    "YOLOv8n is a small COCO-pretrained model: no auto-rickshaw class; small, hidden or night-time vehicles may be missed.",
    "ByteTrack can switch IDs, which can over- or under-count. Counts have not been validated against a manual count.",
    "Density thresholds are experimental and need calibration for the actual road.",
    "Short clips and 48 hours of data are too small for reliable long-term forecasting.",
    "Signal results come from a simplified queue model (no turns, pedestrians or emergency vehicles). No real lights are controlled.",
    "Google Colab cannot guarantee uninterrupted 48-hour data collection.",
]

def card(title, value):
    return (f'<div style="border:1px solid #8884;border-radius:10px;padding:12px 18px;min-width:150px">'
            f'<div style="font-size:12px;opacity:.7">{title}</div><div style="font-size:24px;font-weight:700">{value}</div></div>')

def table_html(df):
    return df.to_html(index=False, border=1, float_format=lambda v: f"{v:.1f}")

if OPERATING_MODE == "TESTING":
    ok = VIDEO_RESULT is not None
    failed = [k for k, v in STATUS.items() if v.startswith("FAILED")]
    headline = ("Video processed successfully" if ok and not failed else
                "Completed with failures: " + ", ".join(failed) if ok else
                "VIDEO NOT PROCESSED: " + STATUS.get("video_processing", STATUS.get("video_input", "unknown reason")))
    TEST_REPORTS.mkdir(parents=True, exist_ok=True)
    cards = [card("Frames processed", VIDEO_RESULT["processed"] if ok else 0),
             card("Unique vehicles tracked", observed["unique"] if ok and observed["unique"] is not None else "n/a"),
             card("Line crossings", observed["crossings"] if ok and observed["crossings"] is not None else "n/a"),
             card("Traffic density", observed["density"] if ok else "n/a")]
    if recommended:
        cards += [card(f"{p} green", f"{g} s") for p, g in recommended.items()]
    parts = [f"<h2>Traffic Management Prototype: run {RUN_ID}</h2><h3>{html.escape(headline)}</h3>",
             '<div style="display:flex;flex-wrap:wrap;gap:10px">' + "".join(cards) + "</div>"]
    for title, df in [("Vehicle category counts", count_table), ("Traffic demand and prediction", demand_table),
                      ("Recommended signal timings", signal_table), ("Fixed-time vs adaptive (simulated averages)", comparison)]:
        parts.append(f"<h3>{title}</h3>" + (table_html(df) if df is not None else "<p>Not available.</p>"))
    if sim_bundle:
        parts.append(f"<h3>Model evaluation on {sim_bundle['label']} (not real-world accuracy)</h3>" + table_html(sim_bundle["table"]))
    parts.append("<h3>Module status</h3>" + table_html(pd.DataFrame(STATUS.items(), columns=["Module", "Status"])))
    parts.append("<h3>Limitations</h3><ul>" + "".join(f"<li>{html.escape(x)}</li>" for x in LIMITATIONS) + "</ul>")
    saved = {"Annotated video and graphs": TEST_RESULTS, "Testing observations": TEST_DATA,
             "Models": DIRS["Models"], "Report": TEST_REPORTS / "summary_report.html"}
    parts.append("<h3>Saved files</h3><ul>" + "".join(f"<li>{k}: {v}</li>" for k, v in saved.items()) + "</ul>")
    if not DRIVE_OK:
        parts.append("<p><b>Saved to temporary local storage, not Google Drive.</b></p>")
    body = "".join(parts)
    (TEST_REPORTS / "summary_report.html").write_text("<meta charset='utf-8'>" + body, encoding="utf-8")
    banner(headline, ok=ok and not failed)
    display(HTML(body))
else:
    print("Collection mode: data is in", DIRS["Dataset"])
    display(pd.DataFrame(STATUS.items(), columns=["Module", "Status"]))


# ===== Original notebook code cell 36 =====
for ns, ew in [(0, 0), (1000, 0), (0, 1000), (500, 500)]:
    g = allocate_green({"North-South": ns, "East-West": ew})
    assert all(MIN_GREEN <= v <= MAX_GREEN for v in g.values())
    assert sum(g.values()) + 2 * LOST <= CYCLE_SEC

now = datetime(2030, 1, 3, 12)
rows = [make_row(now - timedelta(hours=h), "x", {n: 0 for n in NAMES}, 0, "LOW", "TEST") for h in (1, 49)]
merged = merge_dedupe(pd.DataFrame(rows), pd.DataFrame(rows))
active, expired = apply_rolling_window(merged, now, 48)
assert (len(merged), len(active), len(expired)) == (2, 1, 1)

arr, rates = make_arrivals(const(300, 300, 300, 300), 1)
m1, _ = simulate(FixedController(), arr, rates)
m2, _ = simulate(FixedController(), arr, rates)
assert m1 == m2 and m1["Vehicles served"] <= arr.sum()
print("All self-tests passed.")
