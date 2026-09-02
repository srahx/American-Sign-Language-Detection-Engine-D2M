"""
detection.py — background camera/inference engine for App 3.

FIXES applied vs. original:
  1. Capture and YOLO inference now run on SEPARATE threads, connected by a
     "latest frame wins" buffer. A slow inference pass no longer blocks the
     camera read loop, which is what was causing the overall laggy feel.
  2. Hand boxes are no longer wiped the instant MediaPipe misses a hand for
     one frame. A short grace period (BOX_HOLD_FRAMES) holds the last known
     box/label so a single flaky MediaPipe frame doesn't cause vanish/
     reappear flicker.
  3. The per-hand LabelSmoother list is now keyed by hand SLOT INDEX and
     only grown/pruned gently (with its own grace period) instead of being
     truncated/reset every time the hand count fluctuates by one, which was
     silently discarding smoothing history and re-triggering instability.
  4. The display loop (camera read + draw + JPEG encode) runs as fast as
     the camera allows; it always draws using the most recently computed
     boxes, so frame rate is decoupled from model speed.
"""

import time
import threading
from collections import deque, Counter
from datetime import datetime

import cv2
import mediapipe as mp
from ultralytics import YOLO

from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent.parent
WEIGHTS_PATH = str(PROJECT_ROOT / ".model" / "Indian_SIgn_language_detection.pt")
CAM_INDEX = 0

CONF_THRES = 0.35

CAM_WIDTH, CAM_HEIGHT = 640, 480
YOLO_IMGSZ = 224
DETECT_EVERY_N_FRAMES = 2            # now only throttles how often we HAND OFF work to the inference thread
DEBUG = True

# --- ROI cropping around detected hand(s) ---
ROI_PAD_RATIO = 0.35
MIN_ROI_SIZE = 120

# --- temporal smoothing to kill flicker / stray false positives ---
SMOOTH_WINDOW = 5
SMOOTH_MIN_AGREEMENT = 3

# --- flicker-resistant box holding ---
BOX_HOLD_FRAMES = 2                  # keep last box on screen for N display frames after hand tracking blips
SLOT_HOLD_FRAMES = 6                 # keep a hand "slot" (and its smoother) alive this long before pruning

# --- streaming / logging ---
JPEG_QUALITY = 80
MAX_LOG_ENTRIES = 200
IDLE_SLEEP = 0.005

WHITE        = (255, 255, 255)
FAINT_WHITE  = (200, 200, 200)
FONT         = cv2.FONT_HERSHEY_SIMPLEX
CORNER_LEN   = 22
THICKNESS    = 2
LINE_THIN    = 1

mp_hands = mp.solutions.hands
mp_draw = mp.solutions.drawing_utils
HAND_LANDMARK_STYLE = mp_draw.DrawingSpec(color=WHITE, thickness=2, circle_radius=3)
HAND_CONNECTION_STYLE = mp_draw.DrawingSpec(color=FAINT_WHITE, thickness=1)


# --------------------------------------------------------------------------
# Drawing / geometry helpers (unchanged)
# --------------------------------------------------------------------------
def draw_corner_box(img, x1, y1, x2, y2):
    cv2.rectangle(img, (x1, y1), (x2, y2), FAINT_WHITE, LINE_THIN, cv2.LINE_AA)
    for (cx, cy, dx, dy) in [(x1, y1, 1, 1), (x2, y1, -1, 1), (x1, y2, 1, -1), (x2, y2, -1, -1)]:
        cv2.line(img, (cx, cy), (cx + dx * CORNER_LEN, cy), WHITE, THICKNESS, cv2.LINE_AA)
        cv2.line(img, (cx, cy), (cx, cy + dy * CORNER_LEN), WHITE, THICKNESS, cv2.LINE_AA)


def draw_label_bar(img, x1, y1, label, conf, bar_w=130, bar_h=6):
    text = f"{label}  {conf * 100:.1f}%"
    (tw, th), _ = cv2.getTextSize(text, FONT, 0.55, 1)
    pad = 6
    box_w, box_h = max(tw, bar_w) + pad * 2, th + bar_h + pad * 3
    ty1 = max(0, y1 - box_h)

    overlay = img.copy()
    cv2.rectangle(overlay, (x1, ty1), (x1 + box_w, ty1 + box_h), (15, 15, 15), -1)
    cv2.addWeighted(overlay, 0.55, img, 0.45, 0, img)
    cv2.rectangle(img, (x1, ty1), (x1 + box_w, ty1 + box_h), WHITE, 1, cv2.LINE_AA)

    cv2.putText(img, text, (x1 + pad, ty1 + th + pad // 2), FONT, 0.55, WHITE, 1, cv2.LINE_AA)

    bar_x, bar_y = x1 + pad, ty1 + th + pad + 4
    cv2.rectangle(img, (bar_x, bar_y), (bar_x + bar_w, bar_y + bar_h), (60, 60, 60), -1)
    cv2.rectangle(img, (bar_x, bar_y), (bar_x + int(bar_w * conf), bar_y + bar_h), WHITE, -1)
    cv2.rectangle(img, (bar_x, bar_y), (bar_x + bar_w, bar_y + bar_h), WHITE, 1)


def draw_hud_frame(img, fps):
    h, w = img.shape[:2]
    cv2.line(img, (0, 40), (w, 40), FAINT_WHITE, 1, cv2.LINE_AA)
    cv2.putText(img, "ISL LIVE TRACKING", (15, 28), FONT, 0.65, WHITE, 2, cv2.LINE_AA)
    cv2.putText(img, f"FPS: {fps:.1f}", (w - 140, 28), FONT, 0.6, WHITE, 1, cv2.LINE_AA)
    cv2.line(img, (0, h - 25), (w, h - 25), FAINT_WHITE, 1, cv2.LINE_AA)


def hand_bbox_from_landmarks(landmarks, img_w, img_h, pad_ratio):
    xs = [lm.x * img_w for lm in landmarks.landmark]
    ys = [lm.y * img_h for lm in landmarks.landmark]
    x1, x2 = min(xs), max(xs)
    y1, y2 = min(ys), max(ys)

    bw, bh = x2 - x1, y2 - y1
    pad_x, pad_y = bw * pad_ratio, bh * pad_ratio
    x1 -= pad_x; x2 += pad_x
    y1 -= pad_y; y2 += pad_y

    side = max(x2 - x1, y2 - y1, MIN_ROI_SIZE)
    cx, cy = (x1 + x2) / 2, (y1 + y2) / 2
    x1, x2 = cx - side / 2, cx + side / 2
    y1, y2 = cy - side / 2, cy + side / 2

    x1 = int(max(0, x1)); y1 = int(max(0, y1))
    x2 = int(min(img_w, x2)); y2 = int(min(img_h, y2))
    return x1, y1, x2, y2


class LabelSmoother:
    """Per-hand-slot rolling vote so a single stray frame can't flash a wrong label."""
    def __init__(self, window, min_agree):
        self.window = window
        self.min_agree = min_agree
        self.history = deque(maxlen=window)

    def update(self, label, conf):
        self.history.append((label, conf))
        counts = Counter(l for l, _ in self.history)
        best_label, votes = counts.most_common(1)[0]
        if votes < self.min_agree:
            return None
        confs = [c for l, c in self.history if l == best_label]
        return best_label, sum(confs) / len(confs)


class HandSlot:
    """
    Tracks one persistent 'hand slot' across frames by nearest-centroid
    matching, so a smoother's history survives brief MediaPipe dropouts
    instead of being reset every time the hand count changes.
    """
    def __init__(self):
        self.smoother = LabelSmoother(SMOOTH_WINDOW, SMOOTH_MIN_AGREEMENT)
        self.last_box = None          # (fx1, fy1, fx2, fy2, label, conf) in full-frame coords
        self.missed_frames = 0        # display frames since this slot was last matched to a hand
        self.centroid = None          # last known (cx, cy) in full-frame coords


# --------------------------------------------------------------------------
# DetectionEngine — the piece routes.py talks to
# --------------------------------------------------------------------------
class DetectionEngine:
    """
    Public surface used by routes.py:
      - engine.frames()     -> generator of MJPEG multipart chunks
      - engine.get_logs()   -> list[{"time": str, "message": str}]
      - engine.running      -> bool
      - engine.stop()       -> stop the camera/model cleanly
    """

    def __init__(self):
        self._state_lock = threading.Lock()
        self._frame_lock = threading.Lock()
        self._infer_lock = threading.Lock()

        self.model = None
        self.running = False
        self._capture_thread = None
        self._infer_thread = None
        self._stop_event = threading.Event()

        self._latest_jpeg = None

        # shared between capture thread and inference thread
        self._latest_raw_frame = None          # most recent camera frame (BGR, un-flipped)
        self._latest_hand_boxes_px = []         # most recent MediaPipe hand crops (full-frame coords)
        self._frame_seq = 0                     # increments every new camera frame
        self._last_processed_seq = -1           # last frame_seq the inference thread finished

        self._render_boxes = []                 # boxes actually drawn on screen (post-hold logic)
        self._hand_slots = []                   # list[HandSlot]

        self._logs = deque(maxlen=MAX_LOG_ENTRIES)
        self._last_logged_label = None

    # ---- logging -------------------------------------------------
    def _log(self, message: str):
        entry = {"time": datetime.now().strftime("%H:%M:%S"), "message": message}
        self._logs.append(entry)
        if DEBUG:
            print(f"[app3] {entry['time']}  {message}")

    def get_logs(self):
        return list(self._logs)

    # ---- lifecycle -------------------------------------------------
    def start(self):
        with self._state_lock:
            if self.running:
                return
            self._stop_event.clear()
            self.running = True
            self._capture_thread = threading.Thread(target=self._capture_loop, daemon=True)
            self._infer_thread = threading.Thread(target=self._inference_loop, daemon=True)
            self._capture_thread.start()
            self._infer_thread.start()

    def stop(self):
        with self._state_lock:
            if not self.running:
                return
            self._stop_event.set()
            self.running = False
        if self._capture_thread is not None:
            self._capture_thread.join(timeout=3)
        if self._infer_thread is not None:
            self._infer_thread.join(timeout=3)
        self._capture_thread = None
        self._infer_thread = None
        with self._frame_lock:
            self._latest_jpeg = None
        self._log("Camera stopped.")

    # ---- inference thread (YOLO on hand crops) --------------------
    def _inference_loop(self):
        """
        Runs independently of the capture loop. Always grabs the MOST
        RECENT frame + hand boxes (never a stale queued one), so if YOLO
        falls behind, we simply skip frames instead of building up lag.
        """
        if self.model is None:
            try:
                self.model = YOLO(WEIGHTS_PATH)
            except Exception as exc:
                self._log(f"Failed to load model: {exc}")
                self.running = False
                return

        while not self._stop_event.is_set():
            with self._infer_lock:
                seq = self._frame_seq
                frame = self._latest_raw_frame
                hand_boxes_px = list(self._latest_hand_boxes_px)

            if frame is None or seq == self._last_processed_seq:
                time.sleep(0.005)
                continue
            self._last_processed_seq = seq

            if not hand_boxes_px:
                self._age_and_prune_slots(matched_indices=set())
                continue

            h, w = frame.shape[:2]
            detections = []  # (fx1, fy1, fx2, fy2, cls_name, conf, centroid)

            for (rx1, ry1, rx2, ry2) in hand_boxes_px:
                crop = frame[ry1:ry2, rx1:rx2]
                if crop.size == 0:
                    continue
                res = self.model.predict(source=crop, conf=CONF_THRES,
                                          imgsz=YOLO_IMGSZ, verbose=False)[0]
                if len(res.boxes) == 0:
                    continue

                best = max(res.boxes, key=lambda b: float(b.conf[0].item()))
                cls_id = int(best.cls[0].item())
                cls_name = self.model.names[cls_id]
                conf = float(best.conf[0].item())

                bx1, by1, bx2, by2 = map(int, best.xyxy[0].tolist())
                fx1, fy1, fx2, fy2 = bx1 + rx1, by1 + ry1, bx2 + rx1, by2 + ry1
                cx, cy = (fx1 + fx2) / 2, (fy1 + fy2) / 2
                detections.append((fx1, fy1, fx2, fy2, cls_name, conf, (cx, cy)))

            self._match_and_update_slots(detections)

    def _match_and_update_slots(self, detections):
        """Nearest-centroid match detections to persistent HandSlots, update smoothers."""
        matched_slot_indices = set()
        new_render_boxes = []

        for (fx1, fy1, fx2, fy2, cls_name, conf, centroid) in detections:
            best_slot_idx, best_dist = None, None
            for i, slot in enumerate(self._hand_slots):
                if i in matched_slot_indices or slot.centroid is None:
                    continue
                dist = ((slot.centroid[0] - centroid[0]) ** 2 + (slot.centroid[1] - centroid[1]) ** 2) ** 0.5
                if best_dist is None or dist < best_dist:
                    best_dist, best_slot_idx = dist, i

            # only match if reasonably close, otherwise treat as a new hand
            if best_slot_idx is not None and best_dist < 250:
                slot = self._hand_slots[best_slot_idx]
                matched_slot_indices.add(best_slot_idx)
            else:
                slot = HandSlot()
                self._hand_slots.append(slot)
                matched_slot_indices.add(len(self._hand_slots) - 1)

            slot.centroid = centroid
            slot.missed_frames = 0
            smoothed = slot.smoother.update(cls_name, conf)
            if smoothed is not None:
                s_label, s_conf = smoothed
                slot.last_box = (fx1, fy1, fx2, fy2, s_label, s_conf)

                if s_label != self._last_logged_label:
                    self._log(f"Detected sign: {s_label} ({s_conf * 100:.1f}%)")
                    self._last_logged_label = s_label

            if slot.last_box is not None:
                new_render_boxes.append(slot.last_box)

        self._age_and_prune_slots(matched_slot_indices, extra_boxes=new_render_boxes)

    def _age_and_prune_slots(self, matched_indices, extra_boxes=None):
        render_boxes = list(extra_boxes) if extra_boxes else []
        alive_slots = []
        for i, slot in enumerate(self._hand_slots):
            if i not in matched_indices:
                slot.missed_frames += 1
                # grace period: keep showing the last box briefly instead of vanishing instantly
                if slot.missed_frames <= BOX_HOLD_FRAMES and slot.last_box is not None:
                    render_boxes.append(slot.last_box)
            if slot.missed_frames <= SLOT_HOLD_FRAMES:
                alive_slots.append(slot)
        self._hand_slots = alive_slots

        with self._frame_lock:
            self._render_boxes = render_boxes

        if not self._hand_slots:
            self._last_logged_label = None

    # ---- capture loop (camera read + MediaPipe + draw + encode) --
    def _capture_loop(self):
        self._log("Starting engine…")

        cap = cv2.VideoCapture(CAM_INDEX, cv2.CAP_DSHOW)
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, CAM_WIDTH)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, CAM_HEIGHT)
        cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)

        if not cap.isOpened():
            self._log("Could not open camera. Check CAM_INDEX.")
            self.running = False
            return

        self._log("Camera started.")

        prev_time = time.time()

        try:
            with mp_hands.Hands(model_complexity=0, max_num_hands=2,
                                 min_detection_confidence=0.6, min_tracking_confidence=0.6) as hands:
                while not self._stop_event.is_set():
                    ret, raw_frame = cap.read()
                    if not ret or raw_frame is None:
                        time.sleep(0.01)
                        continue

                    h, w = raw_frame.shape[:2]

                    rgb = cv2.cvtColor(raw_frame, cv2.COLOR_BGR2RGB)
                    hand_results = hands.process(rgb)

                    hand_boxes_px = []
                    if hand_results.multi_hand_landmarks:
                        for lm in hand_results.multi_hand_landmarks:
                            hand_boxes_px.append(hand_bbox_from_landmarks(lm, w, h, ROI_PAD_RATIO))

                    # hand the latest frame + boxes off to the inference thread
                    with self._infer_lock:
                        self._latest_raw_frame = raw_frame
                        self._latest_hand_boxes_px = hand_boxes_px
                        self._frame_seq += 1

                    # --- build the display frame: flip for a natural mirror view ---
                    display = cv2.flip(raw_frame, 1)

                    if hand_results.multi_hand_landmarks:
                        for lm in hand_results.multi_hand_landmarks:
                            lm_mirrored = type(lm)()
                            lm_mirrored.landmark.extend(lm.landmark)
                            for point in lm_mirrored.landmark:
                                point.x = 1.0 - point.x
                            mp_draw.draw_landmarks(
                                display, lm_mirrored, mp_hands.HAND_CONNECTIONS,
                                HAND_LANDMARK_STYLE, HAND_CONNECTION_STYLE
                            )

                    with self._frame_lock:
                        render_boxes = list(self._render_boxes)

                    for (x1, y1, x2, y2, cls_name, conf) in render_boxes:
                        mx1, mx2 = w - x2, w - x1
                        draw_corner_box(display, mx1, y1, mx2, y2)
                        draw_label_bar(display, mx1, y1, cls_name, conf)

                    now = time.time()
                    fps = 1.0 / max(now - prev_time, 1e-6)
                    prev_time = now
                    draw_hud_frame(display, fps)

                    ok, buf = cv2.imencode(".jpg", display, [int(cv2.IMWRITE_JPEG_QUALITY), JPEG_QUALITY])
                    if ok:
                        with self._frame_lock:
                            self._latest_jpeg = buf.tobytes()
        finally:
            cap.release()
            self.running = False
            self._log("Engine loop exited; camera released.")

    # ---- streaming ---------------------------------------------------
    def frames(self):
        self.start()

        boundary = b"--frame"
        wait_start = time.time()
        while self._latest_jpeg is None and self.running and (time.time() - wait_start) < 5:
            time.sleep(0.05)

        while self.running:
            with self._frame_lock:
                jpeg = self._latest_jpeg
            if jpeg is None:
                time.sleep(IDLE_SLEEP)
                continue
            yield (
                boundary + b"\r\n"
                b"Content-Type: image/jpeg\r\n\r\n" + jpeg + b"\r\n"
            )
            time.sleep(IDLE_SLEEP)


# Single shared instance imported by routes.py
engine = DetectionEngine()