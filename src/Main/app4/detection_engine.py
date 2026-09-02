import os
import time
import threading
from collections import deque, Counter
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn as nn
import mediapipe as mp
from mediapipe.tasks import python as mp_python
from mediapipe.tasks.python import vision as mp_vision

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent.parent
CHECKPOINT_PATH = os.environ.get("ISL_CHECKPOINT_PATH", str(PROJECT_ROOT / ".model" / "isl_mlp_model (1).pth"))
HAND_MODEL_PATH = os.environ.get("ISL_HAND_MODEL_PATH", str(PROJECT_ROOT / ".model" / "hand_landmarker (1).task"))
HAND_MODEL_URL = ("https://storage.googleapis.com/mediapipe-models/hand_landmarker/"
                   "hand_landmarker/float16/latest/hand_landmarker.task")

CAM_INDEX = int(os.environ.get("ISL_CAM_INDEX", "0"))
CONFIDENCE_THRESHOLD = 0.35
SMOOTHING_WINDOW = 5
JPEG_QUALITY = 80
MAX_LOG_ENTRIES = 200

CAPTURE_WIDTH = int(os.environ.get("ISL_CAPTURE_WIDTH", "960"))   # bigger display window
CAPTURE_HEIGHT = int(os.environ.get("ISL_CAPTURE_HEIGHT", "720"))
DETECT_MAX_DIM = int(os.environ.get("ISL_DETECT_MAX_DIM", "400"))  # long side fed to MediaPipe

WRIST_IDX = 0
MID_MCP_IDX = 9

COLOR_WHITE = (255, 255, 255)
COLOR_TEXT_OUTLINE = (10, 10, 10)

HAND_CONNECTIONS = mp.solutions.hands.HAND_CONNECTIONS


def normalize_hand(hand_landmarks):
    coords = np.array([[lm.x, lm.y, lm.z] for lm in hand_landmarks], dtype=np.float32)
    wrist = coords[WRIST_IDX].copy()
    coords -= wrist
    scale = np.linalg.norm(coords[MID_MCP_IDX][:2])
    scale = max(scale, 1e-6)
    coords /= scale
    return coords.flatten()


def extract_landmarks(detection_result):
    feature_vec = np.zeros(2 * 21 * 3, dtype=np.float32)
    hand_landmarks_list = detection_result.hand_landmarks
    if hand_landmarks_list:
        sorted_hands = sorted(hand_landmarks_list, key=lambda hand: hand[WRIST_IDX].x)[:2]
        for i, hand in enumerate(sorted_hands):
            feature_vec[i * 63:(i + 1) * 63] = normalize_hand(hand)
    return feature_vec


class ISLMLPClassifier(nn.Module):
    def __init__(self, input_dim, num_classes, hidden_dims, dropouts):
        super().__init__()
        layers = []
        prev_dim = input_dim
        for h, p in zip(hidden_dims, dropouts):
            layers += [nn.Linear(prev_dim, h), nn.BatchNorm1d(h), nn.SiLU(), nn.Dropout(p)]
            prev_dim = h
        self.backbone = nn.Sequential(*layers)
        self.head = nn.Linear(prev_dim, num_classes)
        self.skip = nn.Linear(input_dim, prev_dim)

    def forward(self, x):
        feat = self.backbone(x) + self.skip(x)
        return self.head(feat)


# --------------------------------------------------------------------------
# Rendering — plain white skeleton + dots + HUD text. No bounding box.
# --------------------------------------------------------------------------
def render_landmarks(frame, hand_landmarks_list):
    h, w = frame.shape[:2]
    if not hand_landmarks_list:
        return frame

    for hand in hand_landmarks_list:
        # Landmarks come from the unflipped frame; mirror X for the flipped display frame.
        pts = [(int((1.0 - lm.x) * w), int(lm.y * h)) for lm in hand]
        for a, b in HAND_CONNECTIONS:
            cv2.line(frame, pts[a], pts[b], COLOR_WHITE, 1, cv2.LINE_AA)
        for (x, y) in pts:
            cv2.circle(frame, (x, y), 3, COLOR_WHITE, -1, cv2.LINE_AA)

    return frame


def _put_hud_text(frame, text, org, scale=0.8, thickness=2):
    cv2.putText(frame, text, org, cv2.FONT_HERSHEY_SIMPLEX, scale, COLOR_TEXT_OUTLINE, thickness + 3, cv2.LINE_AA)
    cv2.putText(frame, text, org, cv2.FONT_HERSHEY_SIMPLEX, scale, COLOR_WHITE, thickness, cv2.LINE_AA)


class DetectionEngine:
    def __init__(self):
        self._lock = threading.Lock()
        self._running = False
        self._thread = None
        self._cap = None
        self._last_timestamp_ms = 0

        self._latest_jpeg = None
        self._logs = deque(maxlen=MAX_LOG_ENTRIES)
        self._pred_history = deque(maxlen=SMOOTHING_WINDOW)
        self._last_committed_label = None

        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        self._load_hand_model()
        self._load_classifier()

    # ---- setup -----------------------------------------------------------
    def _load_hand_model(self):
        if not os.path.exists(HAND_MODEL_PATH):
            import urllib.request
            os.makedirs(os.path.dirname(HAND_MODEL_PATH) or ".", exist_ok=True)
            urllib.request.urlretrieve(HAND_MODEL_URL, HAND_MODEL_PATH)

        base_options = mp_python.BaseOptions(model_asset_path=HAND_MODEL_PATH)
        options = mp_vision.HandLandmarkerOptions(
            base_options=base_options,
            running_mode=mp_vision.RunningMode.VIDEO,
            num_hands=2,
            min_hand_detection_confidence=0.5,
            min_hand_presence_confidence=0.5,
            min_tracking_confidence=0.5,
        )
        self.detector = mp_vision.HandLandmarker.create_from_options(options)

    def _load_classifier(self):
        ckpt = torch.load(CHECKPOINT_PATH, map_location=self.device)
        self.model = ISLMLPClassifier(
            input_dim=ckpt['input_dim'],
            num_classes=ckpt['num_classes'],
            hidden_dims=ckpt['hidden_dims'],
            dropouts=ckpt['dropouts'],
        ).to(self.device)
        self.model.load_state_dict(ckpt['model_state_dict'])
        self.model.eval()
        self.class_names = ckpt['class_names']

    # ---- lifecycle ---------------------------------------------------------
    def start(self):
        with self._lock:
            if self._running:
                return
            backend = cv2.CAP_DSHOW if os.name == "nt" else 0
            self._cap = cv2.VideoCapture(CAM_INDEX, backend)
            if not self._cap.isOpened():
                self._add_log_locked("ERROR: could not open camera")
                self._cap = None
                return

            # Explicit, moderate resolution — avoids paying for whatever huge
            # default resolution the webcam driver picks.
            self._cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*'MJPG'))
            self._cap.set(cv2.CAP_PROP_FRAME_WIDTH, CAPTURE_WIDTH)
            self._cap.set(cv2.CAP_PROP_FRAME_HEIGHT, CAPTURE_HEIGHT)
            self._cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)  # minimize latency

            self._running = True
            self._thread = threading.Thread(target=self._loop, daemon=True)
            self._thread.start()
            self._add_log_locked("Camera started")

    def stop(self):
        with self._lock:
            self._running = False
        if self._thread is not None:
            self._thread.join(timeout=2)
            self._thread = None
        if self._cap is not None:
            self._cap.release()
            self._cap = None
        with self._lock:
            self._add_log_locked("Camera stopped")

    def is_running(self):
        with self._lock:
            return self._running

    # ---- logging -----------------------------------------------------------
    def _add_log_locked(self, message):
        self._logs.append({"time": time.strftime("%H:%M:%S"), "message": message})

    # ---- main loop -----------------------------------------------------------
    def _loop(self):
        prev_time = time.time()
        while True:
            with self._lock:
                if not self._running:
                    break
                cap = self._cap
            ret, raw_frame = cap.read()
            if not ret or raw_frame is None:
                time.sleep(0.02)
                continue

            annotated, stabilized_label, conf = self._process_frame(raw_frame)

            now = time.time()
            fps = 1.0 / max(now - prev_time, 1e-6)
            prev_time = now
            _put_hud_text(annotated, f"FPS {fps:4.1f}", (annotated.shape[1] - 140, 30), scale=0.6, thickness=1)

            ok, buf = cv2.imencode('.jpg', annotated, [cv2.IMWRITE_JPEG_QUALITY, JPEG_QUALITY])
            with self._lock:
                if ok:
                    self._latest_jpeg = buf.tobytes()
                if stabilized_label and stabilized_label != self._last_committed_label:
                    self._last_committed_label = stabilized_label
                    self._add_log_locked(f"Detected sign: {stabilized_label} ({conf*100:.0f}%)")
                elif stabilized_label is None:
                    self._last_committed_label = None

    def _process_frame(self, raw_frame):
        h, w = raw_frame.shape[:2]

        # --- downscale ONLY for detection; this is the main speed fix ---
        scale = DETECT_MAX_DIM / max(h, w)
        if scale < 1.0:
            small = cv2.resize(raw_frame, (int(w * scale), int(h * scale)), interpolation=cv2.INTER_LINEAR)
        else:
            small = raw_frame
        frame_rgb = cv2.cvtColor(small, cv2.COLOR_BGR2RGB)

        # Strictly monotonically increasing timestamp for MediaPipe VIDEO mode
        current_time_ms = int(time.time() * 1000)
        if current_time_ms <= self._last_timestamp_ms:
            current_time_ms = self._last_timestamp_ms + 1
        self._last_timestamp_ms = current_time_ms

        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=frame_rgb)
        result = self.detector.detect_for_video(mp_image, current_time_ms)

        stabilized_label, conf = None, 0.0
        hud_text = "NO HAND"

        if result.hand_landmarks:
            feat = extract_landmarks(result)
            if np.any(feat != 0):
                x = torch.from_numpy(feat).unsqueeze(0).to(self.device)
                with torch.no_grad():
                    logits = self.model(x)
                    probs = torch.softmax(logits, dim=1)
                    conf_t, pred_idx_t = probs.max(dim=1)
                    conf, pred_idx = conf_t.item(), pred_idx_t.item()

                self._pred_history.append(pred_idx if conf >= CONFIDENCE_THRESHOLD else -1)
                most_common, count = Counter(self._pred_history).most_common(1)[0]
                if most_common != -1 and count >= max(2, SMOOTHING_WINDOW // 3):
                    stabilized_label = self.class_names[most_common]
                    hud_text = f"{stabilized_label}  {conf*100:.0f}%"
                else:
                    hud_text = "..."
        else:
            self._pred_history.append(-1)

        # Landmarks are normalized (0-1) so they map correctly onto the
        # full-resolution display frame regardless of the detection scale.
        display = cv2.flip(raw_frame, 1)
        if result.hand_landmarks:
            display = render_landmarks(display, result.hand_landmarks)

        _put_hud_text(display, hud_text, (20, 40), scale=1.0, thickness=2)
        return display, stabilized_label, conf

    def get_jpeg(self):
        with self._lock:
            return self._latest_jpeg

    def get_logs(self):
        with self._lock:
            return list(self._logs), self._running


engine = DetectionEngine()