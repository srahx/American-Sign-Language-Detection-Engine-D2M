"""
Live ISL hand-sign detection from a webcam.

Loads the checkpoint produced by 01_train_model.py. Because that checkpoint
carries its own architecture + class list, this script can NEVER hit the
"Unexpected key(s)" / size-mismatch crash you had before - the model is
rebuilt from the checkpoint's own metadata, not from a hand-typed class here.

Usage:
    python 02_live_detection.py
Press 'q' to quit.
"""

import os
os.environ.setdefault('TF_ENABLE_ONEDNN_OPTS', '0')

import time
import urllib.request
from collections import deque, Counter

import cv2
import numpy as np
import torch
import torch.nn as nn
import mediapipe as mp
from mediapipe.tasks import python as mp_python
from mediapipe.tasks.python import vision as mp_vision

# --------------------------------------------------------------------------
# Config
# --------------------------------------------------------------------------
CHECKPOINT_PATH = r".model\isl_mlp_model (1).pth"
HAND_MODEL_PATH = r".model\hand_landmarker (1).task"
HAND_MODEL_URL = ("https://storage.googleapis.com/mediapipe-models/hand_landmarker/"
                   "hand_landmarker/float16/latest/hand_landmarker.task")

CONFIDENCE_THRESHOLD = 0.6     # minimum softmax prob to show a prediction
SMOOTHING_WINDOW = 8           # majority vote over the last N frames
CAM_INDEX = 0

WRIST_IDX = 0
MID_MCP_IDX = 9

# --------------------------------------------------------------------------
# 1. Download hand landmark model if missing
# --------------------------------------------------------------------------
if not os.path.exists(HAND_MODEL_PATH):
    print("Downloading hand_landmarker.task ...")
    os.makedirs(os.path.dirname(HAND_MODEL_PATH), exist_ok=True)
    urllib.request.urlretrieve(HAND_MODEL_URL, HAND_MODEL_PATH)
print("Hand landmark model ready.")

# --------------------------------------------------------------------------
# 2. MediaPipe HandLandmarker (VIDEO mode, tuned for a live stream of frames)
# --------------------------------------------------------------------------
base_options = mp_python.BaseOptions(model_asset_path=HAND_MODEL_PATH)
options = mp_vision.HandLandmarkerOptions(
    base_options=base_options,
    running_mode=mp_vision.RunningMode.VIDEO,
    num_hands=2,
    min_hand_detection_confidence=0.5,
    min_hand_presence_confidence=0.5,
    min_tracking_confidence=0.5,
)
detector = mp_vision.HandLandmarker.create_from_options(options)

# --------------------------------------------------------------------------
# 3. Feature extraction — MUST MATCH TRAINING EXACTLY
#    (copied verbatim from the feature-extraction step; do not tweak one
#    side without tweaking the other)
# --------------------------------------------------------------------------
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

# --------------------------------------------------------------------------
# 4. Model — rebuilt from checkpoint metadata (this is the actual fix)
# --------------------------------------------------------------------------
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

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
ckpt = torch.load(CHECKPOINT_PATH, map_location=device)

model = ISLMLPClassifier(
    input_dim=ckpt['input_dim'],
    num_classes=ckpt['num_classes'],
    hidden_dims=ckpt['hidden_dims'],
    dropouts=ckpt['dropouts'],
).to(device)
model.load_state_dict(ckpt['model_state_dict'])  # can no longer mismatch
model.eval()

class_names = ckpt['class_names']
print(f"Loaded model: {ckpt['num_classes']} classes, "
      f"best val acc {ckpt.get('best_val_acc', float('nan'))*100:.2f}%")

# --------------------------------------------------------------------------
# 5. Webcam loop with temporal smoothing
# --------------------------------------------------------------------------
mp_drawing = mp.solutions.drawing_utils
mp_hands_connections = mp.solutions.hands.HAND_CONNECTIONS

cap = cv2.VideoCapture(CAM_INDEX)
if not cap.isOpened():
    raise RuntimeError(f"Could not open camera index {CAM_INDEX}")

pred_history = deque(maxlen=SMOOTHING_WINDOW)
prev_time = time.time()

print("Starting live detection. Press 'q' to quit.")
while True:
    ret, frame = cap.read()
    if not ret:
        break

    frame = cv2.flip(frame, 1)
    frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=frame_rgb)
    timestamp_ms = int(time.time() * 1000)

    result = detector.detect_for_video(mp_image, timestamp_ms)

    label_text = "No hand detected"
    if result.hand_landmarks:
        feat = extract_landmarks(result)
        # only run the classifier if MediaPipe actually found a hand
        if np.any(feat != 0):
            x = torch.from_numpy(feat).unsqueeze(0).to(device)
            with torch.no_grad():
                logits = model(x)
                probs = torch.softmax(logits, dim=1)
                conf, pred_idx = probs.max(dim=1)
                conf = conf.item()
                pred_idx = pred_idx.item()

            if conf >= CONFIDENCE_THRESHOLD:
                pred_history.append(pred_idx)
            else:
                pred_history.append(-1)

            if pred_history:
                most_common, count = Counter(pred_history).most_common(1)[0]
                if most_common != -1 and count >= max(2, SMOOTHING_WINDOW // 3):
                    label_text = f"{class_names[most_common]} ({conf*100:.0f}%)"
                else:
                    label_text = "..."

        # draw landmarks for every detected hand
        h, w, _ = frame.shape
        for hand in result.hand_landmarks:
            pts = [(int(lm.x * w), int(lm.y * h)) for lm in hand]
            for (x1, y1), (x2, y2) in [(pts[a], pts[b]) for a, b in mp_hands_connections]:
                cv2.line(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)
            for (x, y) in pts:
                cv2.circle(frame, (x, y), 3, (0, 0, 255), -1)

    now = time.time()
    fps = 1.0 / max(now - prev_time, 1e-6)
    prev_time = now

    cv2.putText(frame, label_text, (20, 50), cv2.FONT_HERSHEY_SIMPLEX, 1.1, (255, 255, 0), 3)
    cv2.putText(frame, f"FPS: {fps:.1f}", (20, 90), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (200, 200, 200), 2)
    cv2.imshow("ISL Live Detection", frame)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()
detector.close()