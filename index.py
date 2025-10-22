"""
Eye Gesture → Morse Code → Letter
File: eye_gesture_morse.py
Designed to run in VSCode (or any Python environment with camera access).

How it works (high level):
- Uses MediaPipe Face Mesh to detect facial landmarks (including iris and eyelids).
- Determines gaze direction by comparing iris center x-position relative to the eye region center.
    - Look Right  -> interpreted as DOT (".")
    - Look Left   -> interpreted as DASH ("-")
- Detects a blink (both eyes close rapidly) and treats it as "confirm/print" of the current Morse symbol sequence.
- Decodes the accumulated Morse sequence into a letter and prints it on-screen and in the console.

Notes/Warnings:
- Thresholds and landmark indices are empirical and may require small tuning per camera and subject.
- Works best in good lighting and with the face roughly facing the camera.
- You must install the dependencies below.

Requirements:
    pip install opencv-python mediapipe numpy

Run:
    python eye_gesture_morse.py

If you want to run/debug in VSCode, create a launch configuration (example is in the comments below).

"""

import time
from collections import deque

import cv2
import mediapipe as mp
import numpy as np

# -------------------------
# Configuration (tweakable)
# -------------------------
CAMERA_ID = 0
FRAME_WIDTH = 1280
FRAME_HEIGHT = 720

# How many consecutive frames a gaze must persist to register a dot/dash
GAZE_STABILITY_FRAMES = 5

# How many consecutive frames a blink must persist to register
BLINK_FRAMES_REQUIRED = 2

# Gaze threshold (iris offset relative to eye width). Tweak to fit your camera.
GAZE_RIGHT_THRESHOLD = 0.03
GAZE_LEFT_THRESHOLD = -0.03

# Blink threshold: normalized distance between eyelids
BLINK_EAR_THRESHOLD = 0.015

# Timeout (seconds) to clear current morse sequence if idle
SYMBOL_TIMEOUT = 4.0

# -------------------------
# Morse dictionary
# -------------------------
MORSE_CODE = {
    '.-': 'A', '-...': 'B', '-.-.': 'C', '-..': 'D', '.': 'E', '..-.': 'F',
    '--.': 'G', '....': 'H', '..': 'I', '.---': 'J', '-.-': 'K', '.-..': 'L',
    '--': 'M', '-.': 'N', '---': 'O', '.--.': 'P', '--.-': 'Q', '.-.': 'R',
    '...': 'S', '-': 'T', '..-': 'U', '...-': 'V', '.--': 'W', '-..-': 'X',
    '-.--': 'Y', '--..': 'Z',
    '-----': '0', '.----': '1', '..---': '2', '...--': '3', '....-': '4',
    '.....': '5', '-....': '6', '--...': '7', '---..': '8', '----.': '9'
}

# -------------------------
# Mediapipe setup
# -------------------------
mp_face_mesh = mp.solutions.face_mesh
face_mesh = mp_face_mesh.FaceMesh(
    max_num_faces=1,
    refine_landmarks=True,  # provides iris landmarks
    min_detection_confidence=0.5,
    min_tracking_confidence=0.5
)

mp_drawing = mp.solutions.drawing_utils

# Landmark indices used (MediaPipe FaceMesh index scheme)
# These indices are commonly used; if detection seems off, try adjusting.
# Eye landmarks (approx):
LEFT_EYE_INNER = 133
LEFT_EYE_OUTER = 33
LEFT_UPPER_LID = 159
LEFT_LOWER_LID = 145
LEFT_IRIS = [468, 469, 470, 471]  # average these for iris center

RIGHT_EYE_INNER = 362
RIGHT_EYE_OUTER = 263
RIGHT_UPPER_LID = 386
RIGHT_LOWER_LID = 374
RIGHT_IRIS = [473, 474, 475, 476]

# Helper functions

def normalized_to_pixel(norm_xy, frame_w, frame_h):
    return int(norm_xy[0] * frame_w), int(norm_xy[1] * frame_h)


def get_landmark_xy(landmarks, idx):
    lm = landmarks[idx]
    return np.array([lm.x, lm.y], dtype=np.float32)


# Compute eye vertical opening (simple proxy for blink)
def eye_opening(landmarks, upper_idx, lower_idx, face_w):
    up = get_landmark_xy(landmarks, upper_idx)
    low = get_landmark_xy(landmarks, lower_idx)
    # vertical distance normalized by face width to be scale invariant
    return np.linalg.norm(up - low)  # already normalized to image size via landmarks


# Compute iris-center offset relative to eye center (x component only)
def iris_offset_x(landmarks, iris_idxs, eye_inner, eye_outer):
    iris_pts = np.array([get_landmark_xy(landmarks, i) for i in iris_idxs])
    iris_center = iris_pts.mean(axis=0)
    inner = get_landmark_xy(landmarks, eye_inner)
    outer = get_landmark_xy(landmarks, eye_outer)
    eye_center = (inner + outer) / 2.0
    # offset normalized by eye width
    eye_width = np.linalg.norm(inner - outer)
    if eye_width == 0:
        return 0.0
    return (iris_center[0] - eye_center[0]) / eye_width


# Decode morse
def decode_morse(sequence):
    return MORSE_CODE.get(sequence, '?')


# -------------------------
# Main loop variables
# -------------------------
cap = cv2.VideoCapture(CAMERA_ID)
cap.set(cv2.CAP_PROP_FRAME_WIDTH, FRAME_WIDTH)
cap.set(cv2.CAP_PROP_FRAME_HEIGHT, FRAME_HEIGHT)

gaze_history = deque(maxlen=GAZE_STABILITY_FRAMES)
last_symbol_time = None
current_sequence = ''

# Blink detection smoothing
blink_queue = deque(maxlen=BLINK_FRAMES_REQUIRED)
blink_state = False

# Output text to show on-screen
decoded_text = ''
last_print_time = 0

print("Starting camera. Press 'q' to quit.")

try:
    while True:
        ret, frame = cap.read()
        if not ret:
            print("Failed to read from camera")
            break

        frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        results = face_mesh.process(frame_rgb)

        h, w = frame.shape[:2]

        if results.multi_face_landmarks:
            face_landmarks = results.multi_face_landmarks[0].landmark

            # Compute eye opening for both eyes
            left_open = eye_opening(face_landmarks, LEFT_UPPER_LID, LEFT_LOWER_LID, w)
            right_open = eye_opening(face_landmarks, RIGHT_UPPER_LID, RIGHT_LOWER_LID, w)

            # Average opening
            opening = (left_open + right_open) / 2.0

            # Compute iris offsets
            left_offset = iris_offset_x(face_landmarks, LEFT_IRIS, LEFT_EYE_INNER, LEFT_EYE_OUTER)
            right_offset = iris_offset_x(face_landmarks, RIGHT_IRIS, RIGHT_EYE_INNER, RIGHT_EYE_OUTER)

            # Average offsets (makes detection more robust)
            avg_offset = (left_offset + right_offset) / 2.0

            # Determine gaze direction
            gaze_label = 'CENTER'
            if avg_offset > GAZE_RIGHT_THRESHOLD:
                gaze_label = 'RIGHT'
            elif avg_offset < GAZE_LEFT_THRESHOLD:
                gaze_label = 'LEFT'

            # Add to gaze history and check stability
            gaze_history.append(gaze_label)
            stable_gaze = None
            if len(gaze_history) == gaze_history.maxlen:
                # if all entries agree and not center, we register a symbol
                if all(g == 'RIGHT' for g in gaze_history):
                    stable_gaze = 'RIGHT'
                elif all(g == 'LEFT' for g in gaze_history):
                    stable_gaze = 'LEFT'

            if stable_gaze is not None:
                # register symbol
                symbol = '.' if stable_gaze == 'RIGHT' else '-'
                current_time = time.time()
                # Avoid registering repeated symbols too quickly
                if last_symbol_time is None or (current_time - last_symbol_time) > 0.5:
                    current_sequence += symbol
                    last_symbol_time = current_time
                    print(f"Registered symbol: {symbol}  Current sequence: {current_sequence}")

            # Blink detection: small opening -> blink
            is_blinked = opening < BLINK_EAR_THRESHOLD
            blink_queue.append(is_blinked)
            if len(blink_queue) == blink_queue.maxlen and all(blink_queue):
                # A blink was detected
                # Only trigger on transition from unblinked to blinked
                if not blink_state:
                    # process current sequence
                    if current_sequence:
                        letter = decode_morse(current_sequence)
                        decoded_text += letter
                        print(f"Decoded '{current_sequence}' -> '{letter}'")
                    else:
                        # no current morse symbols: treat blink as space
                        decoded_text += ' '
                        print("Blink with empty sequence -> space")

                    current_sequence = ''
                    last_symbol_time = None
                    last_print_time = time.time()

                blink_state = True
            else:
                blink_state = False

            # Clear sequence if idle for too long
            if last_symbol_time and (time.time() - last_symbol_time) > SYMBOL_TIMEOUT and current_sequence:
                print(f"Sequence timed out: clearing '{current_sequence}'")
                current_sequence = ''
                last_symbol_time = None

            # Draw annotations
            # Draw face landmarks for debugging (comment this out if you want cleaner display)
            mp_drawing.draw_landmarks(
                frame,
                results.multi_face_landmarks[0],
                mp_face_mesh.FACEMESH_TESSELATION,
                landmark_drawing_spec=None,
                connection_drawing_spec=mp_drawing.DrawingSpec(color=(0,255,0), thickness=1, circle_radius=1)
            )

            # Overlay status text
            cv2.putText(frame, f"Gaze: {gaze_label}", (20, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (255,255,255), 2)
            cv2.putText(frame, f"Seq: {current_sequence}", (20, 70), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (255,255,255), 2)
            cv2.putText(frame, f"Decoded: {decoded_text}", (20, 110), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (200,200,0), 2)

        else:
            cv2.putText(frame, "No face detected", (20, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0,0,255), 2)

        cv2.imshow('Eye -> Morse (press q to quit)', frame)

        key = cv2.waitKey(1) & 0xFF
        if key == ord('q'):
            break

finally:
    cap.release()
    cv2.destroyAllWindows()

# -------------------------
# End of script
# -------------------------



# VSCode launch.json snippet (paste into .vscode/launch.json) for debugging:
# {
#     "version": "0.2.0",
#     "configurations": [
#         {
#             "name": "Python: Run eye_gesture_morse.py",
#             "type": "python",
#             "request": "launch",
#             "program": "${workspaceFolder}/eye_gesture_morse.py",
#             "console": "integratedTerminal"
#         }
#     ]
# }

# Tips:
# - If the script registers too many symbols, increase GAZE_STABILITY_FRAMES or the gaze thresholds.
# - If blinks are not detected reliably, increase BLINK_EAR_THRESHOLD slightly or change the eyelid landmark indices.
# - For deployment with low latency, reduce FRAME_WIDTH/HEIGHT to speed up processing.pip --version
