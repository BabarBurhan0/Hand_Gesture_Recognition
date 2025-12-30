# realtime_test.py
import cv2
import mediapipe as mp
import joblib
import numpy as np
from collections import deque

MODEL_PATH = "models/gesture_model.pkl"  # jo model aapne train karke save kiya tha

# --- load model ---
try:
    model = joblib.load(MODEL_PATH)
except Exception as e:
    print(f"❌ Could not load model: {MODEL_PATH}")
    print("Error:", e)
    raise SystemExit(1)

# optional: check expected feature count (if available)
expected_feats = getattr(model, "n_features_in_", None)

# --- mediapipe init ---
mp_hands = mp.solutions.hands
mp_draw = mp.solutions.drawing_utils
hands = mp_hands.Hands(max_num_hands=1, min_detection_confidence=0.5)

# --- smoothing buffer (majority vote) ---
pred_buffer = deque(maxlen=7)  # last 7 predictions for smoothing

# --- start camera ---
cap = cv2.VideoCapture(0)  # agar default 0 na chale to 1 try karo

if not cap.isOpened():
    print("❌ Camera not opened. Try changing the index: cv2.VideoCapture(1)")
    raise SystemExit(1)

print("✅ Model loaded. Press ESC to quit.")

while True:
    ret, frame = cap.read()
    if not ret:
        print("❌ Camera frame not received")
        break

    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    results = hands.process(rgb)

    gesture_text = None
    conf_text = ""

    if results.multi_hand_landmarks:
        for hand_landmarks in results.multi_hand_landmarks:
            # extract 21 landmarks (x,y,z) in same order as collector
            landmarks = []
            for lm in hand_landmarks.landmark:
                landmarks.extend([lm.x, lm.y, lm.z])

            # basic check
            if expected_feats is not None and len(landmarks) != expected_feats:
                cv2.putText(frame, f"Feature mismatch: got {len(landmarks)} expected {expected_feats}",
                            (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0,0,255), 2)
            else:
                # predict
                try:
                    pred = model.predict([landmarks])[0]
                    pred_buffer.append(pred)
                    # majority vote
                    if pred_buffer:
                        # most common element
                        gesture_text = max(set(pred_buffer), key=pred_buffer.count)
                    # try to show confidence if model has predict_proba
                    if hasattr(model, "predict_proba"):
                        probs = model.predict_proba([landmarks])[0]
                        maxp = probs.max()
                        conf_text = f"{maxp:.2f}"
                except Exception as e:
                    gesture_text = f"ERR"
                    conf_text = str(e)

            # draw landmarks
            mp_draw.draw_landmarks(frame, hand_landmarks, mp_hands.HAND_CONNECTIONS)

    # display prediction
    if gesture_text:
        display = f"Gesture: {gesture_text}"
        if conf_text:
            display += f" ({conf_text})"
        cv2.putText(frame, display, (10, 50), cv2.FONT_HERSHEY_SIMPLEX, 1, (0,255,0), 2)

    cv2.imshow("Realtime Gesture Recognition", frame)
    if cv2.waitKey(1) & 0xFF == 27:  # ESC
        break

cap.release()
cv2.destroyAllWindows()
