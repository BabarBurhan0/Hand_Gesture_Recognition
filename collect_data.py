import cv2
import mediapipe as mp
import pandas as pd
import os

mp_hands = mp.solutions.hands
mp_drawing = mp.solutions.drawing_utils

# Data save file
DATA_FILE = "hand_gesture_data.csv"

def collect_data(gesture_name, samples=200):
    cap = cv2.VideoCapture(0)
    hands = mp_hands.Hands(max_num_hands=1)
    
    collected = 0
    all_data = []

    while cap.isOpened() and collected < samples:
        ret, frame = cap.read()
        if not ret:
            break

        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        results = hands.process(rgb)

        if results.multi_hand_landmarks:
            for hand_landmarks in results.multi_hand_landmarks:
                # Extract landmarks
                landmarks = []
                for lm in hand_landmarks.landmark:
                    landmarks.extend([lm.x, lm.y, lm.z])
                
                all_data.append([gesture_name] + landmarks)
                collected += 1

                mp_drawing.draw_landmarks(frame, hand_landmarks, mp_hands.HAND_CONNECTIONS)

        cv2.putText(frame, f"Gesture: {gesture_name}, Samples: {collected}/{samples}", (10, 30),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)
        cv2.imshow("Collecting Data", frame)

        if cv2.waitKey(1) & 0xFF == 27:  # ESC to stop
            break

    cap.release()
    cv2.destroyAllWindows()

    # Save data
    df = pd.DataFrame(all_data)
    if os.path.exists(DATA_FILE):
        df.to_csv(DATA_FILE, mode="a", header=False, index=False)
    else:
        df.to_csv(DATA_FILE, index=False)

# Example run
gesture = input("Enter gesture name (e.g. palm/fist/victory): ")
collect_data(gesture)
