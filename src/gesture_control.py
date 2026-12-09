import math
import time
from collections import deque

import cv2
import mediapipe as mp
import pyautogui

pyautogui.PAUSE = 0
SCREEN_W, SCREEN_H = pyautogui.size()

# ---- tuning knobs ----
SWIPE_DIST = 0.30       # how far the hand must travel (fraction of frame width)
SWIPE_WINDOW = 0.5      # seconds in which the travel must happen
SWIPE_COOLDOWN = 1.0    # seconds between swipes
CLICK_COOLDOWN = 0.7    # seconds between clicks
PINCH_RATIO = 0.25      # smaller = you must pinch harder to click
SMOOTH = 5              # bigger = smoother but slower pointer
MARGIN = 0.2            # ignore the outer 20% of the camera frame

mp_hands = mp.solutions.hands
mp_draw = mp.solutions.drawing_utils
hands = mp_hands.Hands(max_num_hands=1,
                       min_detection_confidence=0.7,
                       min_tracking_confidence=0.6)


def dist(a, b):
    return math.hypot(a.x - b.x, a.y - b.y)


def finger_states(lm):
    """[thumb, index, middle, ring, pinky] -> True if raised (upright hand)."""
    thumb = dist(lm[4], lm[17]) > dist(lm[3], lm[17])
    others = [lm[t].y < lm[t - 2].y for t in (8, 12, 16, 20)]
    return [thumb] + others


def get_mode(f):
    thumb, index, middle, ring, pinky = f
    if index and middle and ring and pinky:
        return "PALM"
    if index and not middle and not ring and not pinky:
        return "POINTER"
    return "IDLE"


def clamp(v, lo, hi):
    return max(lo, min(hi, v))


enabled = False
history = deque()
last_swipe = 0.0
last_click = 0.0
cursor = None
action = ""

cap = cv2.VideoCapture(0)
try:
    while True:
        ok, frame = cap.read()
        if not ok:
            print("Could not read from the webcam")
            break
        frame = cv2.flip(frame, 1)
        result = hands.process(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
        now = time.time()
        mode = "NONE"

        if result.multi_hand_landmarks:
            hand = result.multi_hand_landmarks[0]
            lm = hand.landmark
            mp_draw.draw_landmarks(frame, hand, mp_hands.HAND_CONNECTIONS)
            mode = get_mode(finger_states(lm))

            # ---- swipe with open palm ----
            if mode == "PALM":
                history.append((now, lm[0].x))
                while history and now - history[0][0] > SWIPE_WINDOW:
                    history.popleft()
                dx = history[-1][1] - history[0][1]
                if enabled and abs(dx) > SWIPE_DIST and now - last_swipe > SWIPE_COOLDOWN:
                    key = "right" if dx > 0 else "left"
                    pyautogui.press(key)
                    action = f"swipe -> {key}"
                    last_swipe = now
                    history.clear()
            else:
                history.clear()

            # ---- pointer and click with index finger ----
            if mode == "POINTER":
                tx = clamp((lm[8].x - MARGIN) / (1 - 2 * MARGIN), 0, 1)
                ty = clamp((lm[8].y - MARGIN) / (1 - 2 * MARGIN), 0, 1)
                target = (clamp(tx * SCREEN_W, 2, SCREEN_W - 3),
                          clamp(ty * SCREEN_H, 2, SCREEN_H - 3))
                if cursor is None:
                    cursor = target
                else:
                    cursor = (cursor[0] + (target[0] - cursor[0]) / SMOOTH,
                              cursor[1] + (target[1] - cursor[1]) / SMOOTH)
                hand_size = max(dist(lm[0], lm[9]), 1e-6)
                pinch = dist(lm[4], lm[8]) / hand_size < PINCH_RATIO
                if enabled:
                    pyautogui.moveTo(cursor[0], cursor[1])
                    if pinch and now - last_click > CLICK_COOLDOWN:
                        pyautogui.click()
                        action = "click"
                        last_click = now
            else:
                cursor = None
        else:
            history.clear()
            cursor = None

        status = "CONTROL: ON" if enabled else "CONTROL: OFF (press c)"
        cv2.putText(frame, status, (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.8,
                    (0, 255, 0) if enabled else (0, 0, 255), 2)
        cv2.putText(frame, f"Mode: {mode}   Last: {action}", (10, 65),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 0), 2)
        cv2.imshow("Gesture control (c = on/off, q = quit)", frame)

        k = cv2.waitKey(1) & 0xFF
        if k == ord("q"):
            break
        if k == ord("c"):
            enabled = not enabled
            history.clear()
except pyautogui.FailSafeException:
    print("Stopped: mouse moved to the top-left corner (safety stop).")
finally:
    cap.release()
    cv2.destroyAllWindows()