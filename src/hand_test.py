import math
import cv2
import mediapipe as mp

mp_hands = mp.solutions.hands
mp_draw = mp.solutions.drawing_utils
hands = mp_hands.Hands(max_num_hands=1,
                       min_detection_confidence=0.7,
                       min_tracking_confidence=0.6)

FINGER_TIPS = [8, 12, 16, 20]   # index, middle, ring, pinky


def dist(a, b):
    return math.hypot(a.x - b.x, a.y - b.y)


def count_fingers(lm):
    """Count raised fingers for an upright hand."""
    up = 0
    # thumb: tip is farther from the pinky base than the thumb's middle joint
    if dist(lm[4], lm[17]) > dist(lm[3], lm[17]):
        up += 1
    # other fingers: tip is above the joint two steps below it
    for tip in FINGER_TIPS:
        if lm[tip].y < lm[tip - 2].y:
            up += 1
    return up


cap = cv2.VideoCapture(0)
while True:
    ok, frame = cap.read()
    if not ok:
        print("Could not read from the webcam")
        break
    frame = cv2.flip(frame, 1)                      # mirror view
    result = hands.process(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
    if result.multi_hand_landmarks:
        hand = result.multi_hand_landmarks[0]
        mp_draw.draw_landmarks(frame, hand, mp_hands.HAND_CONNECTIONS)
        n = count_fingers(hand.landmark)
        cv2.putText(frame, f"Fingers: {n}", (10, 40),
                    cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
    cv2.imshow("Hand test (press q to quit)", frame)
    if cv2.waitKey(1) & 0xFF == ord("q"):
        break

cap.release()
cv2.destroyAllWindows()