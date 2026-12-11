# Gesture Controller

Control slides and the mouse with hand gestures from a webcam. Built with
MediaPipe Hands, OpenCV and PyAutoGUI. Runs on CPU; no video is saved.



https://github.com/user-attachments/assets/01576022-955d-4eee-bf20-f7aaacf40fb5



## Gestures
| Gesture | Action |
|---|---|
| Open palm, swipe right / left | Next / previous slide (arrow keys) |
| Index finger only | Mouse pointer follows the fingertip |
| Thumb touches index fingertip | Click |

Control starts OFF. Press `c` in the camera window to toggle it, `q` to quit.
Moving the real mouse to the top-left corner stops the program.

## Run
    python -m venv venv
    venv\Scripts\activate
    pip install -r requirements.txt
    python src/gesture_control.py

## Results (self-tested, one user, indoor light)
- Swipe right: X/20 registered
- Swipe left: X/20 registered
- Click: X/20 registered
- False triggers: X in 1 minute of normal movement

## How it works
MediaPipe returns 21 hand landmarks per frame. Fingers are counted by comparing
fingertip and joint positions. A swipe is a large horizontal palm movement within
0.6 s; a click is thumb-index distance relative to hand size. Cooldowns (1 s for
swipes, 0.7 s for clicks) prevent repeated triggers.

## Limitations
- Works best with an upright hand facing the camera and good light.
- One hand only; tested on one person and one webcam.
- The pointer stays away from the top and bottom screen edges to avoid
  clicking window buttons by accident.
