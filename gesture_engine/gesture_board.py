# gesture_board.py

# run this command to start the local API server:
# .\.venv\Scripts\Activate.ps1 

# uvicorn api_local.main:app --log-level debug

import os
from datetime import datetime
import threading

import cv2
import numpy as np
import requests  
from own_hand_detector import HandDetector
from event_client import send_gesture_event

# Board / camera config
BOARD_HEIGHT = 480
BOARD_WIDTH = 640
DRAW_RADIUS = 5  # thicker strokes so the model can actually read them

# Camera config
# 0 = default laptop cam, 1 = first external USB cam (usually)
CAMERA_INDEX = 0

API_SNAPSHOT_URL = "http://127.0.0.1:8000/snapshot/openai"


def capture_board_and_send(board: np.ndarray) -> None:

    try:
        os.makedirs("captures", exist_ok=True)

        timestamp = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
        filename = f"captures/board_{timestamp}.png"

        # Save board image for debugging / demo
        cv2.imwrite(filename, board)
        print(f"[CAPTURED] Saved → {filename}")

        # Send to local API (FastAPI + OpenAI)
        try:
            with open(filename, "rb") as f:
                resp = requests.post(
                    API_SNAPSHOT_URL,
                    files={"file": ("board.png", f, "image/png")},
                    timeout=20,
                )
            print("Snapshot API status:", resp.status_code)
            try:
                data = resp.json()
                print("Snapshot API response:", data)
            except Exception:
                print("Snapshot API raw text:", resp.text[:200])
        except Exception as e:
            print("Snapshot API error:", e)

    except Exception as e:
        print("Capture error:", e)


def run() -> None:
    board = np.zeros((BOARD_HEIGHT, BOARD_WIDTH, 3), np.uint8)
    detector = HandDetector(maxHands=1, detectionCon=0.8)

    # board display mode: False = normal blackboard, True = inverted (whiteboard)
    invert_mode = True

    # use external camera
    print(f"[CAMERA] Opening camera index {CAMERA_INDEX}...")
    video = cv2.VideoCapture(CAMERA_INDEX)
    if not video.isOpened():
        print(
            f"[ERROR] Could not open camera index {CAMERA_INDEX}. "
            f"Try changing CAMERA_INDEX (0, 1, 2, ...)."
        )
        return

    video.set(cv2.CAP_PROP_FRAME_WIDTH, BOARD_WIDTH)
    video.set(cv2.CAP_PROP_FRAME_HEIGHT, BOARD_HEIGHT)
    print("[CAMERA] Camera opened, starting loop.")

    state = "idle"
    prev_state = "idle"
    coords = None           # last fingertip coords (x, y)
    last_pixel_value = 0    # for "move" behavior

    # for smoother writing: remember previous point when writing
    prev_write_coords = None

    while True:
        ret, img = video.read()
        if not ret:
            print("[ERROR] Failed to read frame from camera.")
            break

        img = cv2.flip(img, 1)

        # remember previous state at the start of the frame
        prev_state = state

        hands = detector.findHands(img, draw=False)
        if hands:
            hand = hands[0]
            lm_list = hand["lmList"]

            if lm_list:
                # index fingertip
                x, y, _ = lm_list[8]
                coords = (x, y)
                finger_up = detector.fingersUp(hand)

                # WRITE ------------------------------------------------------
                if finger_up == [0, 1, 0, 0, 0]:
                    state = "write"
                    send_gesture_event("write", x, y, state)

                # ERASE ------------------------------------------------------
                elif finger_up == [0, 1, 1, 0, 0]:
                    state = "erase"
                    send_gesture_event("erase", x, y, state)

                # MOVE -------------------------------------------------------
                elif finger_up == [1, 1, 0, 0, 0]:
                    state = "move"
                    # NOTE: board is indexed as [row(y), col(x), channel]
                    last_pixel_value = board[y, x, 0]
                    send_gesture_event("move", x, y, state)

                # CLEAN ------------------------------------------------------
                elif finger_up == [1, 1, 1, 1, 1]:
                    state = "clean"
                    board[:, :, :] = 0
                    send_gesture_event("clean", 0, 0, state)
                    state = "idle"
                    prev_write_coords = None

                # everything else → idle (no capture gesture anymore)
                else:
                    state = "idle"
                    prev_write_coords = None

        # Draw based on gesture state
        if coords is not None:
            x, y = coords

            if state == "write":
                # draw continuous line between points for smoother letters
                if prev_write_coords is not None:
                    cv2.line(
                        board,
                        prev_write_coords,
                        (x, y),
                        (255, 255, 255),
                        thickness=DRAW_RADIUS * 2,
                    )
                else:
                    cv2.circle(board, (x, y), DRAW_RADIUS, (255, 255, 255), -1)

                prev_write_coords = (x, y)

            elif state == "erase":
                cv2.circle(board, (x, y), DRAW_RADIUS * 2, (0, 0, 0), -1)
                prev_write_coords = None

            elif state == "move":
                color = (255, 255, 255) if last_pixel_value != 0 else (0, 0, 0)
                cv2.circle(board, (x, y), DRAW_RADIUS, color, -1)
                prev_write_coords = None

            else:
                # not writing
                prev_write_coords = None

        # Prepare board for display (apply invert toggle only to the view)
        board_vis = board.copy()
        if invert_mode:
            board_vis = cv2.bitwise_not(board_vis)

        cv2.imshow("Video", img)
        cv2.imshow("board", board_vis)

        key = cv2.waitKey(1) & 0xFF

        # Quit on 'q' press
        if key == ord("q"):
            break

        # Capture board on 'c' (runs in background, board-only)
        elif key == ord("c"):
            print("[KEY] 'c' pressed → taking snapshot")
            board_copy = board.copy()
            threading.Thread(
                target=capture_board_and_send,
                args=(board_copy,),
                daemon=True,
            ).start()

        # Toggle inversion on 't'
        elif key == ord("t"):
            invert_mode = not invert_mode
            mode_label = "INVERTED (whiteboard)" if invert_mode else "NORMAL (blackboard)"
            print(f"[KEY] 't' pressed → board view = {mode_label}")

    video.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    run()
