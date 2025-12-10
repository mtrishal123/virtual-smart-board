# event_client.py

import os
import requests

# Base URL of the local FastAPI server.
# Can be overridden by environment variable if needed.
API_BASE = os.getenv("VSB_API_BASE", "http://127.0.0.1:8000")

# Flip this to True if you actually want to debug gesture event failures.
DEBUG_EVENTS = False

def send_gesture_event(gesture: str, x: int, y: int, state: str) -> None:
    """
    Fire-and-forget telemetry about gesture changes.

    Called very frequently from the gesture loop, so:
      - Uses a small timeout.
      - Swallows errors unless DEBUG_EVENTS is True.
      - Never raises, to avoid breaking the main engine.
    """
    payload = {
        "gesture": gesture,
        "x": int(x),
        "y": int(y),
        "state": state,
    }

    try:
        requests.post(
            f"{API_BASE}/gesture/event",
            json=payload,
            timeout=0.5,  # keep this low so the UI never feels laggy
        )
    except requests.exceptions.Timeout:
        if DEBUG_EVENTS:
            print("[GESTURE EVENT] timeout (ignored)")
    except Exception as e:
        if DEBUG_EVENTS:
            print("[GESTURE EVENT] error:", e)

# Old snapshot API (local OCR) is no longer used.
# Keeping a stub here in case you import it somewhere by mistake,
# but it clearly does nothing on purpose.

def send_snapshot(*args, **kwargs):
    """
    Deprecated: snapshot handling is now done by gesture_board.capture_board_and_send
    via /snapshot/openai. This function is kept only to avoid import errors.
    """
    if DEBUG_EVENTS:
        print("[send_snapshot] deprecated and not used.")
    return None
