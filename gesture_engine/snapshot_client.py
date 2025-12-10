# snapshot_client.py

import requests
from pathlib import Path

# Base URL of the local FastAPI server
API_BASE = "http://127.0.0.1:8000"

# Endpoint that runs vision + LLM + TTS for a board snapshot
SNAPSHOT_ENDPOINT = "/snapshot/openai"


def send_snapshot_to_api(filepath: str) -> None:
    """
    Send a PNG snapshot of the BOARD to the local snapshot API and print the response.

    Expected server behavior:
      - Accepts 'file' (image/png)
      - Runs OCR + LLM on the board
      - Optionally triggers local TTS
      - Returns a small JSON payload describing what it did
    """
    path = Path(filepath)

    if not path.exists():
        print(f"[SNAPSHOT] File not found: {filepath}")
        return

    url = f"{API_BASE}{SNAPSHOT_ENDPOINT}"
    print(f"[SNAPSHOT] Sending {path} → {url}")

    try:
        with path.open("rb") as f:
            files = {
                "file": (path.name, f, "image/png"),
            }
            resp = requests.post(
                url,
                files=files,
                timeout=30,  # local model / TTS may take a second or two
            )

        print("[SNAPSHOT] API status:", resp.status_code)

        try:
            data = resp.json()
            print("[SNAPSHOT] API response JSON:", data)
        except Exception:
            print("[SNAPSHOT] Non-JSON response:", resp.text[:200])

    except Exception as e:
        print("[SNAPSHOT] API error:", e)
