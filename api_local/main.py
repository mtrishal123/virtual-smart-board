# api_local/main.py

from fastapi import FastAPI, UploadFile, File
from pydantic import BaseModel
from datetime import datetime
import json
import os
import requests
from typing import Optional

from engine.openai_client import recognize_board_image, rewrite_or_answer
#from engine.tts_local import speak

app = FastAPI(title="VSB Local API")

LOG_PATH = "api_local/logs/run_log.json"
SNAPSHOT_DIR = "captures"  
os.makedirs(SNAPSHOT_DIR, exist_ok=True)



def log_event(event_type: str, payload: dict) -> None:
    """Append a JSON log line for debugging / analysis."""
    os.makedirs(os.path.dirname(LOG_PATH), exist_ok=True)
    entry = {
        "timestamp": datetime.now().isoformat(),
        "event": event_type,
        "payload": payload,
    }
    with open(LOG_PATH, "a", encoding="utf-8") as f:
        f.write(json.dumps(entry) + "\n")


class GestureEvent(BaseModel):
    gesture: str
    x: int
    y: int
    state: str


class SnapshotOpenAIResult(BaseModel):
    status: str
    recognized_text: Optional[str]
    llm_response: Optional[str]
    saved_as: str
    #tts_error: Optional[str] = None


# ------------------- Basic endpoints -------------------

@app.get("/health")
def health_check():
    msg = {"status": "ok", "engine": "vsb_local_api"}
    log_event("health_check", msg)
    print("[API] /health called")
    return msg


@app.post("/gesture/event")
def receive_gesture(event: GestureEvent):
    data = event.dict()
    log_event("gesture_event", data)
    print(f"[API] /gesture/event → {data}")
    return {"status": "received"}


# ------------------- OpenAI snapshot endpoint -------------------

@app.post("/snapshot/openai", response_model=SnapshotOpenAIResult)
async def snapshot_openai(file: UploadFile = File(...)):
    """
    Receives a PNG of the board, sends it to OpenAI Vision,
    then sends the recognized text to OpenAI Text,
    triggers local TTS, and returns JSON.
    """
    # 1. Save uploaded file for debugging / demo
    timestamp = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
    safe_name = file.filename or "board.png"
    filename = f"{timestamp}_{safe_name}"
    save_path = os.path.join(SNAPSHOT_DIR, filename)

    content = await file.read()
    with open(save_path, "wb") as f:
        f.write(content)

    print(f"[API] Saved snapshot → {save_path}")

    # 2. Call OpenAI Vision to extract text
    try:
        raw_text = recognize_board_image(content) or ""
        raw_text = raw_text.strip()
        print(f"[OPENAI] Recognized text: {raw_text!r}")
    except Exception as e:
        log_event("snapshot_openai_error", {"step": "vision", "error": str(e)})
        return SnapshotOpenAIResult(
            status="error",
            recognized_text=None,
            llm_response=None,
            saved_as=save_path,
            #tts_error=f"Vision error: {e}",
        )

    # 3. Call OpenAI Text to answer / rewrite (only if we got something)
    llm_resp: Optional[str] = None
    if raw_text:
        try:
            llm_resp = rewrite_or_answer(raw_text) or ""
            llm_resp = llm_resp.strip()
            print(f"[OPENAI] LLM response: {llm_resp!r}")
        except Exception as e:
            log_event("snapshot_openai_error", {"step": "text", "error": str(e)})
            llm_resp = None
    else:
        print("[OPENAI] No text recognized; skipping LLM step.")

    # 4. Trigger local TTS with the final response (if any)
    #tts_error: Optional[str] = None
    #if llm_resp:
    #    try:
            # Non-blocking: our TTS implementation queues this in a background thread
    #        speak(llm_resp)
    #    except Exception as e:
    #        tts_error = str(e)
    #        log_event("snapshot_openai_error", {"step": "tts", "error": tts_error})#

    # 5. Log and return
    event_payload = {
        "filename": filename,
        "size_bytes": len(content),
        "recognized_text": raw_text,
        "llm_response": llm_resp,
        #"tts_error": tts_error,
    }
    log_event("snapshot_openai", event_payload)
    print(f"[API] /snapshot/openai -> {event_payload}")

    return SnapshotOpenAIResult(
        status="ok",
        recognized_text=raw_text,
        llm_response=llm_resp,
        saved_as=save_path,
        #tts_error=tts_error,
    )
