# engine/tts_local.py

"""
Local TTS is DISABLED for now.

We keep the same speak() interface so the rest of the code
(api_local.main, snapshot endpoint, etc.) doesn't need to change,
but nothing is actually spoken out loud.
"""

def speak(text: str) -> None:
    if not text:
        return
    # Just log to console so you can still see what *would* be spoken
    print(f"[TTS DISABLED] {text!r}")


def speak_blocking(text: str) -> None:
    # For compatibility if anything imports this later
    speak(text)


def shutdown() -> None:
    # Nothing to clean up, placeholder for old API
    print("[TTS DISABLED] shutdown() called (no-op)")
