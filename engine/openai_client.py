# engine/openai_client.py

import base64
import os
from openai import OpenAI

client = OpenAI(api_key=os.getenv("OPENAI_API_KEY"))

VISION_MODEL = "gpt-4.1-mini"   # vision-capable
TEXT_MODEL = "gpt-4.1-mini"


def recognize_board_image(image_bytes: bytes) -> str:
    """
    Run vision OCR on the board image and return ONLY the handwritten text.
    The board may be black with white ink, or white with dark ink (inverted view).
    """
    b64 = base64.b64encode(image_bytes).decode("utf-8")

    resp = client.chat.completions.create(
        model=VISION_MODEL,
        temperature=0,
        max_tokens=128,
        messages=[
            {
                "role": "system",
                "content": (
                    "You are reading text from a digital classroom board. "
                    "The image may be a black board with white text or a white board with dark text. "
                    "Your job is pure OCR: extract ONLY the handwritten English text. "
                    "Preserve line breaks if they look meaningful (like separate bullet points or sentences). "
                    "Do NOT add headers, commentary, or quotes. "
                    "Output plain text only."
                ),
            },
            {
                "role": "user",
                "content": [
                    {
                        "type": "text",
                        "text": (
                            "Extract only the handwritten text from this board image. "
                            "Ignore borders, UI, hands, faces, or camera artifacts. "
                            "Return just the text, nothing else."
                        ),
                    },
                    {
                        "type": "image_url",
                        "image_url": {
                            "url": f"data:image/png;base64,{b64}"
                        },
                    },
                ],
            },
        ],
    )

    return (resp.choices[0].message.content or "").strip()


def rewrite_or_answer(text: str) -> str:
    """
    Take the raw board text and either:
      - rewrite it more clearly, OR
      - answer it, if it looks like a question or command.

    Output rules:
      - Max ~2 short sentences (about 40–50 words).
      - No markdown, no bullet points, no emojis.
      - Keep it classroom-friendly and direct.
    """
    resp = client.chat.completions.create(
        model=TEXT_MODEL,
        temperature=0.4,
        max_tokens=128,
        messages=[
            {
                "role": "system",
                "content": (
                    "You are connected to a classroom smart board. "
                    "The board text is short and informal. "
                    "If it is a question or command, answer it clearly and briefly. "
                    "If it is a rough note or phrase, rewrite it into one clear, correct sentence. "
                    "Stay under about 2 short sentences. "
                    "Use plain text only: no bullets, no markdown, no emojis."
                ),
            },
            {
                "role": "user",
                "content": text,
            },
        ],
    )

    return (resp.choices[0].message.content or "").strip()
