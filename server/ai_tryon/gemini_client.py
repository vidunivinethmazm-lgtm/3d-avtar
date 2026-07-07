"""Gemini ("Nano Banana" / Gemini 2.5 Flash Image) client for the AI try-on
step (`POST /api/ai-tryon`, see `server/app.py`).

Two modes, selected by the AI_TRYON_MOCK env var (default "1"):

- mock (default): `generate_tryon_image` returns the person photo unchanged.
  No network call, no GEMINI_API_KEY needed - lets the endpoint and the
  mobile app run end-to-end without any Gemini access.
- real (AI_TRYON_MOCK=0): calls the real Gemini `generateContent` API.
  Requires GEMINI_API_KEY (see https://ai.google.dev/).
"""

import base64
import os

import requests

MOCK = os.environ.get("AI_TRYON_MOCK", "1") != "0"
GEMINI_API_KEY = os.environ.get("GEMINI_API_KEY")
GEMINI_MODEL = os.environ.get("GEMINI_MODEL", "gemini-3.1-flash-image")
GEMINI_API_URL = (
    f"https://generativelanguage.googleapis.com/v1beta/models/{GEMINI_MODEL}:generateContent"
)

PROMPT = (
    "Using the first image as the reference person and the remaining "
    "image(s) as reference garment(s), generate one photorealistic, "
    "front-facing, full-body image of the same person wearing that garment. "
    "Neutral standing pose, arms relaxed, plain light-gray studio "
    "background, whole head, body, legs and feet visible, no cropping."
)


def generate_tryon_image(person_image: bytes, clothing_images: list[bytes]) -> bytes:
    """Returns image bytes (PNG/JPEG) of one generated full-body try-on image.

    `clothing_images` must contain at least one image; additional garments
    are sent as extra reference images in the same prompt.
    """
    if MOCK:
        return person_image

    if not GEMINI_API_KEY:
        raise RuntimeError("GEMINI_API_KEY is required when AI_TRYON_MOCK=0")

    if not clothing_images:
        raise RuntimeError("at least one clothing image is required")

    parts = [{"text": PROMPT}, _inline_image_part(person_image)]
    parts.extend(_inline_image_part(image) for image in clothing_images)

    response = requests.post(
        GEMINI_API_URL,
        headers={"x-goog-api-key": GEMINI_API_KEY, "Content-Type": "application/json"},
        json={
            "contents": [{"role": "user", "parts": parts}],
            "generationConfig": {"responseModalities": ["TEXT", "IMAGE"]},
        },
        timeout=60,
    )
    try:
        response.raise_for_status()
    except requests.HTTPError as exc:
        raise RuntimeError(f"Gemini API returned {response.status_code}: {response.text}") from exc

    return _extract_image(response.json())


def _extract_image(data: dict) -> bytes:
    """Extracts the first inline image from a Gemini `generateContent`
    response body, raising a clear `RuntimeError` if the prompt was blocked,
    generation stopped early, or the response contains no image part.
    """
    candidates = data.get("candidates") or []
    if not candidates:
        block_reason = data.get("promptFeedback", {}).get("blockReason")
        if block_reason:
            raise RuntimeError(f"Gemini blocked the prompt: {block_reason}")
        raise RuntimeError("Gemini response contained no candidates")

    texts = []
    for candidate in candidates:
        finish_reason = candidate.get("finishReason")
        if finish_reason and finish_reason not in {"STOP", "MAX_TOKENS"}:
            raise RuntimeError(f"Gemini generation stopped with finishReason={finish_reason}")
        for part in candidate.get("content", {}).get("parts", []):
            inline_data = part.get("inlineData") or part.get("inline_data")
            if inline_data and inline_data.get("data"):
                return base64.b64decode(inline_data["data"])
            if part.get("text"):
                texts.append(part["text"])

    if texts:
        raise RuntimeError(f"Gemini returned text instead of an image: {' '.join(texts)}")
    raise RuntimeError("Gemini response contained no image")


def _inline_image_part(image_bytes: bytes) -> dict:
    return {
        "inlineData": {
            "mimeType": "image/png",
            "data": base64.b64encode(image_bytes).decode("ascii"),
        }
    }
