"""Validation and encoding of the screenshots attached to a chat message."""

import base64

MAX_SCREENSHOTS = 10
# Anthropic accepts at most 10 MB per image after base64 encoding, which adds a third.
MAX_SCREENSHOT_BYTES = 7 * 1024 * 1024
# Every screenshot at its maximum size, plus room for the message and form boundaries.
MAX_CHAT_REQUEST_BYTES = MAX_SCREENSHOTS * MAX_SCREENSHOT_BYTES + 2 * 1024 * 1024


class ScreenshotError(ValueError):
    pass


def read_screenshots(uploads):
    """Turn uploaded files into [{"name", "mime", "data"}], or raise ScreenshotError."""
    uploads = [upload for upload in uploads if upload and upload.filename]
    if len(uploads) > MAX_SCREENSHOTS:
        raise ScreenshotError(f"Attach at most {MAX_SCREENSHOTS} screenshots per message.")

    screenshots = []
    for upload in uploads:
        data = upload.stream.read(MAX_SCREENSHOT_BYTES + 1)
        if len(data) > MAX_SCREENSHOT_BYTES:
            raise ScreenshotError(f"{upload.filename} is larger than {MAX_SCREENSHOT_BYTES // (1024 * 1024)} MB.")
        mime = _image_mime(data)
        if not mime:
            raise ScreenshotError(f"{upload.filename} is not a PNG, JPEG, WebP or GIF image.")
        screenshots.append({"name": upload.filename, "mime": mime, "data": data})
    return screenshots


def responses_image_parts(screenshots):
    """Content parts for the OpenAI Responses API."""
    parts = []
    for number, screenshot in enumerate(screenshots, start=1):
        parts.append({"type": "input_text", "text": f"Screenshot {number}:"})
        parts.append({"type": "input_image", "image_url": _data_url(screenshot), "detail": "auto"})
    return parts


def chat_image_parts(screenshots):
    """Content parts for OpenAI-compatible chat completions APIs."""
    parts = []
    for number, screenshot in enumerate(screenshots, start=1):
        parts.append({"type": "text", "text": f"Screenshot {number}:"})
        parts.append({"type": "image_url", "image_url": {"url": _data_url(screenshot)}})
    return parts


def anthropic_image_blocks(screenshots):
    """Content blocks for the Anthropic Messages API."""
    blocks = []
    for number, screenshot in enumerate(screenshots, start=1):
        source = {"type": "base64", "media_type": screenshot["mime"], "data": _base64(screenshot)}
        blocks.append({"type": "text", "text": f"Screenshot {number}:"})
        blocks.append({"type": "image", "source": source})
    return blocks


def _base64(screenshot):
    return base64.b64encode(screenshot["data"]).decode("ascii")


def _data_url(screenshot):
    return f"data:{screenshot['mime']};base64,{_base64(screenshot)}"


def _image_mime(data):
    """Identify the image from its content; the browser-supplied type is not trusted."""
    if data.startswith(b"\x89PNG\r\n\x1a\n"):
        return "image/png"
    if data.startswith(b"\xff\xd8\xff"):
        return "image/jpeg"
    if data[:4] == b"RIFF" and data[8:12] == b"WEBP":
        return "image/webp"
    if data.startswith((b"GIF87a", b"GIF89a")):
        return "image/gif"
    return None
