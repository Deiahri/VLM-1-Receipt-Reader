"""
receipt_extractor.py — VLM receipt extraction, the whole pipeline in one file.

This is the diagram as code: preprocess -> VLM call (schema-constrained) ->
validate (schema + arithmetic) -> route (store vs. human review).

SETUP
    uv sync                  # installs anthropic + pillow + python-dotenv
    cp .env.example .env     # then set ANTHROPIC_API_KEY="sk-ant-..." in .env

RUN
    python receipt_extractor.py path/to/receipt.jpg

The only AI step is `extract()`. Everything else is deterministic code you
control — which is what makes this pattern reliable at less-than-perfect model
accuracy.
"""

import base64
import io
import json
import sys

from anthropic import Anthropic
from PIL import Image, ImageOps

from env import env

client = Anthropic(api_key=env.ANTHROPIC_API_KEY)  # validated in env.py

# Sonnet is the cost-sensible default for high-volume extraction.
# Switch to "claude-opus-4-8" for the hardest scans (faint thermal paper,
# handwriting, dense multi-column receipts).
MODEL = "claude-sonnet-4-6"

# ---------------------------------------------------------------------------
# 1. SCHEMA — the exact shape you want back. Every field is nullable so the
#    model has a legitimate way to say "I couldn't read this" instead of
#    inventing a value.
# ---------------------------------------------------------------------------
RECEIPT_SCHEMA = {
    "type": "object",
    "properties": {
        "merchant": {"type": ["string", "null"]},
        "date": {"type": ["string", "null"], "description": "ISO 8601, YYYY-MM-DD"},
        "currency": {"type": ["string", "null"], "description": "ISO 4217, e.g. USD"},
        "line_items": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "description": {"type": ["string", "null"]},
                    "quantity": {"type": ["number", "null"]},
                    "unit_price": {"type": ["number", "null"]},
                    "amount": {"type": ["number", "null"]},
                },
                "required": ["description", "amount"],
            },
        },
        "subtotal": {"type": ["number", "null"]},
        "tax": {"type": ["number", "null"]},
        "total": {"type": ["number", "null"]},
    },
    "required": ["merchant", "date", "total", "line_items"],
}


# ---------------------------------------------------------------------------
# 2. PREPROCESS — quietly controls both cost and accuracy.
#    Resize to 1568px on the long edge (bigger rarely helps text, just costs
#    more) and honor EXIF rotation so a phone photo isn't sideways.
# ---------------------------------------------------------------------------
def prep_image(path: str, max_edge: int = 1568) -> str:
    img = Image.open(path)
    img = ImageOps.exif_transpose(img)  # fix rotation from phone cameras
    img = img.convert("RGB")
    w, h = img.size
    scale = min(1.0, max_edge / max(w, h))
    if scale < 1.0:
        img = img.resize((int(w * scale), int(h * scale)))
    buf = io.BytesIO()
    img.save(buf, format="JPEG", quality=85)
    return base64.standard_b64encode(buf.getvalue()).decode()


# ---------------------------------------------------------------------------
# 3. VLM CALL — the one AI step. A forced tool call guarantees we get our
#    schema back instead of free-form prose. (Anthropic's newer "structured
#    outputs" feature can do the same via output_config.format; forced tool
#    use shown here is the most widely-supported approach.)
# ---------------------------------------------------------------------------
def extract(path: str) -> dict:
    b64 = prep_image(path)
    msg = client.messages.create(
        model=MODEL,
        max_tokens=2048,
        tools=[
            {
                "name": "record_receipt",
                "description": "Record structured data extracted from a receipt image.",
                "input_schema": RECEIPT_SCHEMA,
            }
        ],
        tool_choice={"type": "tool", "name": "record_receipt"},
        messages=[
            {
                "role": "user",
                # Image before text performs best.
                "content": [
                    {
                        "type": "image",
                        "source": {"type": "base64", "media_type": "image/jpeg", "data": b64},
                    },
                    {
                        "type": "text",
                        "text": (
                            "Extract this receipt using the record_receipt tool. "
                            "Transcribe only what is visibly printed. If a field is "
                            "missing or unreadable, return null. Never guess a value."
                        ),
                    },
                ],
            }
        ],
    )
    for block in msg.content:
        if block.type == "tool_use":
            return block.input
    raise RuntimeError("Model did not return structured output")


# ---------------------------------------------------------------------------
# 4. VALIDATE — cheap, deterministic checks that catch most hallucinations.
#    The arithmetic checks are the heart of it: the model can fake a number,
#    but it can't make fake numbers add up.
# ---------------------------------------------------------------------------
def validate(r: dict) -> list[str]:
    issues = []
    items = r.get("line_items") or []
    sum_items = sum((i.get("amount") or 0) for i in items)
    subtotal = r.get("subtotal")
    tax = r.get("tax") or 0
    total = r.get("total")

    if subtotal is not None and abs(sum_items - subtotal) > 0.02:
        issues.append(f"line items sum to {sum_items:.2f} but subtotal is {subtotal}")
    if total is not None and subtotal is not None and abs((subtotal + tax) - total) > 0.02:
        issues.append(f"subtotal+tax = {subtotal + tax:.2f} but total is {total}")
    for field in ("merchant", "date", "total"):
        if r.get(field) in (None, ""):
            issues.append(f"missing required field: {field}")
    return issues


# ---------------------------------------------------------------------------
# 5. ROUTE — clean records get stored; anything questionable goes to review.
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    if len(sys.argv) < 2:
        sys.exit("usage: python receipt_extractor.py <image_path>")

    data = extract(sys.argv[1])
    issues = validate(data)

    print(json.dumps(data, indent=2))
    if issues:
        print("\n[NEEDS HUMAN REVIEW]")
        for i in issues:
            print("  -", i)
    else:
        print("\n[OK] passed validation -> safe to store")