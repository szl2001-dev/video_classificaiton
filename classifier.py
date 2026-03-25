import io
import json
from PIL import Image

from categories import (
    get_category_list_text, get_primary_enum_text, get_secondary_enum_text,
    PRIMARY_CATEGORIES, SECONDARY_CATEGORIES,
)

_PRIMARY_SET = set(PRIMARY_CATEGORIES)
_SECONDARY_SET = set(SECONDARY_CATEGORIES)


CLASSIFICATION_PROMPT = """You are a video classification expert. Analyze the following video frames and classify them using ONLY the categories listed below. You are STRICTLY FORBIDDEN from inventing, creating, or using any category not explicitly listed here.

## CLOSED-SET Primary Categories (ONLY these {num_primary} are valid — NO others allowed)
{primary_enum}

## CLOSED-SET Secondary Categories (ONLY these {num_secondary} are valid — NO others allowed)
{secondary_enum}

## Primary → Sub-category Mapping (for reference)
{category_list}

## Output Requirements
Output in JSON format:
{{
  "primary_categories": [{{"category": "PrimaryName", "confidence": 0.9}}, ...],
  "secondary_categories": [{{"category": "PrimaryName-SecondaryName", "confidence": 0.85}}, ...],
  "video_caption": "A short description of the video content.",
  "talking_head": true/false
}}

## STRICT Rules
1. primary_categories: Select up to 5 primary categories, sorted by confidence descending. Every value MUST be copied verbatim from the CLOSED-SET Primary list above. If a category is not in that list, DO NOT use it.
2. secondary_categories: Select up to 5 secondary categories, sorted by confidence descending. Every value MUST be copied verbatim from the CLOSED-SET Secondary list above. **Each secondary category MUST strictly follow the format "[PrimaryName]-[SecondaryName]".** DO NOT invent, rephrase, or create new combinations. No cross-primary combinations or invented secondary values are allowed.
3. For every secondary category, its SecondaryName MUST be listed in the Sub-category Mapping of its PrimaryName. For example, if secondary category is "Food-[SecondaryName]", and [SecondaryName] must be one of the valid sub-categories under Sub-category Mapping['Food']. No cross-primary or invented secondary names are allowed.
4. confidence is a float between 0 and 1.
5. video_caption: Write a concise caption (1-2 sentences, under 50 words) describing the main content of the video.
6. talking_head: MUST always be present and MUST be either true or false — no other values are allowed, the default value is false. Set talking_head = true ONLY if ** at least 3 frames ** show the person/persons speaking directly to the camera with minimal background/scene change and the speaker is the dominant visual subject. ** Set talking_head = false if this frame-count threshold is not met OR if ANY of the following occurs: multiple people appear frequently, background or scene changes significantly, content mainly focuses on actions/objects/travel/gameplay/products rather than the speaker, frequent cuts or B-roll appear, or the speaker is not the dominant visual subject.**
7. Output ONLY the JSON, no other text.
8. **Use "Other" categories for primary or secondary as sparingly as possible. Only choose "Other" if the video content cannot be reasonably classified into any other valid category.**
9. ** CRUCIAL: Rules 1, 2, and 3 have the highest priority, which is mandatory and overrides other sorting or confidence considerations! **

## CRITICAL CONSTRAINT
You are operating in CLOSED-SET classification mode. The complete and exhaustive set of valid categories is listed above. You MUST NOT output any category string that does not appear character-for-character in the lists above. If the video does not clearly match any specific category, use the "Other" primary category or the relevant "XXX-Other" secondary category. NEVER hallucinate a new category name."""


def get_prompt_text() -> str:
    return CLASSIFICATION_PROMPT.format(
        num_primary=len(PRIMARY_CATEGORIES),
        num_secondary=len(SECONDARY_CATEGORIES),
        primary_enum=get_primary_enum_text(),
        secondary_enum=get_secondary_enum_text(),
        category_list=get_category_list_text(),
    )


def frames_to_jpeg_bytes(raw_frames, num_infer_frames: int = 4,
                         jpeg_quality: int = 70,
                         max_pixels: int = 512 * 28 * 28) -> list:
    """numpy frames → 均匀降采样 → 缩放 → JPEG bytes 列表（用于跨进程传递）"""
    n = len(raw_frames)
    if n >= num_infer_frames:
        indices = [int(i * (n - 1) / (num_infer_frames - 1))
                   for i in range(num_infer_frames)]
        raw_frames = [raw_frames[i] for i in indices]

    jpeg_list = []
    for f in raw_frames:
        img = Image.fromarray(f)
        w, h = img.size
        if w * h > max_pixels:
            ratio = (max_pixels / (w * h)) ** 0.5
            img = img.resize((max(1, int(w * ratio)), max(1, int(h * ratio))),
                             Image.LANCZOS)
        buf = io.BytesIO()
        img.save(buf, format="JPEG", quality=jpeg_quality)
        jpeg_list.append(buf.getvalue())
    return jpeg_list


def jpeg_bytes_to_pil(jpeg_list: list) -> list:
    """JPEG bytes → PIL Images"""
    return [Image.open(io.BytesIO(j)).convert('RGB') for j in jpeg_list]


def parse_classification_result(raw_text: str) -> dict:
    if not raw_text:
        return {"primary_categories": [], "secondary_categories": [],
                "video_caption": "", "error": "empty_response"}

    try:
        data = json.loads(raw_text)
        return _validate_result(data)
    except (json.JSONDecodeError, ValueError):
        pass

    try:
        start = raw_text.find('{')
        end = raw_text.rfind('}')
        if start != -1 and end != -1:
            data = json.loads(raw_text[start:end + 1])
            return _validate_result(data)
    except (json.JSONDecodeError, ValueError):
        pass

    return {"primary_categories": [], "secondary_categories": [],
            "video_caption": "", "talking_head": None, "error": f"json_parse_failed: {raw_text[:200]}"}


def _validate_result(data: dict) -> dict:
    result = {}

    primary = data.get("primary_categories", [])
    if isinstance(primary, list):
        result["primary_categories"] = [
            {"category": item["category"], "confidence": float(item.get("confidence", 0))}
            for item in primary[:5]
            if isinstance(item, dict) and item.get("category") in _PRIMARY_SET
        ]
    else:
        result["primary_categories"] = []

    secondary = data.get("secondary_categories", [])
    if isinstance(secondary, list):
        result["secondary_categories"] = [
            {"category": item["category"], "confidence": float(item.get("confidence", 0))}
            for item in secondary[:5]
            if isinstance(item, dict) and item.get("category") in _SECONDARY_SET
        ]
    else:
        result["secondary_categories"] = []

    result["video_caption"] = str(data.get("video_caption", ""))
    result["talking_head"] = str(data.get("talking_head", None))

    return result
