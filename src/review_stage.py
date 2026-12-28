"""Local visual quality review of rendered album spreads."""

import base64
import glob
import hashlib
import io
import json
import os
import re
import subprocess
import time
from datetime import datetime, timezone
from pathlib import Path

import requests
from PIL import Image, ImageDraw, ImageFont, ImageOps

from db import connect
from progress import ProgressReporter
from qwen_stage import CONTEXT_SIZE, GPU_LAYERS, LLAMA_SERVER, MODEL_LOCK, MODEL_PATH, MMPROJ_PATH

REVIEW_MODEL_PATH = os.environ.get("ALBUM_STUDIO_REVIEW_MODEL", MODEL_PATH)
REVIEW_MMPROJ_PATH = os.environ.get("ALBUM_STUDIO_REVIEW_MMPROJ", MMPROJ_PATH)
REVIEW_CONTEXT_SIZE = os.environ.get("ALBUM_STUDIO_REVIEW_CONTEXT_SIZE", CONTEXT_SIZE)
REVIEW_GPU_LAYERS = os.environ.get("ALBUM_STUDIO_REVIEW_GPU_LAYERS", GPU_LAYERS)
REVIEW_PORT = 8091
REVIEW_BASE_URL = f"http://127.0.0.1:{REVIEW_PORT}"
BATCH_SIZE = 4
FINDING_LIMIT = 3
TILE_SIZE = (640, 400)
FINDING_CATEGORIES = {
    "repetition", "framing", "gaze", "caption", "story_flow", "visual_quality", "other",
}
SEVERITIES = {"low", "medium", "high"}
SOURCE_BATCH_SIZE = 4

SYSTEM_PROMPT = (
    "You are a cautious visual quality reviewer for a printed event photo album. "
    "Review every spread shown in the contact sheet, using the full event sequence as "
    "context and the provided batch metadata and images as primary evidence. Candid moments are valuable; do not "
    "recommend removing a photo only because someone is looking away. Flag only clear, "
    "actionable concerns such as an obvious duplicate/repetition, an awkwardly clipped "
    "subject, a posed portrait where a better framing or expression is evident, a caption "
    "that conflicts with the visible moment, or a clear story-flow gap. Contact-sheet "
    "thumbnails are limited evidence: use low severity or do not flag details that cannot "
    "be judged confidently. Do not invent photos, spread numbers, slots, or events. "
    "Return at most three highest-priority findings for the batch. Return ONLY JSON (no markdown): "
    '{"findings":[{"spread":1,"slot":null,"category":"framing",'
    '"severity":"medium","evidence":"short visual evidence",'
    '"suggestion":"specific correction for the editor"}]}. '
    "Use an empty findings array when there are no clear issues. Each finding must refer "
    "to one spread and, when relevant, an existing slot from the metadata."
)

CHECKPOINT_PROMPTS = {
    "qwen": (
        "You are checking local AI photo annotations against the visible source photos. "
        "Report only clear mismatches in event tag, description, album-worthiness, or "
        "camera-attention label. Do not penalize candid photos for looking away. "
        "Refer to photos only by exact filename from the metadata. Return at most three "
        "findings as JSON: "
        '{"findings":[{"filename":"photo.jpg","category":"other","severity":"medium",'
        '"evidence":"short visual evidence","suggestion":"specific correction"}]}.'
    ),
    "spread": (
        "You are reviewing a proposed event photo-album spread using its source photos. "
        "Check whether the assigned photos fit the event and one another, whether an "
        "obvious duplicate or unsuitable choice is present, and whether the hero is a "
        "good lead image. This is a photo-selection review, not a crop/layout rendering "
        "review. Refer only to the spread and slot names in metadata. Return at most "
        "three findings as JSON: "
        '{"findings":[{"spread":1,"slot":"hero","category":"story_flow",'
        '"severity":"medium","evidence":"short visual evidence",'
        '"suggestion":"specific correction"}]}.'
    ),
}


def model_label() -> str:
    return Path(REVIEW_MODEL_PATH).name


def uses_separate_model() -> bool:
    return (
        Path(REVIEW_MODEL_PATH).resolve() != Path(MODEL_PATH).resolve()
        or Path(REVIEW_MMPROJ_PATH).resolve() != Path(MMPROJ_PATH).resolve()
    )


def _spread_path(rendered_dir: str, number: int, layout: str | None = None) -> str | None:
    if layout:
        expected = os.path.join(rendered_dir, f"spread_{number:03d}_{layout}.jpg")
        return expected if Path(expected).is_file() else None
    matches = glob.glob(os.path.join(rendered_dir, f"spread_{number:03d}_*.jpg"))
    return matches[0] if matches else None


def album_signature(spreads_path: str, rendered_dir: str) -> str:
    digest = hashlib.sha256()
    digest.update(Path(spreads_path).read_bytes())
    for path in sorted(glob.glob(os.path.join(rendered_dir, "spread_[0-9]*_*.jpg"))):
        stat = Path(path).stat()
        digest.update(f"{Path(path).name}:{stat.st_size}:{stat.st_mtime_ns}".encode("utf-8"))
    return digest.hexdigest()


def _spread_metadata(conn, spread: dict) -> dict:
    slots = []
    for slot, info in spread.get("slots", {}).items():
        row = conn.execute(
            "SELECT event_tag, ai_description, camera_attention FROM photos WHERE filename = ?",
            (info["filename"],),
        ).fetchone()
        slots.append({
            "slot": slot,
            "filename": info["filename"],
            "event_tag": row[0] if row else None,
            "description": row[1] if row else None,
            "camera_attention": row[2] if row else None,
        })
    caption = spread.get("caption")
    if caption is None:
        caption = (spread.get("event") or "").replace("_", " ").title()
    return {
        "spread": spread["spread"],
        "event": spread.get("event") or "",
        "layout": spread.get("layout") or "",
        "caption": caption,
        "slots": slots,
    }


def build_contact_sheet(spreads: list[dict], rendered_dir: str) -> Image.Image:
    columns = 2
    rows = (len(spreads) + columns - 1) // columns
    tile_width, tile_height = TILE_SIZE
    header_height = 32
    sheet = Image.new(
        "RGB", (columns * tile_width, rows * (tile_height + header_height)), (245, 245, 245),
    )
    draw = ImageDraw.Draw(sheet)
    font = ImageFont.load_default()
    for index, spread in enumerate(spreads):
        path = _spread_path(rendered_dir, spread["spread"], spread.get("layout"))
        if path is None:
            raise FileNotFoundError(f"Rendered page missing for spread {spread['spread']}.")
        with Image.open(path) as source:
            page = ImageOps.exif_transpose(source).convert("RGB")
            page.thumbnail(TILE_SIZE, Image.LANCZOS)
        x = (index % columns) * tile_width
        y = (index // columns) * (tile_height + header_height)
        draw.rectangle((x, y, x + tile_width - 1, y + header_height - 1), fill="white")
        draw.text((x + 10, y + 9), f"Spread {spread['spread']}", fill=(30, 30, 30), font=font)
        page_x = x + (tile_width - page.width) // 2
        page_y = y + header_height + (tile_height - page.height) // 2
        sheet.paste(page, (page_x, page_y))
        draw.rectangle(
            (x, y + header_height, x + tile_width - 1, y + header_height + tile_height - 1),
            outline=(190, 190, 190),
            width=1,
        )
    return sheet


def encode_contact_sheet(sheet: Image.Image) -> str:
    image = sheet.copy()
    image.thumbnail((1024, 1024), Image.LANCZOS)
    output = io.BytesIO()
    image.save(output, format="JPEG", quality=88)
    return base64.b64encode(output.getvalue()).decode("ascii")


def build_source_contact_sheet(photos: list[dict]) -> Image.Image:
    columns = 2
    rows = (len(photos) + columns - 1) // columns
    tile_width, tile_height = 512, 320
    header_height = 30
    sheet = Image.new(
        "RGB",
        (columns * tile_width, rows * (tile_height + header_height)),
        (245, 245, 245),
    )
    draw = ImageDraw.Draw(sheet)
    font = ImageFont.load_default()
    for index, photo in enumerate(photos):
        path = photo["path"]
        if not Path(path).is_file():
            raise FileNotFoundError(f"Source photo not found: {path}")
        with Image.open(path) as source:
            image = ImageOps.exif_transpose(source).convert("RGB")
            image.thumbnail((tile_width, tile_height), Image.LANCZOS)
        x = (index % columns) * tile_width
        y = (index // columns) * (tile_height + header_height)
        draw.rectangle((x, y, x + tile_width - 1, y + header_height - 1), fill="white")
        draw.text((x + 8, y + 8), photo["label"][:80], fill=(30, 30, 30), font=font)
        image_x = x + (tile_width - image.width) // 2
        image_y = y + header_height + (tile_height - image.height) // 2
        sheet.paste(image, (image_x, image_y))
        draw.rectangle(
            (x, y + header_height, x + tile_width - 1, y + header_height + tile_height - 1),
            outline=(190, 190, 190),
            width=1,
        )
    return sheet


def build_user_message(metadata: list[dict], album_outline: list[dict] | None = None) -> str:
    return (
        "Review these rendered spreads. The contact sheet labels each page by spread number. "
        "The album outline provides the event sequence for context; only report visible issues "
        "in this batch and refer only to spread numbers and slot names present in its metadata.\n"
        f"Album outline: {json.dumps(album_outline or [], ensure_ascii=False)}\n"
        "Batch metadata:\n"
        + json.dumps(metadata, ensure_ascii=False, indent=2)
    )


def _parse_checkpoint_findings(text: str, checkpoint: str, metadata: list[dict],
                               finish_reason: str | None = None) -> list[dict]:
    match = re.search(r"\{.*\}", text, re.DOTALL)
    if not match:
        raise ValueError(
            "Reviewer response did not contain a JSON object. "
            f"Finish reason: {finish_reason or 'unknown'}. Response: {_response_excerpt(text)}"
        )
    try:
        result = json.loads(match.group(0))
    except json.JSONDecodeError as exc:
        raise ValueError(f"Reviewer returned invalid JSON: {exc}") from exc
    if not isinstance(result, dict) or not isinstance(result.get("findings"), list):
        raise ValueError(
            "Reviewer JSON must contain a findings array. "
            f"Response: {_response_excerpt(text)}"
        )
    if len(result["findings"]) > FINDING_LIMIT:
        raise ValueError(f"Reviewer returned more than {FINDING_LIMIT} findings for one batch.")

    allowed_filenames = {
        entry["filename"] for entry in metadata if isinstance(entry.get("filename"), str)
    }
    allowed_spreads = {
        entry["spread"]: {slot["slot"] for slot in entry["slots"]}
        for entry in metadata if isinstance(entry.get("slots"), list)
    }
    findings = []
    for finding in result["findings"]:
        if not isinstance(finding, dict):
            raise ValueError("Reviewer finding must be a JSON object.")
        category = finding.get("category")
        severity = finding.get("severity")
        evidence = finding.get("evidence")
        suggestion = finding.get("suggestion")
        if (
            not isinstance(category, str) or category not in FINDING_CATEGORIES
            or not isinstance(severity, str) or severity not in SEVERITIES
        ):
            raise ValueError("Reviewer returned an invalid category or severity.")
        if not isinstance(evidence, str) or not evidence.strip() or len(evidence) > 300:
            raise ValueError("Reviewer evidence is missing or too long.")
        if not isinstance(suggestion, str) or not suggestion.strip() or len(suggestion) > 300:
            raise ValueError("Reviewer suggestion is missing or too long.")

        validated = {
            "checkpoint": checkpoint,
            "category": category,
            "severity": severity,
            "evidence": evidence.strip(),
            "suggestion": suggestion.strip(),
        }
        if checkpoint == "qwen":
            filename = finding.get("filename")
            if not isinstance(filename, str) or filename not in allowed_filenames:
                raise ValueError(f"Reviewer referenced an unknown photo: {filename!r}.")
            validated["filename"] = filename
        else:
            number = finding.get("spread")
            if not isinstance(number, int) or isinstance(number, bool) or number not in allowed_spreads:
                raise ValueError(f"Reviewer referenced an unknown spread: {number!r}.")
            slot = finding.get("slot")
            if slot is not None and (
                not isinstance(slot, str) or slot not in allowed_spreads[number]
            ):
                raise ValueError(f"Reviewer returned an unknown slot for spread {number}.")
            validated["spread"] = number
            validated["slot"] = slot
        findings.append(validated)
    return findings


def _checkpoint_review_batch(checkpoint: str, sheet: Image.Image, metadata: list[dict]) -> list[dict]:
    payload = {
        "messages": [{
            "role": "system",
            "content": CHECKPOINT_PROMPTS[checkpoint],
        }, {
            "role": "user",
            "content": [
                {
                    "type": "text",
                    "text": (
                        f"Review this {checkpoint} checkpoint. Use only the provided "
                        "images and metadata; return only valid JSON.\n"
                        f"Metadata:\n{json.dumps(metadata, ensure_ascii=False, indent=2)}"
                    ),
                },
                {"type": "image_url", "image_url": {
                    "url": f"data:image/jpeg;base64,{encode_contact_sheet(sheet)}",
                }},
            ],
        }],
        "response_format": _review_response_format(checkpoint),
        "max_tokens": 700,
        "temperature": 0.1,
    }
    response = _post_review(payload)
    choice = response.json()["choices"][0]
    content = choice["message"]["content"]
    if not isinstance(content, str):
        raise ValueError("Review model returned non-text response content.")
    return _parse_checkpoint_findings(
        content, checkpoint, metadata, finish_reason=choice.get("finish_reason"),
    )


def _review_response_format(checkpoint: str) -> dict:
    finding_properties = {
        "category": {"type": "string", "enum": sorted(FINDING_CATEGORIES)},
        "severity": {"type": "string", "enum": sorted(SEVERITIES)},
        "evidence": {"type": "string"},
        "suggestion": {"type": "string"},
    }
    if checkpoint == "qwen":
        finding_properties["filename"] = {"type": "string"}
        finding_required = ["filename", "category", "severity", "evidence", "suggestion"]
    elif checkpoint in {"spread", "render"}:
        finding_properties["spread"] = {"type": "integer"}
        finding_properties["slot"] = {
            "enum": [None, "hero", "support_1", "support_2", "support_3", "support_4", "support_5"],
        }
        finding_required = ["spread", "slot", "category", "severity", "evidence", "suggestion"]
    else:
        raise ValueError(f"Unknown review checkpoint: {checkpoint}")

    schema = {
        "type": "object",
        "properties": {
            "findings": {
                "type": "array",
                "maxItems": FINDING_LIMIT,
                "items": {
                    "type": "object",
                    "properties": finding_properties,
                    "required": finding_required,
                    "additionalProperties": False,
                },
            },
        },
        "required": ["findings"],
        "additionalProperties": False,
    }
    return {
        "type": "json_schema",
        "json_schema": {
            "name": f"{checkpoint}_review",
            "strict": True,
            "schema": schema,
        },
    }


def _response_excerpt(text: str) -> str:
    excerpt = " ".join(text.strip().split())
    if len(excerpt) > 240:
        excerpt = excerpt[:240] + "..."
    return repr(excerpt)


def _post_review(payload: dict) -> requests.Response:
    response = requests.post(
        f"{REVIEW_BASE_URL}/v1/chat/completions", json=payload, timeout=300,
    )
    if response.status_code >= 400:
        body = response.text.strip() or "(empty response body)"
        if len(body) > 1000:
            body = body[:1000] + "..."
        raise requests.HTTPError(
            f"Review llama-server returned HTTP {response.status_code}: {body}",
            response=response,
        )
    return response


def parse_findings(text: str, metadata: list[dict],
                   finish_reason: str | None = None) -> list[dict]:
    match = re.search(r"\{.*\}", text, re.DOTALL)
    if not match:
        raise ValueError(
            "Reviewer response did not contain a JSON object. "
            f"Finish reason: {finish_reason or 'unknown'}. Response: {_response_excerpt(text)}"
        )
    try:
        result = json.loads(match.group(0))
    except json.JSONDecodeError as exc:
        raise ValueError(f"Reviewer returned invalid JSON: {exc}") from exc
    if not isinstance(result, dict) or not isinstance(result.get("findings"), list):
        raise ValueError(
            "Reviewer JSON must contain a findings array. "
            f"Response: {_response_excerpt(text)}"
        )
    if len(result["findings"]) > FINDING_LIMIT:
        raise ValueError(f"Reviewer returned more than {FINDING_LIMIT} findings for one batch.")

    allowed_spreads = {
        entry["spread"]: {slot["slot"] for slot in entry["slots"]}
        for entry in metadata
    }
    findings = []
    for finding in result["findings"]:
        if not isinstance(finding, dict):
            raise ValueError("Reviewer finding must be a JSON object.")
        number = finding.get("spread")
        if not isinstance(number, int) or isinstance(number, bool) or number not in allowed_spreads:
            raise ValueError(f"Reviewer referenced an unknown spread: {number!r}.")
        slot = finding.get("slot")
        if slot is not None and (not isinstance(slot, str) or slot not in allowed_spreads[number]):
            raise ValueError(f"Reviewer referenced an unknown slot for spread {number}.")
        category = finding.get("category")
        severity = finding.get("severity")
        if (
            not isinstance(category, str) or category not in FINDING_CATEGORIES
            or not isinstance(severity, str) or severity not in SEVERITIES
        ):
            raise ValueError(f"Reviewer returned invalid category/severity for spread {number}.")
        evidence = finding.get("evidence")
        suggestion = finding.get("suggestion")
        if not isinstance(evidence, str) or not evidence.strip() or len(evidence) > 300:
            raise ValueError(f"Reviewer evidence is missing or too long for spread {number}.")
        if not isinstance(suggestion, str) or not suggestion.strip() or len(suggestion) > 300:
            raise ValueError(f"Reviewer suggestion is missing or too long for spread {number}.")
        findings.append({
            "spread": number,
            "slot": slot,
            "category": category,
            "severity": severity,
            "evidence": evidence.strip(),
            "suggestion": suggestion.strip(),
        })
    return findings


def checkpoint_signature(checkpoint: str, db_path: str, spreads_path: str,
                         rendered_dir: str) -> str:
    if checkpoint == "render":
        return album_signature(spreads_path, rendered_dir)

    digest = hashlib.sha256()
    if checkpoint == "qwen":
        conn = connect(db_path)
        try:
            rows = conn.execute(
                "SELECT filename, path, event_tag, album_value, ai_description, camera_attention "
                "FROM photos WHERE is_qwen_candidate = 1 AND ai_description IS NOT NULL "
                "ORDER BY filename"
            ).fetchall()
        finally:
            conn.close()
        for filename, path, event_tag, album_value, description, attention in rows:
            digest.update(json.dumps(
                [filename, event_tag, album_value, description, attention],
                ensure_ascii=False,
            ).encode("utf-8"))
            _update_file_signature(digest, path)
    elif checkpoint == "spread":
        spread_data = Path(spreads_path).read_bytes()
        digest.update(spread_data)
        spreads = json.loads(spread_data)
        conn = connect(db_path)
        try:
            for spread in spreads:
                for info in spread.get("slots", {}).values():
                    row = conn.execute(
                        "SELECT path FROM photos WHERE filename = ?", (info["filename"],)
                    ).fetchone()
                    if row is None:
                        raise FileNotFoundError(f"Source photo not found: {info['filename']}")
                    _update_file_signature(digest, row[0])
        finally:
            conn.close()
    else:
        raise ValueError(f"Unknown review checkpoint: {checkpoint}")
    return digest.hexdigest()


def _update_file_signature(digest, path: str) -> None:
    stat = Path(path).stat()
    digest.update(f"{Path(path).name}:{stat.st_size}:{stat.st_mtime_ns}".encode("utf-8"))


def review_checkpoint(checkpoint: str, db_path: str, spreads_path: str,
                      rendered_dir: str, report_path: str, on_progress=None,
                      on_server_started=None) -> dict:
    if checkpoint == "render":
        return review_album(
            db_path, spreads_path, rendered_dir, report_path,
            on_progress=on_progress, on_server_started=on_server_started,
        )
    if checkpoint not in CHECKPOINT_PROMPTS:
        raise ValueError(f"Unknown review checkpoint: {checkpoint}")

    conn = connect(db_path)
    try:
        if checkpoint == "qwen":
            rows = conn.execute(
                "SELECT filename, path, event_tag, album_value, ai_description, camera_attention "
                "FROM photos WHERE is_qwen_candidate = 1 AND ai_description IS NOT NULL "
                "ORDER BY filename"
            ).fetchall()
            batches = [
                [tuple(row) for row in rows[index:index + SOURCE_BATCH_SIZE]]
                for index in range(0, len(rows), SOURCE_BATCH_SIZE)
            ]
        else:
            with open(spreads_path, encoding="utf-8") as stream:
                spreads = json.load(stream)
            if not isinstance(spreads, list) or not spreads:
                raise ValueError("No spreads are available to review.")
            batches = [[spread] for spread in sorted(spreads, key=lambda spread: spread["spread"])]
    finally:
        conn.close()
    if not batches:
        raise ValueError(f"No completed {checkpoint} results are available to review.")

    signature = checkpoint_signature(checkpoint, db_path, spreads_path, rendered_dir)
    total_items = len(rows) if checkpoint == "qwen" else len(batches)
    progress = ProgressReporter(
        f"{checkpoint.title()} checkpoint review",
        total_items,
        "photos" if checkpoint == "qwen" else "spreads",
        on_progress=on_progress,
    )
    findings = []
    MODEL_LOCK.acquire()
    proc = None
    try:
        proc = start_review_server()
        if on_server_started is not None:
            on_server_started(proc)
        for index, batch in enumerate(batches, 1):
            if checkpoint == "qwen":
                photos = [{
                    "path": row[1],
                    "label": row[0],
                } for row in batch]
                metadata = [{
                    "filename": row[0],
                    "event_tag": row[2],
                    "album_value": row[3],
                    "description": row[4],
                    "camera_attention": row[5],
                } for row in batch]
                detail = f"photos {batch[0][0]} to {batch[-1][0]}"
            else:
                spread = batch[0]
                conn = connect(db_path)
                try:
                    photos, slots = [], []
                    for slot, info in spread.get("slots", {}).items():
                        row = conn.execute(
                            "SELECT path FROM photos WHERE filename = ?", (info["filename"],)
                        ).fetchone()
                        if row is None:
                            raise FileNotFoundError(f"Source photo not found: {info['filename']}")
                        photos.append({
                            "path": row[0],
                            "label": f"Spread {spread['spread']} / {slot}",
                        })
                        slots.append({
                            "slot": slot,
                            "filename": info["filename"],
                        })
                finally:
                    conn.close()
                if not photos:
                    raise ValueError(f"Spread {spread['spread']} has no source photos.")
                metadata = [{
                    "spread": spread["spread"],
                    "event": spread.get("event") or "",
                    "slots": slots,
                }]
                detail = f"spread {spread['spread']}"
            sheet = build_source_contact_sheet(photos)
            findings.extend(_checkpoint_review_batch(checkpoint, sheet, metadata))
            completed = min(index * SOURCE_BATCH_SIZE, total_items) if checkpoint == "qwen" else index
            progress.update(completed, detail)
        if checkpoint_signature(checkpoint, db_path, spreads_path, rendered_dir) != signature:
            raise RuntimeError(
                "The reviewed checkpoint changed during review. No report was saved; run the stage again."
            )
    finally:
        try:
            if proc is not None:
                stop_review_server(proc)
        finally:
            MODEL_LOCK.release()
            if on_server_started is not None:
                on_server_started(None)

    report = {
        "version": 1,
        "checkpoint": checkpoint,
        "reviewed_at": datetime.now(timezone.utc).isoformat(),
        "model": model_label(),
        "reviewed_items": sum(len(batch) for batch in batches) if checkpoint == "qwen" else len(batches),
        "signature": signature,
        "findings": findings,
    }
    report_path = Path(report_path)
    report_path.parent.mkdir(parents=True, exist_ok=True)
    temporary_path = report_path.with_suffix(report_path.suffix + ".tmp")
    try:
        temporary_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
        os.replace(temporary_path, report_path)
    finally:
        if temporary_path.exists():
            temporary_path.unlink()
    return report


def start_review_server() -> subprocess.Popen:
    for path, setting in (
        (LLAMA_SERVER, "ALBUM_STUDIO_LLAMA_SERVER"),
        (REVIEW_MODEL_PATH, "ALBUM_STUDIO_REVIEW_MODEL"),
        (REVIEW_MMPROJ_PATH, "ALBUM_STUDIO_REVIEW_MMPROJ"),
    ):
        if not Path(path).is_file():
            raise FileNotFoundError(f"Required file not found: {path} (configure {setting})")
    proc = subprocess.Popen(
        [
            LLAMA_SERVER, "-m", REVIEW_MODEL_PATH, "--mmproj", REVIEW_MMPROJ_PATH,
            "-ngl", REVIEW_GPU_LAYERS, "--ctx-size", REVIEW_CONTEXT_SIZE,
            "--port", str(REVIEW_PORT),
        ],
        stdout=subprocess.DEVNULL,
    )
    for _ in range(60):
        return_code = proc.poll()
        if return_code is not None:
            raise RuntimeError(
                f"Review llama-server exited during startup with code {return_code}."
            )
        try:
            response = requests.get(f"{REVIEW_BASE_URL}/health", timeout=2)
            if response.status_code == 200 and response.json().get("status") == "ok":
                return proc
        except requests.exceptions.RequestException:
            pass
        time.sleep(2)
    stop_review_server(proc)
    raise RuntimeError("Review llama-server did not become healthy in time.")


def stop_review_server(proc: subprocess.Popen) -> None:
    if proc.poll() is None:
        try:
            proc.terminate()
        except OSError:
            if proc.poll() is None:
                raise
        try:
            proc.wait(timeout=15)
        except subprocess.TimeoutExpired:
            try:
                proc.kill()
            except OSError:
                if proc.poll() is None:
                    raise
            proc.wait(timeout=5)


def _review_batch(sheet: Image.Image, metadata: list[dict],
                  album_outline: list[dict] | None = None) -> list[dict]:
    payload = {
        "messages": [{
            "role": "system",
            "content": SYSTEM_PROMPT,
        }, {
            "role": "user",
            "content": [
                {"type": "text", "text": build_user_message(metadata, album_outline)},
                {"type": "image_url", "image_url": {
                    "url": f"data:image/jpeg;base64,{encode_contact_sheet(sheet)}",
                }},
            ],
        }],
        "response_format": _review_response_format("render"),
        "max_tokens": 700,
        "temperature": 0.1,
    }
    response = _post_review(payload)
    choice = response.json()["choices"][0]
    content = choice["message"]["content"]
    if not isinstance(content, str):
        raise ValueError("Review model returned non-text response content.")
    return parse_findings(content, metadata, finish_reason=choice.get("finish_reason"))


def review_album(db_path: str, spreads_path: str, rendered_dir: str, report_path: str,
                 on_progress=None, on_server_started=None) -> dict:
    with open(spreads_path, encoding="utf-8") as stream:
        spreads = json.load(stream)
    if not isinstance(spreads, list) or not spreads:
        raise ValueError("No spreads are available to review.")
    spreads = sorted(spreads, key=lambda spread: spread["spread"])
    for spread in spreads:
        if _spread_path(rendered_dir, spread["spread"], spread.get("layout")) is None:
            raise FileNotFoundError(f"Rendered page missing for spread {spread['spread']}.")
    initial_signature = album_signature(spreads_path, rendered_dir)
    batches = [spreads[index:index + BATCH_SIZE] for index in range(0, len(spreads), BATCH_SIZE)]
    conn = connect(db_path)
    try:
        metadata = [_spread_metadata(conn, spread) for spread in spreads]
    finally:
        conn.close()
    metadata_by_number = {entry["spread"]: entry for entry in metadata}
    album_outline = [
        {"spread": entry["spread"], "event": entry["event"]}
        for entry in metadata
    ]
    progress = ProgressReporter(
        "Album QA review",
        len(batches),
        "batches",
        on_progress=on_progress,
    )
    findings = []
    MODEL_LOCK.acquire()
    proc = None
    try:
        proc = start_review_server()
        if on_server_started is not None:
            on_server_started(proc)
        for index, batch in enumerate(batches, 1):
            batch_metadata = [metadata_by_number[spread["spread"]] for spread in batch]
            sheet = build_contact_sheet(batch, rendered_dir)
            findings.extend(_review_batch(sheet, batch_metadata, album_outline))
            first = batch[0]["spread"]
            last = batch[-1]["spread"]
            progress.update(index, f"spreads {first}-{last}")
        if album_signature(spreads_path, rendered_dir) != initial_signature:
            raise RuntimeError("The album changed during review. No report was saved; run the review again.")
    finally:
        try:
            if proc is not None:
                stop_review_server(proc)
        finally:
            MODEL_LOCK.release()
            if on_server_started is not None:
                on_server_started(None)

    report = {
        "version": 1,
        "reviewed_at": datetime.now(timezone.utc).isoformat(),
        "model": model_label(),
        "reviewed_spreads": len(spreads),
        "signature": initial_signature,
        "findings": findings,
    }
    report_path = Path(report_path)
    report_path.parent.mkdir(parents=True, exist_ok=True)
    temporary_path = report_path.with_suffix(report_path.suffix + ".tmp")
    try:
        temporary_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
        os.replace(temporary_path, report_path)
    finally:
        if temporary_path.exists():
            temporary_path.unlink()
    return report
