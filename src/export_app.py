"""Export screen: optional local album review, event opening-page details, preflight,
and PDF export. Wraps `export_pdf.py`'s existing `run_preflight`/`export_pdf` functions
and keeps reviewer suggestions separate from any edits the user approves in the editor.

Print size and design style are chosen at app startup (`--size`/`--style`, same flags
`spread_editor_app.py` already takes for regenerate) rather than picked per-export here --
changing them means re-rendering every spread at the new size/style first (Dashboard's
pipeline or Spread Editor's regenerate-all), so this screen displays the active choice and
explains that, rather than offering a selector that would silently do nothing.
"""

import argparse
import atexit
import io
import html
import json
import os
import sqlite3
import threading
import urllib.parse
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

from PIL import Image, ImageOps

from db import connect
import web_theme
from export_pdf import export_pdf, run_preflight
from layout_geometry import DEFAULT_ORIENTATION, DEFAULT_SIZE
from review_stage import (
    album_signature, checkpoint_signature, model_label, review_album, stop_review_server,
    uses_separate_model,
)
from style_stage import DEFAULT_STYLE

SIZES = ["12x18", "12x24", "12x30", "12x36"]


def _event_photo_options(db_path: str | None, selected_hash: str) -> str:
    if not db_path or not Path(db_path).exists():
        return '<option value="">Import photos before selecting one</option>'
    conn = connect(db_path)
    try:
        photos = conn.execute(
            "SELECT file_hash, filename, event_tag FROM photos "
            "WHERE is_duplicate = 0 ORDER BY datetime_orig, filename"
        ).fetchall()
    finally:
        conn.close()
    options = ['<option value="">Choose a couple photo</option>']
    for file_hash, filename, event_tag in photos:
        description = f"{filename} - {event_tag}" if event_tag else filename
        selected = " selected" if file_hash == selected_hash else ""
        options.append(
            f'<option value="{html.escape(file_hash, quote=True)}"{selected}>'
            f'{html.escape(description)}</option>'
        )
    return "".join(options)


def _preflight_html(results: list[dict]) -> str:
    if not results:
        return '<p style="color:var(--text-faint);font-size:12.5px;">No rendered spreads yet -- run the pipeline first.</p>'
    rows = []
    for r in results:
        ok = r.get("ok", False)
        name = html.escape(Path(r["path"]).name)
        if ok:
            rows.append(f"""
            <div class="preflight-row">
              <span class="badge-dot done"></span>
              <div>{name}</div>
            </div>""")
        else:
            issues = "; ".join(r.get("issues", []))
            rows.append(f"""
            <div class="preflight-row warn">
              <span class="badge-dot failed"></span>
              <div>{name}<div class="detail">{html.escape(issues)}</div></div>
            </div>""")
    return "".join(rows)


def _review_html(report: dict | None, spreads: list[dict] | None, editor_mount: str) -> str:
    if report is None:
        return '<p class="review-empty">No album review has been run yet.</p>'
    if report.get("stale"):
        return (
            '<p class="review-empty">The album changed after this review. '
            'Run the review again before sending its findings to the editor.</p>'
        )
    if not report.get("findings"):
        return (
            f'<p class="review-empty">Reviewed {report.get("reviewed_spreads", 0)} spreads; '
            "no clear issues were found.</p>"
        )
    locked = {
        spread["spread"]: spread.get("locked", False)
        for spread in (spreads or [])
    }
    cards = []
    for finding in report["findings"]:
        number = finding["spread"]
        slot = f" · {finding['slot']}" if finding.get("slot") else ""
        finding_json = html.escape(json.dumps(finding, ensure_ascii=False), quote=True)
        disabled = not editor_mount or locked.get(number, False)
        button_text = (
            "Unlock spread to send feedback" if locked.get(number, False)
            else "Approve feedback &amp; open editor"
        )
        unlock_link = (
            f'<a class="btn btn-outline btn-sm" href="{editor_mount}/spread/{number}">'
            "Open spread to unlock</a>"
            if editor_mount and locked.get(number, False) else ""
        )
        cards.append(f"""
        <article class="review-finding">
          <div class="review-heading">
            <strong>Spread {number}{html.escape(slot)}</strong>
            <span class="review-severity {html.escape(finding['severity'])}">{html.escape(finding['severity'])}</span>
          </div>
          <div class="review-category">{html.escape(finding['category'].replace('_', ' '))}</div>
          <p><strong>Evidence:</strong> {html.escape(finding['evidence'])}</p>
          <p><strong>Suggestion:</strong> {html.escape(finding['suggestion'])}</p>
          <button type="button" class="btn btn-outline btn-sm send-review-feedback"
                  data-finding="{finding_json}" {'disabled' if disabled else ''}>{button_text}</button>
          {unlock_link}
        </article>""")
    model = html.escape(report.get("model", "local reviewer"))
    reviewed = int(report.get("reviewed_spreads", 0))
    timestamp = html.escape(report.get("reviewed_at", ""))
    return (
        f'<p class="review-empty">Reviewed {reviewed} spreads with {model}'
        f'{" · " + timestamp if timestamp else ""}. Suggestions are not applied automatically.</p>'
        + "".join(cards)
    )


def _stage_review_html(report_dir: str, db_path: str, spreads_path: str, rendered_dir: str,
                       editor_mount: str) -> str:
    directory = Path(report_dir)
    if not directory.is_dir():
        return '<p class="review-empty">No automatic stage reviews have run yet.</p>'
    try:
        with open(spreads_path, encoding="utf-8") as stream:
            spreads = json.load(stream)
    except FileNotFoundError:
        spreads = []

    photo_targets = {}
    spread_targets = {}
    spread_locks = {}
    for spread in spreads:
        number = spread.get("spread")
        locked = spread.get("locked", False)
        spread_locks[number] = locked
        for slot, info in spread.get("slots", {}).items():
            photo_targets[info.get("filename")] = (number, slot, locked)
            spread_targets[(number, slot)] = locked

    cards = []
    for checkpoint in ("qwen", "spread"):
        report_path = directory / f"{checkpoint}.json"
        if not report_path.is_file():
            continue
        try:
            with report_path.open(encoding="utf-8") as stream:
                report = json.load(stream)
            stale = report.get("signature") != checkpoint_signature(
                checkpoint, db_path, spreads_path, rendered_dir,
            )
        except (OSError, ValueError, KeyError, sqlite3.Error) as exc:
            cards.append(
                f'<p class="review-empty">{html.escape(checkpoint.title())} checkpoint review '
                f'could not be validated: {html.escape(str(exc))}</p>'
            )
            continue
        timestamp = html.escape(report.get("reviewed_at", ""))
        count = int(report.get("reviewed_items", 0))
        findings = report.get("findings", [])
        cards.append(
            f'<p class="review-empty"><strong>{html.escape(checkpoint.title())} checkpoint</strong>'
            f' · reviewed {count} items'
            f'{" · " + timestamp if timestamp else ""}'
            f'{" · STALE — rerun this checkpoint before using findings" if stale else ""}</p>'
        )
        if not findings:
            cards.append('<p class="review-empty">No clear issues were found.</p>')
            continue
        for finding in findings:
            number, slot, locked = None, None, False
            target = ""
            if checkpoint == "qwen":
                filename = finding.get("filename", "")
                match = photo_targets.get(filename)
                target = f"Photo {filename}"
                if match:
                    number, slot, locked = match
            else:
                number = finding.get("spread")
                slot = finding.get("slot")
                target = f"Spread {number}" + (f" · {slot}" if slot else "")
                locked = spread_targets.get((number, slot), spread_locks.get(number, False))
                if not any(spread.get("spread") == number for spread in spreads):
                    number = None
            finding_for_editor = dict(finding)
            finding_for_editor["spread"] = number
            finding_for_editor["slot"] = slot
            can_send = bool(editor_mount and number and not locked and not stale)
            finding_json = html.escape(
                json.dumps(finding_for_editor, ensure_ascii=False), quote=True,
            )
            button_text = (
                "Unlock spread to send feedback" if locked
                else "Photo is not in a spread" if not number
                else "Review is stale" if stale
                else "Approve feedback &amp; open editor"
            )
            cards.append(f"""
            <article class="review-finding">
              <div class="review-heading">
                <strong>{html.escape(target)}</strong>
                <span class="review-severity {html.escape(finding.get('severity', 'low'))}">{html.escape(finding.get('severity', ''))}</span>
              </div>
              <div class="review-category">{html.escape(finding.get('category', '').replace('_', ' '))}</div>
              <p><strong>Evidence:</strong> {html.escape(finding.get('evidence', ''))}</p>
              <p><strong>Suggestion:</strong> {html.escape(finding.get('suggestion', ''))}</p>
              <button type="button" class="btn btn-outline btn-sm send-review-feedback"
                      data-finding="{finding_json}" {'disabled' if not can_send else ''}>{button_text}</button>
            </article>""")
    return "".join(cards) if cards else '<p class="review-empty">No automatic stage reviews have run yet.</p>'


def _read_review_report(report_path: str | None, spreads_path: str,
                        rendered_dir: str) -> tuple[dict | None, list[dict] | None]:
    if not report_path or not Path(report_path).exists():
        return None, None
    with open(report_path, encoding="utf-8") as stream:
        report = json.load(stream)
    if not Path(spreads_path).exists():
        report["stale"] = True
        return report, None
    with open(spreads_path, encoding="utf-8") as stream:
        spreads = json.load(stream)
    report["stale"] = report.get("signature") != album_signature(spreads_path, rendered_dir)
    return report, spreads


def _render_index(rendered_dir: str, spreads_path: str, size: str, orientation: str, style: str,
                   mount: str, message: str | None, db_path: str | None = None,
                   event_details_path: str | None = None,
                   review_report_path: str | None = None,
                   review_status: dict | None = None,
                   stage_review_dir: str | None = None) -> bytes:
    results = run_preflight(rendered_dir, spreads_path, size, orientation) if Path(spreads_path).exists() else []
    passed = sum(1 for r in results if r.get("ok"))
    can_export = bool(results)
    can_review = bool(results) and all(Path(r["path"]).is_file() for r in results)
    event_details = {}
    if event_details_path and Path(event_details_path).exists():
        with open(event_details_path, encoding="utf-8") as f:
            event_details = json.load(f)
    event_photo_hash = event_details.get("couple_photo_hash", "")
    photo_options = _event_photo_options(db_path, event_photo_hash)
    review_report, review_spreads = _read_review_report(review_report_path, spreads_path, rendered_dir)
    editor_mount = "/editor" if mount else ""
    stage_review_html = _stage_review_html(
        stage_review_dir or str(Path(rendered_dir).parent / "stage_reviews"),
        db_path or "", spreads_path, rendered_dir, editor_mount,
    )
    review_status = review_status or {"running": False, "message": ""}
    review_start_path = f"{mount}/review/start" if mount else "/review/start"
    review_status_path = f"{mount}/review/status" if mount else "/review/status"
    review_model_note = (
        "Using a separate local reviewer model."
        if uses_separate_model()
        else "Using the configured Qwen model. Set ALBUM_STUDIO_REVIEW_MODEL and "
             "ALBUM_STUDIO_REVIEW_MMPROJ to use a separate, smaller local vision model."
    )
    extra_head = """
<style>
.preflight-row{display:flex;align-items:flex-start;gap:10px;padding:9px 0;border-bottom:1px solid var(--border-soft);font-size:12.5px;}
.preflight-row:last-child{border-bottom:none;}
.preflight-row .badge-dot{margin-top:4px;}
.preflight-row.warn{color:var(--brown);}
.detail{color:var(--text-faint);font-size:11.5px;margin-top:2px;}
.kv{display:flex;gap:8px;font-size:12.5px;padding:4px 0;}
.kv .k{color:var(--text-faint);width:110px;flex-shrink:0;}
#exportStatus{margin-top:10px;font-size:12.5px;color:var(--emerald-strong);font-weight:600;}
form.config{display:flex;flex-wrap:wrap;align-items:center;gap:10px;}
form.config input[type=text]{flex:1;min-width:220px;}
.event-grid{display:grid;grid-template-columns:repeat(auto-fit,minmax(220px,1fr));gap:10px;}
.event-grid label{display:flex;flex-direction:column;gap:4px;font-size:12px;color:var(--text-muted);}
.event-grid input,.event-grid select{width:100%;}
#eventPhotoPreview{max-width:320px;max-height:180px;object-fit:contain;border-radius:8px;margin-top:10px;}
.review-finding{border-top:1px solid var(--border-soft);padding:12px 0;font-size:12.5px;}
.review-finding p{margin:6px 0;color:var(--text-muted);}
.review-heading{display:flex;gap:10px;align-items:center;}
.review-severity{font-size:10px;font-weight:700;text-transform:uppercase;border-radius:999px;padding:3px 8px;background:var(--brown-soft);color:var(--brown);}
.review-severity.high{background:var(--danger-soft);color:var(--danger);}
.review-severity.low{background:var(--border-soft);color:var(--text-faint);}
.review-category{font-size:11px;color:var(--text-faint);text-transform:capitalize;margin-top:3px;}
.review-empty{font-size:12.5px;color:var(--text-faint);}
.btn-sm{padding:5px 10px;font-size:11.5px;}
#reviewStatus{font-size:12.5px;color:var(--emerald-strong);margin-left:8px;}
</style>"""
    message_html = f'<p style="color:var(--emerald-strong);font-weight:600;">{html.escape(message)}</p>' if message else ""
    body = f"""
{message_html}
<div class="card" style="padding:18px 20px;">
  <div class="section-title" style="margin-bottom:10px;">Current output settings</div>
  <div class="kv"><div class="k">Print size</div><div>{html.escape(size)} ({html.escape(orientation)})</div></div>
  <div class="kv"><div class="k">Design style</div><div>{html.escape(style)}</div></div>
  <div class="kv"><div class="k">Rendered dir</div><div>{html.escape(rendered_dir)}</div></div>
  <p style="font-size:11.5px;color:var(--text-faint);margin-top:8px;">To change size or style, change it on
  Setup, then re-render from the Spread Editor screen ("regenerate all"), then reopen this screen.</p>
</div>

<div class="card" style="padding:18px 20px;">
  <div class="section-title" style="margin-bottom:10px;">Optional opening page</div>
  <p style="font-size:12px;color:var(--text-faint);">Add an event title page before the spreads. It uses the same print size and design style.</p>
  <label style="display:flex;align-items:center;gap:8px;margin:10px 0;">
    <input type="checkbox" id="includeOpeningPage" {'checked' if event_details.get('include', False) else ''}>
    Include opening page in the PDF
  </label>
  <div class="event-grid">
    <label>Function name / title<input id="functionName" maxlength="100" value="{html.escape(event_details.get('function_name', ''), quote=True)}"></label>
    <label>Venue<input id="eventVenue" maxlength="120" value="{html.escape(event_details.get('venue', ''), quote=True)}"></label>
    <label>Date<input id="eventDate" type="date" value="{html.escape(event_details.get('event_date', ''), quote=True)}"></label>
    <label>Time<input id="eventTime" type="time" value="{html.escape(event_details.get('event_time', ''), quote=True)}"></label>
    <label>Bride<input id="brideName" maxlength="80" value="{html.escape(event_details.get('bride_name', ''), quote=True)}"></label>
    <label>Groom<input id="groomName" maxlength="80" value="{html.escape(event_details.get('groom_name', ''), quote=True)}"></label>
    <label>Couple photo<select id="couplePhoto">{photo_options}</select></label>
  </div>
  <img id="eventPhotoPreview" alt="Selected couple photo preview"
       src="{mount}/event-photo/{urllib.parse.quote(event_photo_hash)}"
       style="{'display:none;' if not event_photo_hash else ''}">
  <button id="saveEventDetails" class="btn btn-outline" type="button">Save page details</button>
  <span id="eventDetailsStatus" aria-live="polite"></span>
</div>

<div class="card" style="padding:18px 20px;">
  <div class="section-title" style="margin-bottom:10px;">Optional album QA review</div>
  <p style="font-size:12px;color:var(--text-faint);">Review all rendered spreads locally in small batches.
  The reviewer reports evidence and suggestions; it does not edit photos or change the album automatically.</p>
  <p style="font-size:11.5px;color:var(--text-faint);">{html.escape(review_model_note)}</p>
  <button type="button" id="reviewBtn" class="btn btn-outline"
          {'disabled' if not can_review or review_status.get('running') else ''}
          data-running="{'true' if review_status.get('running') else 'false'}">Review all rendered spreads</button>
  <span id="reviewStatus" aria-live="polite">{html.escape(review_status.get('message', ''))}
  {html.escape(review_status.get('error', ''))}</span>
  <div id="reviewFindings">{_review_html(review_report, review_spreads, editor_mount)}</div>
</div>

<div class="card" style="padding:18px 20px;">
  <div class="section-title" style="margin-bottom:10px;">Automatic checkpoint reviews</div>
  <p style="font-size:12px;color:var(--text-faint);">Local reviews run after Qwen analysis, spread planning, and rendering.
  They do not change the album. Approve a finding to send it to the editor, then review the model's proposal before applying it.</p>
  <div id="stageReviewFindings">{stage_review_html}</div>
</div>

<div class="card" style="padding:18px 20px;">
  <div class="section-title" style="margin-bottom:10px;">Preflight check ({passed} / {len(results)} passed)</div>
  {_preflight_html(results)}
</div>

<div class="card" style="padding:18px 20px;">
  <p style="font-size:11.5px;color:var(--brown);font-weight:600;">Clicking Export opens a Save dialog
  where you choose the file name and location. After a successful export, the working project data
  (database + exports folder: spreads, crops, rendered pages) is cleared automatically so you can start
  the next project fresh. Your source photo folder is never touched.</p>
  <button id="exportBtn" class="btn btn-primary" {'disabled' if not can_export else ''}>Export PDF&hellip;</button>
  <span id="exportStatus" aria-live="polite"></span>
</div>"""
    progress_path = f"{mount}/progress" if mount else "/progress"
    details_path = f"{mount}/event-details" if mount else "/event-details"
    export_path = f"{mount}/export" if mount else "/export"
    extra_script = ("""
const btn = document.getElementById('exportBtn');
const detailsUrl = '""" + details_path + """';
const exportUrl = '""" + export_path + """';
const progressUrl = '""" + progress_path + """';
const reviewStartUrl = '""" + review_start_path + """';
const reviewStatusUrl = '""" + review_status_path + """';
function eventDetailsPayload() {
  return {
    include: document.getElementById('includeOpeningPage').checked,
    function_name: document.getElementById('functionName').value,
    venue: document.getElementById('eventVenue').value,
    event_date: document.getElementById('eventDate').value,
    event_time: document.getElementById('eventTime').value,
    bride_name: document.getElementById('brideName').value,
    groom_name: document.getElementById('groomName').value,
    couple_photo_hash: document.getElementById('couplePhoto').value,
  };
}
function saveEventDetails() {
  const details = eventDetailsPayload();
  if (details.include && (!details.function_name.trim() || !details.couple_photo_hash)) {
    return Promise.reject(new Error('Enter a function title and choose a couple photo, or uncheck the opening page.'));
  }
  return fetch(detailsUrl, {
    method: 'POST', headers: {'Content-Type': 'application/json'}, body: JSON.stringify(details),
  }).then(r => r.json().then(data => {
    if (!r.ok) throw new Error(data.error || 'Could not save event details.');
    return data;
  }));
}
const saveDetailsBtn = document.getElementById('saveEventDetails');
saveDetailsBtn.addEventListener('click', () => {
  const status = document.getElementById('eventDetailsStatus');
  status.textContent = 'Saving...';
  saveEventDetails().then(() => { status.textContent = 'Page details saved.'; })
    .catch(error => { status.textContent = error.message; });
});
const photoSelect = document.getElementById('couplePhoto');
photoSelect.addEventListener('change', () => {
  const preview = document.getElementById('eventPhotoPreview');
  if (!photoSelect.value) {
    preview.style.display = 'none';
    preview.removeAttribute('src');
    return;
  }
  preview.src = '""" + (f"{mount}/event-photo/" if mount else "/event-photo/") + """' +
    encodeURIComponent(photoSelect.value) + '?t=' + Date.now();
  preview.style.display = 'block';
});
function runExport() {
  const status = document.getElementById('exportStatus');
  status.textContent = 'Choose a destination folder in the dialog...';
  const progressTimer = setInterval(() => {
    fetch(progressUrl).then(r => r.json()).then(data => {
      if (data.running && data.message) status.textContent = data.message;
    }).catch(() => {});
  }, 1000);
  fetch(exportUrl, {method: 'POST'}).then(r => r.json()).then(data => {
    clearInterval(progressTimer);
    if (data.cancelled) {
      status.textContent = '';
      btn.disabled = false;
      return;
    }
    if (data.ok) {
      status.textContent =
        'Exported ' + data.pages + ' pages to ' + data.out + '. Project data cleared -- returning to Setup to start a new project\\u2026';
      setTimeout(() => { window.location.href = '/'; }, 2500);
      return;
    }
    status.textContent = 'Failed: ' + data.error;
    btn.disabled = false;
  }).catch(() => {
    clearInterval(progressTimer);
    status.textContent = 'Export failed (network error).';
    btn.disabled = false;
  });
}
if (btn) {
  btn.addEventListener('click', () => {
    btn.disabled = true;
    const status = document.getElementById('exportStatus');
    status.textContent = 'Saving page details...';
    saveEventDetails().then(runExport).catch(error => {
      status.textContent = error.message;
      btn.disabled = false;
    });
  });
}
function pollReviewStatus() {
  fetch(reviewStatusUrl).then(r => r.json()).then(data => {
    const reviewStatus = document.getElementById('reviewStatus');
    reviewStatus.textContent = data.message || '';
    if (data.running) {
      setTimeout(pollReviewStatus, 1000);
      return;
    }
    document.getElementById('reviewBtn').disabled = false;
    if (data.error) {
      reviewStatus.textContent = 'Review failed: ' + data.error;
      return;
    }
    if (data.completed) window.location.reload();
  }).catch(error => {
    document.getElementById('reviewStatus').textContent = 'Could not read review progress.';
    document.getElementById('reviewBtn').disabled = false;
  });
}
const reviewBtn = document.getElementById('reviewBtn');
if (reviewBtn) {
  reviewBtn.addEventListener('click', () => {
    reviewBtn.disabled = true;
    document.getElementById('reviewStatus').textContent = 'Starting local reviewer...';
    fetch(reviewStartUrl, {method: 'POST'}).then(r => r.json().then(data => {
      if (!r.ok) throw new Error(data.error || 'Could not start album review.');
      pollReviewStatus();
    })).catch(error => {
      document.getElementById('reviewStatus').textContent = error.message;
      reviewBtn.disabled = false;
    });
  });
  if (reviewBtn.dataset.running === 'true') pollReviewStatus();
}
document.querySelectorAll('.send-review-feedback').forEach(button => {
  button.addEventListener('click', () => {
    const finding = JSON.parse(button.dataset.finding);
    const instruction = [
      'A local album reviewer flagged this issue. I approve checking it; consider it carefully but do not change the album unless I approve the proposed edit.',
      'Category: ' + finding.category,
      finding.filename ? 'Target photo: ' + finding.filename : '',
      'Evidence: ' + finding.evidence,
      'Approved suggestion to consider: ' + finding.suggestion,
      'Only propose an editor-supported change if it addresses this issue; do not claim to change photo metadata. I will approve any proposed edit separately.',
    ].join('\\n');
    sessionStorage.setItem('albumReviewFeedback', JSON.stringify({
      spread: finding.spread, instruction: instruction,
    }));
    window.location.href = '""" + editor_mount + """/spread/' + finding.spread;
  });
});
""")
    return web_theme.page_shell(
        "/export/", "Export", "Print size, preflight, and PDF export", body, extra_head, extra_script,
    )


def make_handler(rendered_dir: str, spreads_path: str, db_path: str, exports_dir: str, size, style: str,
                  mount: str = ""):
    # `size` is either a plain print-size string or the project-wide state dict shared
    # with project_app's Dashboard (app.py wires it that way), resolved fresh per request
    # so a size chosen there after this handler was constructed is picked up here too.
    def _size() -> str:
        return (size.get("size") or DEFAULT_SIZE) if isinstance(size, dict) else size

    def _orientation() -> str:
        return (size.get("orientation") or DEFAULT_ORIENTATION) if isinstance(size, dict) else DEFAULT_ORIENTATION

    lock = threading.Lock()
    progress_lock = threading.Lock()
    progress_state = {"running": False, "message": ""}
    review_status_lock = threading.Lock()
    review_status = {
        "running": False, "completed": False, "message": "", "error": "", "proc": None,
    }
    event_details_path = os.path.join(exports_dir, "event_details.json")
    review_report_path = os.path.join(exports_dir, "album_review.json")

    def _set_progress(message: str, running: bool = True) -> None:
        with progress_lock:
            progress_state["message"] = message
            progress_state["running"] = running

    def _get_progress() -> dict:
        with progress_lock:
            return dict(progress_state)

    def _get_review_status() -> dict:
        with review_status_lock:
            if (
                review_status["completed"] and not review_status["error"]
                and not Path(review_report_path).exists()
            ):
                review_status.update({
                    "completed": False, "message": "", "error": "",
                })
            return {
                key: value for key, value in review_status.items()
                if key != "proc"
            }

    def _set_review_server(proc) -> None:
        with review_status_lock:
            review_status["proc"] = proc

    def _review_progress(message: str) -> None:
        with review_status_lock:
            review_status["message"] = message

    def _run_review() -> None:
        from project_app import _finish_album_review

        try:
            report = review_album(
                db_path, spreads_path, rendered_dir, review_report_path,
                on_progress=_review_progress,
                on_server_started=_set_review_server,
            )
            with review_status_lock:
                review_status["completed"] = True
                review_status["message"] = (
                    f"Review complete: {report['reviewed_spreads']} spreads, "
                    f"{len(report['findings'])} suggestions."
                )
        except Exception as exc:
            with review_status_lock:
                review_status["completed"] = True
                review_status["error"] = str(exc)
                review_status["message"] = "Album review failed."
        finally:
            _set_review_server(None)
            with review_status_lock:
                review_status["running"] = False
            _finish_album_review()

    def _stop_review_server_at_exit() -> None:
        with review_status_lock:
            proc = review_status["proc"]
        if proc is not None:
            stop_review_server(proc)

    atexit.register(_stop_review_server_at_exit)

    class Handler(BaseHTTPRequestHandler):
        review_state = review_status

        def log_message(self, fmt, *args):
            pass

        def _send_json(self, body: bytes, status: int = 200):
            self.send_response(status)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def _send_bytes(self, body: bytes, content_type: str, status: int = 200):
            self.send_response(status)
            self.send_header("Content-Type", content_type)
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self):
            if self.path in ("/progress", "/export/progress"):
                self._send_json(json.dumps(_get_progress()).encode("utf-8"))
                return
            request_path = urllib.parse.urlparse(self.path).path
            if request_path == "/review/status":
                self._send_json(json.dumps(_get_review_status()).encode("utf-8"))
                return
            if request_path.startswith("/event-photo/"):
                photo_hash = urllib.parse.unquote(request_path[len("/event-photo/"):])
                conn = connect(db_path)
                try:
                    row = conn.execute("SELECT path FROM photos WHERE file_hash = ?", (photo_hash,)).fetchone()
                finally:
                    conn.close()
                if row is None or not Path(row[0]).is_file():
                    self.send_response(404); self.end_headers(); return
                with Image.open(row[0]) as source:
                    image = ImageOps.exif_transpose(source).convert("RGB")
                    image.thumbnail((640, 360), Image.LANCZOS)
                    output = io.BytesIO()
                    image.save(output, format="JPEG", quality=85)
                self._send_bytes(output.getvalue(), "image/jpeg")
                return
            if self.path == "/" or self.path == "":
                body = _render_index(
                    rendered_dir, spreads_path, _size(), _orientation(), style, mount, None,
                    db_path, event_details_path, review_report_path, _get_review_status(),
                    str(Path(exports_dir) / "stage_reviews"),
                )
                self.send_response(200)
                self.send_header("Content-Type", "text/html; charset=utf-8")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)
                return
            self.send_response(404)
            self.end_headers()

        def do_POST(self):
            request_path = urllib.parse.urlparse(self.path).path
            if request_path == "/event-details":
                try:
                    details = json.loads(self.rfile.read(int(self.headers.get("Content-Length", 0))).decode("utf-8"))
                except (json.JSONDecodeError, UnicodeDecodeError):
                    self._send_json(b'{"error":"Invalid event details JSON."}', 400)
                    return
                if not isinstance(details, dict) or not isinstance(details.get("include"), bool):
                    self._send_json(b'{"error":"Event details must include a boolean include value."}', 400)
                    return
                fields = ("function_name", "venue", "event_date", "event_time", "bride_name", "groom_name",
                          "couple_photo_hash")
                normalized = {"include": details["include"]}
                for field in fields:
                    value = details.get(field, "")
                    if not isinstance(value, str):
                        self._send_json(json.dumps({"error": f"{field} must be text."}).encode("utf-8"), 400)
                        return
                    max_length = 100 if field == "function_name" else (120 if field == "venue" else 80)
                    if len(value) > max_length:
                        self._send_json(
                            json.dumps({"error": f"{field} exceeds {max_length} characters."}).encode("utf-8"), 400,
                        )
                        return
                    normalized[field] = value
                if normalized["include"] and (
                    not normalized["function_name"].strip() or not normalized["couple_photo_hash"]
                ):
                    self._send_json(
                        b'{"error":"Enter a function title and select a couple photo, or disable the opening page."}',
                        400,
                    )
                    return
                if normalized["couple_photo_hash"]:
                    conn = connect(db_path)
                    try:
                        exists = conn.execute(
                            "SELECT 1 FROM photos WHERE file_hash = ?",
                            (normalized["couple_photo_hash"],),
                        ).fetchone()
                    finally:
                        conn.close()
                    if exists is None:
                        self._send_json(b'{"error":"Selected couple photo was not found."}', 400)
                        return
                os.makedirs(os.path.dirname(event_details_path) or ".", exist_ok=True)
                with open(event_details_path, "w", encoding="utf-8") as f:
                    json.dump(normalized, f, indent=2)
                self._send_json(b'{"ok":true}')
                return

            if request_path == "/review/start":
                if not Path(spreads_path).is_file():
                    self._send_json(b'{"error":"Generate the storyboard and render spreads before reviewing."}', 409)
                    return
                with lock:
                    with review_status_lock:
                        if review_status["running"]:
                            self._send_json(b'{"error":"Album review is already running."}', 409)
                            return
                    from project_app import _start_album_review
                    if not _start_album_review():
                        self._send_json(
                            b'{"error":"Another pipeline stage is running. Wait for it to finish before reviewing."}',
                            409,
                        )
                        return
                    with review_status_lock:
                        review_status.update({
                            "running": True, "completed": False, "message": "Preparing review batches...",
                            "error": "", "proc": None,
                        })
                    thread = threading.Thread(target=_run_review, daemon=True)
                    try:
                        thread.start()
                    except RuntimeError as exc:
                        with review_status_lock:
                            review_status.update({
                                "running": False, "completed": True, "message": "",
                                "error": f"Could not start album review: {exc}", "proc": None,
                            })
                        from project_app import _finish_album_review
                        _finish_album_review()
                        self._send_json(
                            json.dumps({"error": f"Could not start album review: {exc}"}).encode("utf-8"),
                            500,
                        )
                        return
                self._send_json(b'{"ok":true}', 202)
                return

            if request_path != "/export":
                self.send_response(404)
                self.end_headers()
                return

            with lock:
                if _get_review_status()["running"]:
                    self._send_json(
                        b'{"error":"Wait for album review to finish before exporting."}',
                        409,
                    )
                    return
                try:
                    _set_progress("Choose a destination for the PDF...")
                    # Single native "Save As" dialog, per user request (2026-09-01): pick
                    # location AND filename in one step, no separate "choose folder" step
                    # and no auto-generated name forced on the user.
                    try:
                        import tkinter
                        from tkinter import filedialog
                        root = tkinter.Tk()
                        root.withdraw()
                        root.attributes("-topmost", True)
                        out_pdf = filedialog.asksaveasfilename(
                            title="Save album as", defaultextension=".pdf", initialfile="album.pdf",
                            filetypes=[("PDF files", "*.pdf"), ("All files", "*.*")],
                        )
                        root.destroy()
                    except Exception:
                        out_pdf = ""
                    if not out_pdf:
                        _set_progress("", False)
                        self._send_json(json.dumps({"cancelled": True}).encode("utf-8"))
                        return
                    os.makedirs(os.path.dirname(out_pdf) or ".", exist_ok=True)
                    current_size = _size()
                    current_orientation = _orientation()
                    opening_page = None
                    if Path(event_details_path).exists():
                        with open(event_details_path, encoding="utf-8") as f:
                            event_details = json.load(f)
                        if event_details.get("include"):
                            conn = connect(db_path)
                            try:
                                photo = conn.execute(
                                    "SELECT path FROM photos WHERE file_hash = ?",
                                    (event_details.get("couple_photo_hash"),),
                                ).fetchone()
                            finally:
                                conn.close()
                            if photo is None or not Path(photo[0]).is_file():
                                raise RuntimeError("The selected opening-page couple photo is no longer available.")
                            opening_page = {"details": event_details, "photo_path": photo[0]}
                    results = run_preflight(
                        rendered_dir, spreads_path, current_size, current_orientation,
                        on_progress=_set_progress,
                    )
                    failed = [r for r in results if not r.get("ok")]
                    if failed:
                        # Most common cause: the rendered spreads were produced at a
                        # different size/orientation than the one currently selected (e.g.
                        # the size was changed after rendering, without re-rendering).
                        # Surface the first concrete issue plus a pointer to the fix rather
                        # than a bare count, per user report (2026-09-02) of an opaque
                        # "preflight failed" message.
                        sample = "; ".join(failed[0].get("issues", [])) or "unknown issue"
                        raise RuntimeError(
                            f"{len(failed)} spread(s) failed preflight ({sample}). "
                            "Re-run Render on the Spread Editor screen at the current print size/orientation, then export again."
                        )
                    page_count = export_pdf(
                        rendered_dir, spreads_path, out_pdf, skip_failed=False,
                        size=current_size, orientation=current_orientation,
                        preflight_results=results, on_progress=_set_progress,
                        opening_page=opening_page, style_name=style,
                    )
                    # Export succeeded and the PDF is safely outside exports_dir now -- clear
                    # the working project data (DB + exports/ folder: spreads.json,
                    # crops.json, rendered_spreads/) so the next project starts fresh, per
                    # user request (2026-09-01). Source photos are never touched -- this only
                    # ever deletes db_path and exports_dir. (2026-09-02: this used to reset
                    # project_app's old chain-checkpoint state, which no longer exists after
                    # the per-step-controls rework -- that stale import was raising and
                    # silently skipping the wipe/reset below, even though the PDF itself had
                    # already been written by this point.)
                    import project_app
                    project_app._wipe_project(db_path, exports_dir)
                    if isinstance(size, dict):
                        size["size"] = ""
                        size["orientation"] = "landscape"
                    _set_progress("Export complete", False)
                    resp = {"ok": True, "pages": page_count, "out": out_pdf}
                except Exception as e:
                    _set_progress("", False)
                    resp = {"ok": False, "error": str(e)}
            self._send_json(json.dumps(resp).encode("utf-8"))

    return Handler


def run(rendered_dir: str, spreads_path: str, db_path: str, exports_dir: str, size: str, style: str,
        port: int, mount: str = "") -> None:
    server = ThreadingHTTPServer(
        ("127.0.0.1", port), make_handler(rendered_dir, spreads_path, db_path, exports_dir, size, style, mount),
    )
    print(f"Serving export UI at http://127.0.0.1:{port}/")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Local web UI for preflight + PDF export")
    parser.add_argument("--rendered-dir", default="exports/rendered_spreads")
    parser.add_argument("--spreads", default="exports/spreads.json")
    parser.add_argument("--db", default="cache/project_full.db")
    parser.add_argument("--exports", default="exports")
    parser.add_argument("--size", default=DEFAULT_SIZE)
    parser.add_argument("--style", default=DEFAULT_STYLE)
    parser.add_argument("--port", type=int, default=8004)
    args = parser.parse_args()
    run(args.rendered_dir, args.spreads, args.db, args.exports, args.size, args.style, args.port)
