"""Phase 3 fifth slice: export screen (idea §19) -- print size/style at a glance,
preflight check results, and a PDF export trigger. Wraps `export_pdf.py`'s existing
`run_preflight`/`export_pdf` functions (no new preflight/export logic); this module is
just the browser UI over them, consistent with the other Phase 3 apps.

Print size and design style are chosen at app startup (`--size`/`--style`, same flags
`spread_editor_app.py` already takes for regenerate) rather than picked per-export here --
changing them means re-rendering every spread at the new size/style first (Dashboard's
pipeline or Spread Editor's regenerate-all), so this screen displays the active choice and
explains that, rather than offering a selector that would silently do nothing.
"""

import argparse
import io
import html
import json
import os
import threading
import urllib.parse
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

from PIL import Image, ImageOps

from db import connect
import web_theme
from export_pdf import export_pdf, run_preflight
from layout_geometry import DEFAULT_ORIENTATION, DEFAULT_SIZE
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


def _render_index(rendered_dir: str, spreads_path: str, size: str, orientation: str, style: str,
                   mount: str, message: str | None, db_path: str | None = None,
                   event_details_path: str | None = None) -> bytes:
    results = run_preflight(rendered_dir, spreads_path, size, orientation) if Path(spreads_path).exists() else []
    passed = sum(1 for r in results if r.get("ok"))
    can_export = bool(results)
    event_details = {}
    if event_details_path and Path(event_details_path).exists():
        with open(event_details_path, encoding="utf-8") as f:
            event_details = json.load(f)
    event_photo_hash = event_details.get("couple_photo_hash", "")
    photo_options = _event_photo_options(db_path, event_photo_hash)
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
    event_details_path = os.path.join(exports_dir, "event_details.json")

    def _set_progress(message: str, running: bool = True) -> None:
        with progress_lock:
            progress_state["message"] = message
            progress_state["running"] = running

    def _get_progress() -> dict:
        with progress_lock:
            return dict(progress_state)

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, fmt, *args):
            pass

        def _send_json(self, body: bytes, status: int = 200):
            self.send_response(status)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self):
            if self.path in ("/progress", "/export/progress"):
                self._send_json(json.dumps(_get_progress()).encode("utf-8"))
                return
            request_path = urllib.parse.urlparse(self.path).path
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
                    db_path, event_details_path,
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
            if self.path == "/event-details":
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

            if self.path != "/export":
                self.send_response(404)
                self.end_headers()
                return

            with lock:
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
