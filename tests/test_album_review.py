import io
import json
import sys
import tempfile
import threading
import time
import unittest
from contextlib import redirect_stdout
from http.server import ThreadingHTTPServer
from pathlib import Path
from unittest.mock import Mock, patch
from urllib.request import Request, urlopen

from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import project_app
import review_stage
from db import connect
import export_app
from export_app import _read_review_report, _review_html, _stage_review_html, make_handler


class AlbumReviewTests(unittest.TestCase):
    def test_contact_sheet_contains_all_requested_spreads(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            rendered_dir = Path(temp_dir)
            spreads = []
            for number in range(1, 4):
                Image.new("RGB", (320, 180), (number * 30, 40, 50)).save(
                    rendered_dir / f"spread_{number:03d}_hero.jpg",
                )
                spreads.append({"spread": number})

            sheet = review_stage.build_contact_sheet(spreads, str(rendered_dir))

        self.assertEqual(sheet.size, (1280, 864))

    def test_findings_must_reference_existing_spreads_and_slots(self):
        metadata = [{"spread": 4, "slots": [{"slot": "hero"}]}]
        findings = review_stage.parse_findings(
            json.dumps({"findings": [{
                "spread": 4,
                "slot": "hero",
                "category": "framing",
                "severity": "medium",
                "evidence": "The subject is close to the page edge.",
                "suggestion": "Adjust the crop focus inward.",
            }]}),
            metadata,
        )

        self.assertEqual(findings[0]["spread"], 4)
        self.assertEqual(findings[0]["slot"], "hero")
        with self.assertRaisesRegex(ValueError, "unknown slot"):
            review_stage.parse_findings(
                json.dumps({"findings": [{
                    "spread": 4, "slot": "unknown", "category": "framing",
                    "severity": "low", "evidence": "Evidence.", "suggestion": "Change.",
                }]}),
                metadata,
            )

    def test_review_server_http_errors_include_the_server_response_body(self):
        response = Mock(status_code=500, text="model failed to allocate vision memory")
        with patch.object(review_stage.requests, "post", return_value=response):
            with self.assertRaisesRegex(
                review_stage.requests.HTTPError,
                "HTTP 500: model failed to allocate vision memory",
            ):
                review_stage._post_review({})

    def test_checkpoint_requests_constrained_findings_json(self):
        response = Mock(status_code=200, text="")
        response.json.return_value = {
            "choices": [{"message": {"content": '{"findings": []}'}}],
        }
        image = Image.new("RGB", (64, 48), "white")
        metadata = [{
            "filename": "photo.jpg", "event_tag": "ceremony",
        }]
        with patch.object(review_stage.requests, "post", return_value=response) as post:
            findings = review_stage._checkpoint_review_batch("qwen", image, metadata)

        payload = post.call_args.kwargs["json"]
        self.assertEqual(findings, [])
        self.assertEqual(payload["response_format"]["type"], "json_schema")
        self.assertIn(
            "findings",
            payload["response_format"]["json_schema"]["schema"]["required"],
        )

    def test_invalid_review_schema_error_includes_model_response_excerpt(self):
        with self.assertRaisesRegex(
            ValueError, "Reviewer JSON must contain a findings array.*unexpected",
        ):
            review_stage._parse_checkpoint_findings(
                '{"unexpected": []}', "qwen", [{"filename": "photo.jpg"}],
            )

    def test_non_json_review_error_includes_finish_reason_and_response_excerpt(self):
        with self.assertRaisesRegex(
            ValueError, "Finish reason: stop.*Response: 'No clear issues found'",
        ):
            review_stage._parse_checkpoint_findings(
                "No clear issues found", "qwen", [], finish_reason="stop",
            )

    def test_review_processes_every_spread_in_batches_and_persists_report(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            db_path = root / "project.db"
            conn = connect(db_path)
            conn.close()
            spreads = [
                {"spread": number, "event": "ceremony", "layout": "hero", "slots": {}}
                for number in range(1, 6)
            ]
            spreads_path = root / "spreads.json"
            spreads_path.write_text(json.dumps(spreads), encoding="utf-8")
            rendered_dir = root / "rendered"
            rendered_dir.mkdir()
            for spread in spreads:
                Image.new("RGB", (320, 180), "white").save(
                    rendered_dir / f"spread_{spread['spread']:03d}_hero.jpg",
                )
            report_path = root / "exports" / "album_review.json"
            progress = []
            batches = []

            def review_batch(sheet, metadata, album_outline):
                batches.append([item["spread"] for item in metadata])
                self.assertEqual(len(album_outline), 5)
                return []

            with patch.object(review_stage, "start_review_server", return_value=object()):
                with patch.object(review_stage, "stop_review_server"):
                    with patch.object(review_stage, "_review_batch", side_effect=review_batch):
                        with redirect_stdout(io.StringIO()):
                            report = review_stage.review_album(
                                str(db_path), str(spreads_path), str(rendered_dir), str(report_path),
                                on_progress=progress.append,
                            )

            persisted = json.loads(report_path.read_text(encoding="utf-8"))

        self.assertEqual(report["reviewed_spreads"], 5)
        self.assertEqual(batches, [[1, 2, 3, 4], [5]])
        self.assertEqual(persisted["findings"], [])
        self.assertIn("2/2 batches processed", progress[-1])

    def test_qwen_checkpoint_reviews_all_completed_candidates_and_saves_report(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            db_path = root / "project.db"
            conn = connect(db_path)
            for index in range(5):
                path = root / f"photo_{index}.jpg"
                Image.new("RGB", (64, 48), (index * 20, 40, 50)).save(path)
                conn.execute(
                    "INSERT INTO photos (file_hash, path, filename, file_size, is_qwen_candidate, "
                    "event_tag, album_value, ai_description, camera_attention) "
                    "VALUES (?, ?, ?, ?, 1, ?, 7, ?, ?)",
                    (
                        f"hash-{index}", str(path), path.name, path.stat().st_size,
                        "ceremony", "A ceremony moment.", "looking_at_camera",
                    ),
                )
            conn.commit()
            conn.close()
            batches = []
            progress = []

            def review_batch(checkpoint, sheet, metadata):
                batches.append([item["filename"] for item in metadata])
                return []

            with patch.object(review_stage, "start_review_server", return_value=object()):
                with patch.object(review_stage, "stop_review_server"):
                    with patch.object(review_stage, "_checkpoint_review_batch", side_effect=review_batch):
                        with redirect_stdout(io.StringIO()):
                            report = review_stage.review_checkpoint(
                                "qwen", str(db_path), str(root / "spreads.json"),
                                str(root / "rendered"), str(root / "qwen-review.json"),
                                on_progress=progress.append,
                            )

            saved = json.loads((root / "qwen-review.json").read_text(encoding="utf-8"))

        self.assertEqual(sum(map(len, batches)), 5)
        self.assertEqual([len(batch) for batch in batches], [4, 1])
        self.assertEqual(report["reviewed_items"], 5)
        self.assertEqual(saved["checkpoint"], "qwen")
        self.assertIn("5/5 photos processed", progress[-1])

    def test_spread_checkpoint_reviews_assigned_source_photos(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            db_path = root / "project.db"
            conn = connect(db_path)
            slots = {}
            for slot in ("hero", "support_1"):
                path = root / f"{slot}.jpg"
                Image.new("RGB", (64, 48), "white").save(path)
                conn.execute(
                    "INSERT INTO photos (file_hash, path, filename, file_size) VALUES (?, ?, ?, ?)",
                    (slot, str(path), path.name, path.stat().st_size),
                )
                slots[slot] = {"filename": path.name}
            conn.commit()
            conn.close()
            spreads_path = root / "spreads.json"
            spreads_path.write_text(json.dumps([{
                "spread": 3, "event": "ceremony", "slots": slots,
            }]), encoding="utf-8")
            observed = []

            def review_batch(checkpoint, sheet, metadata):
                observed.append((checkpoint, sheet.size, metadata))
                return []

            with patch.object(review_stage, "start_review_server", return_value=object()):
                with patch.object(review_stage, "stop_review_server"):
                    with patch.object(review_stage, "_checkpoint_review_batch", side_effect=review_batch):
                        with redirect_stdout(io.StringIO()):
                            report = review_stage.review_checkpoint(
                                "spread", str(db_path), str(spreads_path),
                                str(root / "rendered"), str(root / "spread-review.json"),
                            )

        self.assertEqual(report["reviewed_items"], 1)
        self.assertEqual(observed[0][0], "spread")
        self.assertEqual([item["slot"] for item in observed[0][2][0]["slots"]], ["hero", "support_1"])
        self.assertGreater(observed[0][1][0], 512)

    def test_stage_review_finding_requires_a_current_spread_target_to_send(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            db_path = root / "project.db"
            photo_path = root / "photo.jpg"
            Image.new("RGB", (32, 32), "white").save(photo_path)
            conn = connect(db_path)
            conn.execute(
                "INSERT INTO photos (file_hash, path, filename, file_size, is_qwen_candidate, "
                "ai_description) VALUES ('hash', ?, 'photo.jpg', ?, 1, 'A moment.')",
                (str(photo_path), photo_path.stat().st_size),
            )
            conn.commit()
            conn.close()
            spreads_path = root / "spreads.json"
            spreads_path.write_text(json.dumps([{
                "spread": 2, "slots": {"hero": {"filename": "photo.jpg"}},
            }]), encoding="utf-8")
            rendered_dir = root / "rendered"
            rendered_dir.mkdir()
            report_dir = root / "stage_reviews"
            report_dir.mkdir()
            report = {
                "reviewed_at": "now",
                "reviewed_items": 1,
                "signature": review_stage.checkpoint_signature(
                    "qwen", str(db_path), str(spreads_path), str(rendered_dir),
                ),
                "findings": [{
                    "filename": "photo.jpg", "category": "other", "severity": "low",
                    "evidence": "The label seems inconsistent.",
                    "suggestion": "Check the event tag.",
                }],
            }
            (report_dir / "qwen.json").write_text(json.dumps(report), encoding="utf-8")

            rendered = _stage_review_html(
                str(report_dir), str(db_path), str(spreads_path), str(rendered_dir), "/editor",
            )
            self.assertIn("Approve feedback &amp; open editor", rendered)
            self.assertIn("send-review-feedback", rendered)
            self.assertNotIn("disabled", rendered)

            conn = connect(db_path)
            conn.execute("UPDATE photos SET ai_description = 'Updated annotation.' WHERE file_hash = 'hash'")
            conn.commit()
            conn.close()
            stale = _stage_review_html(
                str(report_dir), str(db_path), str(spreads_path), str(rendered_dir), "/editor",
            )
        self.assertIn("STALE", stale)
        self.assertIn("disabled", stale)

    def test_checkpoint_stage_reports_progress_and_stores_findings(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            finding = {
                "spread": 1, "slot": "hero", "severity": "medium",
                "evidence": "The source photo does not fit this event.",
                "suggestion": "Choose another photo from the same event.",
            }
            with patch(
                "review_stage.review_checkpoint",
                return_value={"reviewed_items": 2, "findings": [finding]},
            ) as review:
                result = project_app._run_stage_blocking(
                    "review_spread", str(Path(temp_dir) / "project.db"),
                    str(Path(temp_dir) / "exports"), "", "", "landscape",
                )

            job = project_app._jobs["review_spread"]

        self.assertEqual(result, 0)
        self.assertFalse(job["running"])
        self.assertIn("Review complete", job["lines"][-2])
        self.assertIn("Suggestion (medium)", job["lines"][-1])
        self.assertEqual(review.call_args.args[0], "spread")
        self.assertFalse(project_app._review_state["running"])

    def test_review_stage_markup_includes_a_retry_control(self):
        markup = project_app.stage_group_html(["review_qwen"])
        self.assertIn('data-review-retry="review_qwen"', markup)

    def test_failed_automatic_review_does_not_stop_later_pipeline_stages(self):
        completed = []

        def run_stage(key, *args):
            completed.append(key)
            with project_app._jobs_lock:
                project_app._jobs[key] = {
                    "nonblocking_failure": key == "review_qwen",
                }
            return -1 if key == "review_qwen" else 0

        with patch.object(project_app, "_run_stage_blocking", side_effect=run_stage):
            project_app._run_group(
                ["review_qwen", "shortlist"], "db", "exports", "", "", "landscape",
            )

        self.assertEqual(completed, ["review_qwen", "shortlist"])

    def test_review_does_not_publish_results_if_album_changes_mid_run(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            db_path = root / "project.db"
            conn = connect(db_path)
            conn.close()
            spreads_path = root / "spreads.json"
            spreads_path.write_text(
                json.dumps([{"spread": 1, "event": "ceremony", "layout": "hero", "slots": {}}]),
                encoding="utf-8",
            )
            rendered_dir = root / "rendered"
            rendered_dir.mkdir()
            image_path = rendered_dir / "spread_001_hero.jpg"
            Image.new("RGB", (32, 32), "white").save(image_path)
            report_path = root / "exports" / "album_review.json"

            def change_album(sheet, metadata, album_outline):
                Image.new("RGB", (64, 64), "red").save(image_path)
                return []

            with patch.object(review_stage, "start_review_server", return_value=object()):
                with patch.object(review_stage, "stop_review_server"):
                    with patch.object(review_stage, "_review_batch", side_effect=change_album):
                        with redirect_stdout(io.StringIO()):
                            with self.assertRaisesRegex(RuntimeError, "album changed"):
                                review_stage.review_album(
                                    str(db_path), str(spreads_path), str(rendered_dir), str(report_path),
                                )

            self.assertFalse(report_path.exists())

    def test_saved_report_is_marked_stale_after_render_changes(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            spreads_path = root / "spreads.json"
            spreads_path.write_text(json.dumps([{"spread": 1, "slots": {}}]), encoding="utf-8")
            rendered_dir = root / "rendered"
            rendered_dir.mkdir()
            page_path = rendered_dir / "spread_001_hero.jpg"
            Image.new("RGB", (32, 32), "white").save(page_path)
            report_path = root / "album_review.json"
            report_path.write_text(json.dumps({"signature": "old"}), encoding="utf-8")

            report, spreads = _read_review_report(str(report_path), str(spreads_path), str(rendered_dir))

        self.assertTrue(report["stale"])
        self.assertEqual(spreads[0]["spread"], 1)

    def test_review_feedback_is_escaped_and_locked_spreads_cannot_send(self):
        finding = {
            "spread": 2,
            "slot": "hero",
            "category": "caption",
            "severity": "low",
            "evidence": "<script>alert(1)</script>",
            "suggestion": "Check the caption.",
        }
        rendered = _review_html(
            {"reviewed_spreads": 1, "reviewed_at": "", "model": "local", "findings": [finding]},
            [{"spread": 2, "locked": True}],
            "/editor",
        )

        self.assertIn("&lt;script&gt;", rendered)
        self.assertIn("Unlock spread to send feedback", rendered)
        self.assertIn("disabled", rendered)

    def test_album_review_blocks_pipeline_start_until_finished(self):
        with patch.object(project_app, "_pipeline_running", return_value=False):
            try:
                self.assertTrue(project_app._start_album_review())
                self.assertFalse(project_app._start_album_review())
                self.assertTrue(project_app._any_running())
            finally:
                project_app._finish_album_review()

    def test_export_review_endpoint_reports_progress_and_renders_findings(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            db_path = root / "project.db"
            conn = connect(db_path)
            conn.close()
            spreads_path = root / "spreads.json"
            spreads_path.write_text(
                json.dumps([{
                    "spread": 1, "event": "ceremony", "layout": "hero",
                    "slots": {"hero": {"filename": "photo.jpg"}},
                }]),
                encoding="utf-8",
            )
            rendered_dir = root / "rendered"
            rendered_dir.mkdir()
            Image.new("RGB", (320, 180), "white").save(rendered_dir / "spread_001_hero.jpg")
            exports_dir = root / "exports"
            handler = make_handler(
                str(rendered_dir), str(spreads_path), str(db_path), str(exports_dir),
                {"size": "8x8", "orientation": "landscape"}, "modern_minimal", "/export",
            )
            server = ThreadingHTTPServer(("127.0.0.1", 0), handler)
            server_thread = threading.Thread(target=server.serve_forever, daemon=True)
            server_thread.start()
            base_url = f"http://127.0.0.1:{server.server_port}"

            def fake_review(db, spreads, rendered, report_path, on_progress, on_server_started):
                on_progress("PROGRESS | Album QA review | 1/1 batches processed")
                report = {
                    "reviewed_spreads": 1, "reviewed_at": "", "model": "local-test",
                    "signature": review_stage.album_signature(spreads, rendered),
                    "findings": [{
                        "spread": 1, "slot": "hero", "category": "framing",
                        "severity": "medium", "evidence": "Subject is near the edge.",
                        "suggestion": "Try a more centered crop.",
                    }],
                }
                Path(report_path).parent.mkdir(parents=True, exist_ok=True)
                Path(report_path).write_text(json.dumps(report), encoding="utf-8")
                return report

            try:
                with patch.object(export_app, "review_album", side_effect=fake_review):
                    request = Request(base_url + "/review/start", data=b"", method="POST")
                    with urlopen(request, timeout=3) as response:
                        self.assertEqual(response.status, 202)
                    deadline = time.time() + 5
                    status = {}
                    while time.time() < deadline:
                        with urlopen(base_url + "/review/status", timeout=3) as response:
                            status = json.load(response)
                        if not status["running"]:
                            break
                        time.sleep(0.02)
                    self.assertTrue(status["completed"])
                    self.assertFalse(status["error"])
                    with urlopen(base_url + "/", timeout=3) as response:
                        page = response.read().decode("utf-8")
            finally:
                server.shutdown()
                server.server_close()
                server_thread.join(timeout=3)

        self.assertIn("Approve feedback", page)
        self.assertIn("Automatic checkpoint reviews", page)
        self.assertIn("Subject is near the edge.", page)


if __name__ == "__main__":
    unittest.main()
