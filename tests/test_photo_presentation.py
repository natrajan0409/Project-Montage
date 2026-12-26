import io
import json
import sqlite3
import sys
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from unittest.mock import patch

from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from crop_stage import apply_framing, expand_to_aspect
from db import SCHEMA, _migrate
from event_page import render_opening_page
from export_pdf import export_pdf
from layout_geometry import get_geometry
from photo_effects import apply_effect, suggest_effect
from render_stage import caption_text
from shortlist_stage import selection_score


class PhotoPresentationTests(unittest.TestCase):
    def test_crop_aspect_expands_without_cutting_subject(self):
        subject = (40, 30, 60, 70)
        crop = expand_to_aspect(subject, 100, 100, 1.0)

        self.assertAlmostEqual((crop[2] - crop[0]) / (crop[3] - crop[1]), 1.0)
        self.assertLessEqual(crop[0], subject[0])
        self.assertLessEqual(crop[1], subject[1])
        self.assertGreaterEqual(crop[2], subject[2])
        self.assertGreaterEqual(crop[3], subject[3])
        self.assertEqual(expand_to_aspect((5, 5, 95, 95), 100, 100, 2.0), (5, 5, 95, 95))

    def test_manual_framing_stays_in_image_and_keeps_auto_box(self):
        initial = {
            "crop_box": [20, 20, 60, 60],
            "auto_crop_box": [20, 20, 60, 60],
            "image_size": [100, 100],
        }
        framed = apply_framing(initial, 100, 0, 2.0)

        self.assertEqual(framed["auto_crop_box"], initial["auto_crop_box"])
        self.assertEqual(framed["crop_box"], [70.0, 30.0, 90.0, 50.0])
        self.assertEqual(framed["framing"], {"x": 100, "y": 0, "zoom": 2.0})

    def test_camera_attention_is_a_gentle_bonus_not_a_candid_penalty(self):
        base = selection_score(50, 5, "not_applicable")

        self.assertEqual(selection_score(50, 5, "looking_away"), base)
        self.assertGreater(selection_score(50, 5, "looking_at_camera"), base)

    def test_tonal_suggestion_is_subtle_and_applied_only_when_requested(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            photo_path = Path(temp_dir) / "dim.jpg"
            Image.new("RGB", (32, 32), (40, 40, 40)).save(photo_path)
            suggestion = suggest_effect(str(photo_path))
            self.assertEqual(suggestion["kind"], "brightness")

            original = Image.new("RGB", (1, 1), (40, 40, 40))
            adjusted = apply_effect(original, suggestion)

        self.assertGreater(adjusted.getpixel((0, 0))[0], original.getpixel((0, 0))[0])
        with self.assertRaises(ValueError):
            apply_effect(original, {"kind": "brightness", "factor": 2.0})

    def test_caption_can_be_custom_or_empty(self):
        self.assertEqual(caption_text({"event": "bride_portrait"}), "Bride Portrait")
        self.assertEqual(caption_text({"event": "bride_portrait", "caption": "Our day!"}), "Our day!")
        self.assertEqual(caption_text({"event": "bride_portrait", "caption": ""}), "")

    def test_opening_page_uses_spread_geometry_and_selected_photo(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            photo_path = Path(temp_dir) / "couple.jpg"
            Image.new("RGB", (80, 80), (200, 20, 20)).save(photo_path)
            page = render_opening_page(
                {
                    "function_name": "Wedding",
                    "bride_name": "Asha",
                    "groom_name": "Raj",
                    "venue": "Garden",
                    "event_date": "2026-12-26",
                    "event_time": "18:00",
                },
                str(photo_path),
                "8x8",
                "landscape",
                "modern_minimal",
            )

        geometry = get_geometry("8x8", "landscape")
        self.assertEqual(page.size, (geometry.canvas_w, geometry.canvas_h))
        photo_center_y = round(page.height * 0.28) + (round(page.height * 0.48) - 80) // 2 + 40
        pixel = page.getpixel((page.width // 2, photo_center_y))
        self.assertTrue(all(abs(actual - expected) <= 2 for actual, expected in zip(pixel, (200, 20, 20))))

    def test_export_prepends_optional_opening_page(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            rendered_dir = Path(temp_dir) / "rendered"
            rendered_dir.mkdir()
            spreads_path = Path(temp_dir) / "spreads.json"
            geometry = get_geometry("8x8", "landscape")
            spread_image = Image.new("RGB", (geometry.canvas_w, geometry.canvas_h), "white")
            spread_image.save(rendered_dir / "spread_001_hero.jpg", "JPEG")
            spreads_path.write_text(json.dumps([
                {"spread": 1, "layout": "hero", "event": "ceremony", "slots": {}},
            ]), encoding="utf-8")
            out_pdf = Path(temp_dir) / "album.pdf"
            opening_image = Image.new("RGB", spread_image.size, "white")

            with patch("export_pdf.render_opening_page", return_value=opening_image):
                with patch.object(Image.Image, "save") as save_mock:
                    with redirect_stdout(io.StringIO()):
                        page_count = export_pdf(
                            str(rendered_dir),
                            str(spreads_path),
                            str(out_pdf),
                            size="8x8",
                            opening_page={"details": {"function_name": "Wedding"}, "photo_path": "couple.jpg"},
                        )

        self.assertEqual(page_count, 2)
        self.assertEqual(len(save_mock.call_args.kwargs["append_images"]), 1)
        self.assertTrue(save_mock.call_args.kwargs["save_all"])

    def test_database_includes_camera_attention_column(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            conn = sqlite3.connect(Path(temp_dir) / "project.db")
            old_schema = SCHEMA.replace(
                "    camera_attention    TEXT,              -- gaze category for posed portraits; NULL until analyzed\n",
                "",
            )
            conn.executescript(old_schema)
            _migrate(conn)
            columns = {row[1] for row in conn.execute("PRAGMA table_info(photos)")}
            conn.close()

        self.assertIn("camera_attention", columns)


if __name__ == "__main__":
    unittest.main()
