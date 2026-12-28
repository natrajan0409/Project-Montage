import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import app


class AppResumeTests(unittest.TestCase):
    def test_resume_preserves_database_and_exports(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            db_path = root / "project.db"
            exports_dir = root / "exports"
            exports_dir.mkdir()
            db_path.write_text("existing project", encoding="utf-8")
            export_path = exports_dir / "spreads.json"
            export_path.write_text("existing exports", encoding="utf-8")

            with patch.object(app.project_app, "_wipe_project") as wipe:
                app._prepare_project_data(str(db_path), str(exports_dir), resume=True)

            wipe.assert_not_called()
            self.assertEqual(db_path.read_text(encoding="utf-8"), "existing project")
            self.assertEqual(export_path.read_text(encoding="utf-8"), "existing exports")

    def test_resume_rejects_missing_database_without_creating_project_data(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            exports_dir = root / "exports"
            exports_dir.mkdir()
            db_path = root / "missing.db"

            with self.assertRaisesRegex(FileNotFoundError, "Cannot resume: project database"):
                app._prepare_project_data(str(db_path), str(exports_dir), resume=True)

            self.assertFalse(db_path.exists())

    def test_normal_launch_still_uses_fresh_project_clear(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            with patch.object(app.project_app, "_wipe_project") as wipe:
                app._prepare_project_data(
                    str(Path(temp_dir) / "project.db"),
                    str(Path(temp_dir) / "exports"),
                    resume=False,
                )

            wipe.assert_called_once()


if __name__ == "__main__":
    unittest.main()
