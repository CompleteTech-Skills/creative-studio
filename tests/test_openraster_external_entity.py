"""Offline regression coverage for external entities in OpenRaster XML."""
from pathlib import Path
import tempfile
import unittest
import zipfile

from test_production_render import fixture_project
from production_render import render_shot
from production_adapter import DefusedXmlException, export_openraster, read_openraster


class OpenRasterExternalEntityTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory(prefix="hatch-ora-entity-")
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        bundle = fixture_project(self.root / "project")
        self.render = self.root / "render"
        render_shot(bundle, "first", self.render)
        self.source = self.root / "source.ora"
        export_openraster(self.render, 0, self.source)
        with zipfile.ZipFile(self.source) as archive:
            self.stack = archive.read("stack.xml").decode("utf-8").split("?>", 1)[1]

    def _with_stack(self, name, stack):
        target = self.root / name
        with zipfile.ZipFile(self.source) as original, zipfile.ZipFile(target, "w") as edited:
            for info in original.infolist():
                edited.writestr(info, stack if info.filename == "stack.xml" else original.read(info.filename))
        return target

    def test_external_entities_are_rejected_without_exposing_local_file_contents(self):
        sentinel_contents = "SENTINEL_CONTENT_MUST_NOT_ESCAPE"
        sentinel = self.root / "sentinel.txt"
        sentinel.write_text(sentinel_contents, encoding="utf-8")
        system_id = sentinel.as_uri()

        for encoding in ("utf-8", "utf-16"):
            with self.subTest(encoding=encoding):
                clean = (f"<?xml version='1.0' encoding='{encoding}'?>{self.stack}").encode(encoding)
                image, _ = read_openraster(self._with_stack("control.ora", clean))
                image.close()

                named_stack = self.stack.replace('name="', 'name="&external;', 1)
                document = (
                    f"<?xml version='1.0' encoding='{encoding}'?>"
                    f"<!DOCTYPE image [<!ENTITY external SYSTEM '{system_id}'>]>"
                    f"{named_stack}"
                ).encode(encoding)
                target = self._with_stack("external-entity.ora", document)
                with self.assertRaises(ValueError) as raised:
                    read_openraster(target)
                self.assertNotIn(sentinel_contents, str(raised.exception))
                self.assertIsInstance(raised.exception.__cause__, DefusedXmlException)


if __name__ == "__main__":
    unittest.main()
