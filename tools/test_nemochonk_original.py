"""Offline checks for the compact NemoChonk installer."""
import contextlib
import hashlib
import io
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import nemochonk_original as installer


def sha(data):
    return hashlib.sha256(data).hexdigest()


class CompactModelTest(unittest.TestCase):
    def test_hash_covers_header_projections_and_all_shared_bytes(self):
        with tempfile.TemporaryDirectory() as tmp:
            src = Path(tmp) / "base"
            src.write_bytes(b"old.aa.unchanged.bbb.end")
            args = (src, b"new", [(4, 2), (17, 3)])
            checks = sha(src.read_bytes()), sha(b"new.11.unchanged.222.end")
            with contextlib.redirect_stdout(io.StringIO()):
                installer.check_shard(*args, io.BytesIO(b"11222"), checks)
            for data in (b"1122", b"xx222", b"1122x"):
                with self.assertRaises(ValueError):
                    installer.check_shard(*args, io.BytesIO(data), checks)
            src.write_bytes(b"old.aa.uncHanged.bbb.end")
            with self.assertRaises(ValueError):
                installer.check_shard(*args, io.BytesIO(b"11222"), checks)

    def test_unrecognized_headers_are_rejected_before_parsing(self):
        with self.assertRaisesRegex(ValueError, "header"):
            list(installer.projections(b"GGUF", (123, 4, 99, sha(b"abcd"))))

    def test_existing_model_is_never_replaced(self):
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp)
            for _, name in installer.manifest("nemochonk.sha256"):
                (base / name).touch()
            with self.assertRaises(FileExistsError):
                installer.prepare(base, base, lambda *_: self.fail("unexpected download"))
            self.assertEqual(len(list(base.iterdir())), 2)

    def test_download_requires_correct_range(self):
        with patch("urllib.request.urlopen") as mock:
            response = mock.return_value.__enter__.return_value
            response.status = 206
            response.headers = {"Content-Range": "bytes 0-1/4"}
            response.read.return_value = b"xy"
            self.assertEqual(installer.fetch("test", 0, 2, 4), b"xy")
            with self.assertRaises(ValueError):
                installer.fetch("test", 2, 2, 4)
            response.status = 200
            with self.assertRaises(ValueError):
                installer.fetch("test", 0, 2, 4)


if __name__ == "__main__":
    unittest.main()
