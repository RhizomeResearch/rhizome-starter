"""Offline checks for the GitLab handoff and release lock gate."""

import hashlib
import io
import json
import os
import tempfile
import unittest
import zipfile
from pathlib import Path
from unittest.mock import patch

from qualify import (
    LIBRARIES,
    PYPI,
    extract_candidate,
    manifest_pins,
    released,
    training_pins,
)

PAYLOAD = b"candidate"
DIGEST = hashlib.sha256(PAYLOAD).hexdigest()
COMMIT = "a" * 40
NAME = "dist/xylax-2.0.0-py3-none-any.whl"


class QualificationTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.directory = Path(tmp.name)

    def extract(self, *, payload=PAYLOAD, member=NAME, commit=COMMIT):
        with zipfile.ZipFile(io.BytesIO(), "w") as archive:
            archive.writestr(
                "dist/verified.env",
                f"UPSTREAM_JOB_ID=42\nUPSTREAM_COMMIT={COMMIT}\nWHEEL_SHA256={DIGEST}\n",
            )
            archive.writestr(member, payload)
            archive.writestr("../other", b"unrelated file")
            return extract_candidate(
                archive, self.directory, "xylax", "42", commit, DIGEST
            )

    def test_extracts_only_the_verified_wheel(self):
        wheel = self.extract()
        self.assertEqual(self.directory / Path(NAME).name, wheel)
        self.assertEqual(wheel.read_bytes(), PAYLOAD)
        self.assertEqual(list(self.directory.iterdir()), [wheel])

    def test_rejects_mismatched_downloads(self):
        for args in [
            {"commit": "b" * 40},
            {"member": "dist/auxinax-3.0.0-py3-none-any.whl"},
            {"member": "dist/xylax-0/../../escape.whl"},
            {"payload": b"changed"},
        ]:
            with self.subTest(**args), self.assertRaises(ValueError):
                self.extract(**args)
        self.assertEqual(list(self.directory.iterdir()), [])

    def test_release_requires_all_four_hashed_pypi_wheels(self):
        lock = self.directory / "uv.lock"
        packages = [
            f'[[package]]\nname = "{name}"\nsource = {{ registry = "{PYPI}" }}\n'
            f'wheels = [{{ hash = "sha256:{DIGEST}" }}]\n'
            for name in LIBRARIES
        ]
        complete = "".join(packages)
        lock.write_text(complete)
        self.assertTrue(released(lock))
        for bad in [
            "".join(packages[1:]),
            complete.replace(PYPI, ".wheels", 1),
            complete.replace(DIGEST, "bad", 1),
        ]:
            lock.write_text(bad)
            self.assertFalse(released(lock))

    def test_manifest_requires_one_exact_pin_per_library(self):
        manifest = self.directory / "manifest.json"
        projects = [{"slug": slug, "commit_sha": COMMIT} for slug in LIBRARIES]
        manifest.write_text(json.dumps({"projects": projects}))
        self.assertEqual(manifest_pins(manifest), dict.fromkeys(LIBRARIES, COMMIT))
        for bad in [
            projects[:-1],
            [*projects, projects[0]],
            [*projects[1:], {"slug": LIBRARIES[0], "commit_sha": "main"}],
        ]:
            manifest.write_text(json.dumps({"projects": bad}))
            with self.assertRaises(ValueError):
                manifest_pins(manifest)

    @patch.dict(os.environ, {}, clear=True)
    def test_training_peers_default_to_main_and_accept_only_exact_pins(self):
        self.assertEqual(training_pins(), {})
        os.environ.update(MERISTAX_REF="main", AUXINAX_REF="")
        self.assertEqual(training_pins(), {})
        os.environ["MERISTAX_REF"] = COMMIT
        self.assertEqual(training_pins(), {"meristax": COMMIT})
        os.environ["AUXINAX_REF"] = "b" * 40
        self.assertEqual(training_pins(), {"meristax": COMMIT, "auxinax": "b" * 40})
        os.environ["AUXINAX_REF"] = "branch"
        with self.assertRaisesRegex(ValueError, "auxinax commit"):
            training_pins()
