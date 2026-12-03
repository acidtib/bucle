#!/usr/bin/env python3

import hashlib
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest


COMPARE = Path(__file__).resolve().parent / "compare_cuda.py"
VOCAB, VISITS, TOP = 200058, 48, 8
SHORT = [13225, 11, 2375, 0]


class CompareCudaOracleTest(unittest.TestCase):
    def setUp(self):
        self.directory = tempfile.TemporaryDirectory()
        self.addCleanup(self.directory.cleanup)
        self.root = Path(self.directory.name)
        self.model = self.root / "windows" / "Inkling.gguf"
        self.bucle = self.root / "windows" / "bucle.exe"
        self.oracle = self.root / "copied-oracle"
        self.out = self.root / "out"
        self.model.parent.mkdir()
        self.oracle.mkdir()
        self.model.write_bytes(b"model")
        self.bucle.write_bytes(b"")
        self.logits = self.oracle / "short.cpu.f32"
        self.routes = self.oracle / "short.cpu.i32"
        self.logits.write_bytes(b"\0" * (len(SHORT) * VOCAB * 4))
        self.routes.write_bytes(b"\0" * (len(SHORT) * VISITS * TOP * 4))
        self.manifest = self.oracle / "short.cpu.manifest.json"
        self.write_manifest()

    def command(self):
        return [
            "logits", "/linux/models/Inkling.gguf", "--device", "cpu", "--binary",
            "--tokens", "13225", "11", "2375", "0",
            "--dump-routes", "/linux/oracle/short.cpu.i32",
        ]

    def write_manifest(self, command=None, model_hash=None):
        data = {
            "bucle": "0" * 64,
            "model": model_hash or hashlib.sha256(self.model.read_bytes()).hexdigest(),
            "experts": None,
            "command": command or self.command(),
            "logits": len(SHORT) * VOCAB * 4,
            "routes": len(SHORT) * VISITS * TOP * 4,
        }
        self.manifest.write_text(json.dumps(data))

    def run_compare(self):
        return subprocess.run(
            [
                sys.executable, str(COMPARE), str(self.model), "--bucle", str(self.bucle),
                "--cpu-dir", str(self.oracle), "--out", str(self.out),
                "--cases", "short", "--oracle-only", "--accept-cpu-oracle",
            ],
            capture_output=True, text=True, check=False)

    def test_accepts_copied_linux_oracle_without_regenerating(self):
        before = self.logits.read_bytes()
        result = self.run_compare()
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        self.assertEqual(self.logits.read_bytes(), before)

    def test_rejects_manifest_with_other_model_hash(self):
        before = self.logits.read_bytes()
        self.write_manifest(model_hash="1" * 64)
        result = self.run_compare()
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("oracle model hash", result.stderr)
        self.assertEqual(self.logits.read_bytes(), before)

    def test_rejects_manifest_with_other_command(self):
        before = self.logits.read_bytes()
        command = self.command()
        command[command.index("2375")] = "2376"
        self.write_manifest(command=command)
        result = self.run_compare()
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("oracle command", result.stderr)
        self.assertEqual(self.logits.read_bytes(), before)

    def test_rejects_manifest_without_dump_routes(self):
        before = self.logits.read_bytes()
        command = self.command()
        index = command.index("--dump-routes")
        del command[index:index + 2]
        self.write_manifest(command=command)
        result = self.run_compare()
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("oracle command", result.stderr)
        self.assertEqual(self.logits.read_bytes(), before)

    def test_missing_manifest_fails_without_regenerating(self):
        before = self.logits.read_bytes()
        self.manifest.unlink()
        result = self.run_compare()
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("cannot read oracle manifest", result.stderr)
        self.assertEqual(self.logits.read_bytes(), before)


if __name__ == "__main__":
    unittest.main()
