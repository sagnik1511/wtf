"""Startup validation rejects malformed input without scheduling simulation work."""

# Test names document the behavioral contract.
# pylint: disable=missing-class-docstring,missing-function-docstring

import copy
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

from wtf.config import fresh_config, load, num
from wtf.json_input import loads
from wtf.resources import preset_names, preset_text
from wtf.simulation.geography import resolve_map, validate_map

ROOT = Path(__file__).resolve().parents[1]


class BoundaryValidationTests(unittest.TestCase):
    def test_well_formed_json_keeps_types_values_and_order(self):
        text = '{"z": [1, 1.0, -0.0, true, null], "a": {"x": 1e-300}}'
        expected, actual = json.loads(text), loads(text)
        self.assertEqual(actual, expected)
        self.assertEqual(list(actual), list(expected))
        self.assertEqual(
            [type(x) for x in actual["z"]], [type(x) for x in expected["z"]]
        )

    def test_ambiguous_and_nonfinite_json_has_source_context(self):
        for text in (
            '{"x": 1, "x": 2}',
            '{"nested": {"x": 1, "x": 2}}',
            '{"x": NaN}',
            '{"x": Infinity}',
            '{"x": -Infinity}',
            '{"x": 1e400}',
            '{"x": -1e400}',
            "{broken",
        ):
            with (
                self.subTest(text=text),
                self.assertRaisesRegex(ValueError, "input.json:"),
            ):
                loads(text, "input.json")

    def test_same_key_in_distinct_objects_is_valid(self):
        self.assertEqual(loads('[{"x": 1}, {"x": 2}]'), [{"x": 1}, {"x": 2}])

    def test_non_object_fresh_configuration_has_clear_error(self):
        for value in (None, [], "config", 7, True):
            with (
                self.subTest(value=value),
                self.assertRaisesRegex(ValueError, "config:"),
            ):
                fresh_config(value)

    def test_deep_payload_reports_error_and_cli_continues(self):
        # JSON decoding can accept a depth that Python deepcopy cannot traverse.
        text = '{"unexpected":' + "[" * 600 + "0" + "]" * 600 + "}"
        with self.assertRaises(ValueError):
            fresh_config(loads(text, "deep.json"))
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / "deep.json"
            path.write_text(text, encoding="utf-8")
            result = subprocess.run(
                [sys.executable, "-m", "wtf", "validate", str(path), "ppo", "--json"],
                cwd=temporary,
                env={
                    **os.environ,
                    "PYTHONPATH": str(ROOT),
                    "PYTHONDONTWRITEBYTECODE": "1",
                },
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertEqual(result.returncode, 2, result.stderr)
            reports = json.loads(result.stdout)
            self.assertEqual([r["valid"] for r in reports], [False, True])
            self.assertTrue(reports[0]["error"])
            self.assertNotIn("Traceback", result.stderr)
            self.assertEqual(list(Path(temporary).iterdir()), [path])

    def test_extreme_integer_reports_field_instead_of_overflow(self):
        with self.assertRaisesRegex(ValueError, "species.fish.health:"):
            num(10**400, "species.fish.health")

    def test_resource_count_type_is_checked_before_using_as_bound(self):
        for bad in (None, [], {}, "four", True):
            config = json.loads(preset_text("ppo"))
            config["resources"]["patch_count"] = bad
            with (
                self.subTest(bad=bad),
                self.assertRaisesRegex(ValueError, "resources.patch_count:"),
            ):
                fresh_config(config)

    def test_all_presets_keep_resolved_values_and_input_ownership(self):
        for name in preset_names():
            with self.subTest(name=name):
                raw = json.loads(preset_text(name))
                before = copy.deepcopy(raw)
                self.assertEqual(load(name), fresh_config(raw))
                self.assertEqual(raw, before)

    def test_file_and_external_map_use_strict_decoder(self):
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / "map.json"
            path.write_text('{"map_version": 1, "map_version": 2}', encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "duplicate object key"):
                load(path)
            with self.assertRaisesRegex(ValueError, "duplicate object key"):
                resolve_map({"map_file": str(path)})

    def test_inline_map_extreme_integer_is_validation_error(self):
        definition = {
            "map_version": 1,
            "name": "small",
            "width": 3,
            "height": 3,
            "rows": ["...", "...", "..."],
            "legend": {".": {"elevation": 10**400}},
        }
        with self.assertRaisesRegex(ValueError, "terrain:"):
            validate_map(definition, 3, 3)

    def test_cli_reports_all_inputs_without_artifacts(self):
        with tempfile.TemporaryDirectory() as temporary:
            env = {
                **os.environ,
                "PYTHONPATH": str(ROOT),
                "PYTHONDONTWRITEBYTECODE": "1",
            }
            result = subprocess.run(
                [
                    sys.executable,
                    "-m",
                    "wtf",
                    "validate",
                    "ppo",
                    "missing-config",
                    "--json",
                ],
                cwd=temporary,
                env=env,
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertEqual(result.returncode, 2, result.stderr)
            reports = json.loads(result.stdout)
            self.assertEqual([r["valid"] for r in reports], [True, False])
            self.assertIn("Unknown bundled preset", reports[1]["error"])
            self.assertFalse(list(Path(temporary).iterdir()))
            self.assertNotIn("Traceback", result.stderr)

    def test_cli_is_lazy_and_does_not_import_execution_or_viewer(self):
        result = subprocess.run(
            [
                sys.executable,
                "-c",
                "import sys; from wtf.commands import main; "
                "sys.argv=['wtf','validate','ppo']; main(); "
                "assert not {'wtf.experiment.runner','wtf.simulation.world',"
                "'wtf.server','wtf.native._engine','wtf.learning.cuda_training'} "
                "& sys.modules.keys()",
            ],
            cwd=ROOT,
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn("VALID ppo", result.stdout)

    def test_cli_all_presets_and_argument_errors(self):
        result = subprocess.run(
            [sys.executable, "-m", "wtf", "validate", "--all-presets", "--json"],
            cwd=ROOT,
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(result.returncode, 0, result.stderr)
        reports = json.loads(result.stdout)
        self.assertEqual(len(reports), len(preset_names()))
        self.assertTrue(all(r["valid"] for r in reports))
        result = subprocess.run(
            [sys.executable, "-m", "wtf", "validate"],
            cwd=ROOT,
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(result.returncode, 2)
        self.assertIn("provide an environment", result.stderr)
