"""Retired experimental rewards cannot silently alter resumed simulations."""

# Tests inspect recovery contracts and optional compiled boundaries deliberately.
# pylint: disable=missing-class-docstring,missing-function-docstring,protected-access,c-extension-no-member
import copy
import unittest
from unittest.mock import Mock, patch

from tests.native_core_support import _engine, encoded
from tests.test_mate_seeking import ready_world, step
from tests.test_simulation import config
from wtf.config import validate
from wtf.experiment.native import _engine_module
from wtf.simulation.world import World
from wtf.storage.replay_codec import decode_chunk, encode_chunk


class RetiredFeedbackTests(unittest.TestCase):
    def test_obsolete_settings_reject_even_explicit_old_control_values(self):
        for key, value in (
            ("pursuit", {"enabled": True}),
            ("pursuit", {"enabled": False}),
            ("mate_progress_scope", "cycle"),
            ("mate_progress_scope", "lifetime"),
        ):
            with self.subTest(key=key, value=value):
                c = config()
                target = c["species"]["predator"]
                if key == "mate_progress_scope":
                    target = target.setdefault("reproduction", {})
                target[key] = value
                with self.assertRaisesRegex(ValueError, "were removed"):
                    validate(c)
                with self.assertRaisesRegex(ValueError, "were removed"):
                    World(c, 100)

    def test_orphan_retired_ledgers_reject_python_and_native_restore(self):
        state = ready_world().checkpoint()
        for field, value in (
            ("pursuit_progress", {}),
            ("pursuit_progress", {"0": [1, 2.0, 0.5]}),
            ("mate_progress", {"0": [1, 2.0, 0.5, 10]}),
        ):
            with self.subTest(field=field, value=value):
                broken = copy.deepcopy(state)
                broken[field] = value
                with self.assertRaisesRegex(ValueError, "earlier implementation"):
                    World.restore(broken)
                if _engine is not None:
                    with self.assertRaisesRegex(
                        (ValueError, RuntimeError), "earlier implementation"
                    ):
                        _engine.world_step(broken, {0: "rest", 1: "rest"})

    @unittest.skipUnless(_engine is not None, "Build native engine")
    def test_native_rejects_retired_config_without_python_validation(self):
        for key, value in (
            ("pursuit", {"enabled": True}),
            ("mate_progress_scope", "cycle"),
        ):
            state = ready_world().checkpoint()
            target = state["config"]["species"]["prey"]
            if key == "mate_progress_scope":
                target = target["reproduction"]
            target[key] = value
            with (
                self.subTest(key=key),
                self.assertRaisesRegex(
                    (ValueError, RuntimeError), "earlier implementation"
                ),
            ):
                _engine.world_step(state, {0: "rest", 1: "rest"})

    @unittest.skipUnless(_engine is not None, "Build native engine")
    def test_lifetime_progress_and_recovery_remain_exact(self):
        world = ready_world()
        for action in ("move_forward", "move_backward", "move_forward", "rest") * 4:
            before = world.checkpoint()
            result = step(world, action)
            actual = _engine.world_step(before, {0: action, 1: "rest"})
            self.assertEqual(encoded(world.checkpoint()), encoded(actual["world"]))
            self.assertEqual(
                encoded([vars(e) for e in result.events]), encoded(actual["events"])
            )
            self.assertNotIn("pursuit_progress", world.checkpoint())
            self.assertTrue(all(len(row) == 3 for row in world._mate_progress.values()))
            world = World.restore(world.checkpoint())

    def test_stale_native_engine_requires_rebuild(self):
        engine = Mock(lifecycle_version=6)
        with patch(
            "wtf.experiment.native.importlib.import_module", return_value=engine
        ):
            with self.assertRaisesRegex(RuntimeError, "outdated; rebuild"):
                _engine_module()

    def test_old_pursuit_events_remain_losslessly_readable(self):
        frame = ready_world().snapshot()
        frame["events"] = [
            {
                "kind": "pursuit_progress",
                "actor": 0,
                "target": 1,
                "amount": 0.125,
                "cause": "hungry_approach",
                "mate": -1,
                "position": None,
            }
        ]
        self.assertEqual(encoded([frame]), encoded(decode_chunk(encode_chunk([frame]))))
