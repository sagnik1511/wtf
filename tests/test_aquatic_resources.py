"""Separate wet-patch budgets preserve legacy absence and exact continuation."""

# Optional native extension probe methods have no Python-source definitions.
# pylint: disable=c-extension-no-member

import copy
import unittest

from tests.native_core_support import _engine, encoded
from tests.test_habitats import habitat_config
from wtf.config import validate
from wtf.learning.contextual_ppo import central_contexts
from wtf.simulation.world import World


def resource_config():
    """Use a small independent budget on the existing mixed-habitat geography."""
    config = habitat_config()
    config["aquatic_resources"] = {
        "capacity_per_patch": 7,
        "initial_quantity_per_patch": 2,
        "growth_per_step": 0.75,
    }
    return config


class AquaticResourceTests(unittest.TestCase):
    """Exercise actual water classification, including restore and critic input."""

    def test_validation_rejects_invalid_or_partial_settings(self):
        """Both validators must reject impossible budgets and unknown glyphs."""
        for key, value in (
            ("capacity_per_patch", 0),
            ("initial_quantity_per_patch", 8),
            ("growth_per_step", -1),
            ("appearance", "fish"),
        ):
            config = resource_config()
            config["aquatic_resources"][key] = value
            with self.subTest(key=key), self.assertRaises(ValueError):
                validate(config)
        config = resource_config()
        del config["aquatic_resources"]["growth_per_step"]
        with self.assertRaises(ValueError):
            validate(config)

    def test_initialization_growth_caps_and_detached_snapshot(self):
        """Only water receives the new budget; no static data enters delta frames."""
        config = resource_config()
        validate(config)
        world = World(config, 100)
        world.animals.clear()
        wet = [p for p in world.resources if world.geography.depth(p)]
        dry = [p for p in world.resources if not world.geography.depth(p)]
        self.assertEqual(len(wet), config["resources"]["aquatic_patch_count"])
        self.assertTrue(all(world.resources[p].quantity == 2 for p in wet))
        self.assertTrue(all(world.resources[p].quantity == 12 for p in dry))
        snapshot = world.snapshot()
        snapshot["aquatic_resources"]["growth_per_step"] = 99
        self.assertEqual(world.config["aquatic_resources"]["growth_per_step"], 0.75)
        self.assertNotIn("aquatic_resources", world.snapshot(include_static=False))
        for _ in range(10):
            world.step({})
        self.assertTrue(all(world.resources[p].quantity == 7 for p in wet))
        self.assertTrue(all(12 < world.resources[p].quantity < 20 for p in dry))
        restored = World.restore(world.checkpoint())
        world.step({})
        restored.step({})
        self.assertEqual(encoded(world.checkpoint()), encoded(restored.checkpoint()))

    def test_legacy_absence_is_shared_and_matching_settings_keep_resources_exact(self):
        """Adding equal budgets consumes no RNG and does not alter physical state."""
        config = resource_config()
        config.pop("aquatic_resources")
        legacy = World(config, 100)
        configured = copy.deepcopy(config)
        configured["aquatic_resources"] = {
            k: config["resources"][k]
            for k in (
                "capacity_per_patch",
                "initial_quantity_per_patch",
                "growth_per_step",
            )
        }
        current = World(configured, 100)
        self.assertNotIn("aquatic_resources", legacy.snapshot())
        for world in (legacy, current):
            world.animals.clear()
        for _ in range(3):
            legacy.step({})
            current.step({})
            self.assertEqual(
                encoded(legacy.snapshot(False)), encoded(current.snapshot(False))
            )

    def test_critic_normalizes_by_mixed_total_capacity(self):
        """MAPPO food context remains bounded when wet capacity differs."""
        config = resource_config()
        world = World(config, 100)
        for p, resource in world.resources.items():
            resource.quantity = 7 if world.geography.depth(p) else 20
        for context in central_contexts(world).values():
            self.assertEqual(context[1], 1)


@unittest.skipUnless(
    _engine is not None and getattr(_engine, "lifecycle_version", 0) >= 13,
    "Rebuild native engine for aquatic resource budgets",
)
class NativeAquaticResourceTests(unittest.TestCase):
    """Independent C++ genesis and growth must preserve exact Python values."""

    def test_genesis_and_multistep_restore_match_python(self):
        """Compare integer/float kinds as well as values through capped growth."""
        config = resource_config()
        for seed in (100, 101):
            with self.subTest(seed=seed):
                world = World(config, seed)
                self.assertEqual(
                    encoded(world.checkpoint()),
                    encoded(_engine.world_create(config, seed)),
                )
                expected_contexts = {
                    name: list(values)
                    for name, values in central_contexts(world).items()
                }
                self.assertEqual(
                    expected_contexts, _engine.world_contexts(world.checkpoint())
                )
                world.animals.clear()
                native = world.checkpoint()
                for _ in range(12):
                    world.step({})
                    native = _engine.world_step(native, {}, False)["world"]
                    self.assertEqual(encoded(world.checkpoint()), encoded(native))
