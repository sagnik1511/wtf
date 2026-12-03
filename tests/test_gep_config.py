"""Strict public configuration for the non-neural General Experience Policy."""

import copy
import unittest

from wtf.config import load, validate
from wtf.simulation.social import consequence_defaults


class GEPConfigurationTests(unittest.TestCase):
    """Keep GEP independent of neural defaults and reject inert settings."""

    def setUp(self):
        self.config = load("gep")
        self.name = next(iter(self.config["brains"]))

    def test_preset_uses_independent_non_neural_templates(self):
        """Every species receives a valid GEP template and no neural head."""
        self.assertEqual(len(self.config["species"]), 4)
        for template in self.config["brains"].values():
            self.assertEqual(template["type"], "gep")
            self.assertFalse(template["consequence_observation"])
            self.assertNotIn("network", template)
            self.assertNotIn("late_consequence", template)
        self.assertNotIn("consequence_learning", self.config)
        validate(self.config)

    def test_fresh_defaults_do_not_add_neural_consequence_adapters(self):
        """General case experience replaces the neural consequence route for GEP."""
        config = copy.deepcopy(self.config)
        for template in config["brains"].values():
            template.pop("consequence_observation")
        consequence_defaults(config)
        for template in config["brains"].values():
            self.assertIs(template["consequence_observation"], False)
            self.assertNotIn("late_consequence", template)
        self.assertNotIn("consequence_learning", config)
        validate(config)

    def test_matching_and_memory_reject_invalid_controls(self):
        """Malformed capacities, scales and weights fail before execution."""
        for key, value in (
            ("capacity", 0),
            ("shared_capacity", True),
            ("neighbors", 0),
            ("metric", "random"),
            ("bandwidth", 0),
            ("recency_half_life", float("nan")),
            ("merge_distance", -1),
            ("return_horizon", 129),
            ("diagnostics_matches", 6),
            ("group_weights", {"unknown": 1}),
            ("personal_weight", float("inf")),
        ):
            config = copy.deepcopy(self.config)
            config["brains"][self.name]["gep"][key] = value
            with self.subTest(key=key), self.assertRaises(ValueError):
                validate(config)

    def test_zero_sources_and_zero_feature_weights_are_rejected(self):
        """An action score needs at least one source and matching dimension."""
        config = copy.deepcopy(self.config)
        config["brains"][self.name]["gep"].update(personal_weight=0, species_weight=0)
        with self.assertRaises(ValueError):
            validate(config)
        config = copy.deepcopy(self.config)
        config["brains"][self.name]["gep"]["group_weights"] = dict.fromkeys(
            ("internal", "food", "threat", "mating", "geography", "scent", "neighbors"),
            0,
        )
        with self.assertRaises(ValueError):
            validate(config)

    def test_neural_and_unconsumed_inputs_are_rejected(self):
        """Do not accept configuration that appears to enable unused mechanisms."""
        for key, value in (
            ("network", {"type": "mlp", "hidden_layers": [16]}),
            ("late_consequence", {}),
            ("consequence_observation", True),
            ("social_observation", {}),
            ("movement_history_steps", 1),
            ("observation_version", 6),
        ):
            config = copy.deepcopy(self.config)
            config["brains"][self.name][key] = value
            with self.subTest(key=key), self.assertRaises(ValueError):
                validate(config)

    def test_scene_contract_rejects_hidden_species_and_unstable_width(self):
        """Species order and width controls are explicit parts of a scene model."""
        for key, value in (
            ("species", ["fish"]),
            ("species", ["missing", "grazer", "forager", "bird"]),
            ("distance_bands", 0),
            ("distance_bands", 5),
            ("movement_directions", 6),
            ("abundance_scale", 0),
        ):
            config = copy.deepcopy(self.config)
            config["brains"][self.name]["gep_scene"][key] = value
            with self.subTest(key=key), self.assertRaises(ValueError):
                validate(config)
        config = copy.deepcopy(self.config)
        config["brains"][self.name]["observation_top_k"] = 3
        with self.assertRaisesRegex(ValueError, "all visible"):
            validate(config)

    def test_no_fictitious_learning_rate_multiplier(self):
        """Prototype averages have no neural learning-rate field to scale."""
        config = copy.deepcopy(self.config)
        species = next(iter(config["species"].values()))
        species["learning_rate_multiplier"] = 2
        with self.assertRaisesRegex(ValueError, "no neural learning rate"):
            validate(config)


if __name__ == "__main__":
    unittest.main()
