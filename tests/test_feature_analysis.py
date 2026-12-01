"""New pipeline evidence stays read-only, sampled and explicit about missing data."""

# Fixtures inspect derived evidence without constructing a learner.
# pylint: disable=missing-class-docstring,missing-function-docstring

import copy
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from tests import test_analysis
from tests.test_analysis import animal, frame
from tests.test_simulation import config
from tests.test_aging import aging_world
from wtf.config import load
from wtf.inspection.analyze import analyze_run, analyze_recording
from wtf.inspection.explainability import feature_names
from wtf.inspection.experiment_checks import (
    compact_episodes,
    aggregate_episodes,
    champion_progression,
)
from wtf.simulation.world import World


def diagnostic(case, species="prey", **overrides):
    """Build a complete saved-input/output sample with its real versioned layout."""
    template = case["brains"][case["species"][species]["brain"]]
    actions = case["species"][species]["allowed_actions"]
    result = {
        "features": [0.0] * len(feature_names(template)),
        "action_probabilities": {a: 1 / len(actions) for a in actions},
        "updates": 0,
        "rollout_updates": 0,
    }
    result.update(overrides)
    return result


class FeatureAnalysisTests(unittest.TestCase):
    def test_v8_threat_conditions_apply_independently_of_diet(self):
        case = load("coastal_watershed")
        for species in case["species"]:
            with self.subTest(species=species):
                sample = diagnostic(case, species)
                template = case["brains"][case["species"][species]["brain"]]
                names = feature_names(template)
                sample["features"][names.index("Threat 1 present")] = 1
                body = animal(0, species)
                report = analyze_run(
                    case, [frame(0, [body], diagnostics={"0": sample})], seed=100
                )
                conditions = report["species"][species]["feature_checks"][
                    "prediction_conditions"
                ]
                self.assertEqual(conditions["visible_threat"]["samples"], 1)
                self.assertNotIn("visible_hunter", conditions)
                sample["features"][names.index("Threat 1 present")] = 0
                absent = analyze_run(
                    case, [frame(0, [body], diagnostics={"0": sample})], seed=100
                )
                self.assertNotIn(
                    "visible_threat",
                    absent["species"][species]["feature_checks"][
                        "prediction_conditions"
                    ],
                )

    def test_aging_checks_known_law_and_cause_without_interpolating_gaps(self):
        world = aging_world()
        frames = [world.snapshot()]
        for _ in range(11):
            world.step({i: "rest" for i in world.animals})
            frames.append(world.snapshot())
        result = analyze_run(world.config, frames, seed=100)["species"]["prey"][
            "feature_checks"
        ]
        self.assertEqual(result["aging"]["checked_animal_steps"], 11)
        self.assertEqual(result["aging"]["mismatched_animal_steps"], 0)
        self.assertEqual(result["aging"]["damage_by_cause"]["aging"], 40)
        self.assertEqual(
            result["lifecycle"]["deaths_by_cohort_and_cause"],
            {"founders": {"aging": 1}},
        )
        corrupted = copy.deepcopy(frames)
        corrupted[3]["events"][0]["amount"] += 1
        report = analyze_run(world.config, corrupted, seed=100)["species"]["prey"][
            "feature_checks"
        ]
        self.assertEqual(report["aging"]["mismatched_animal_steps"], 1)
        sparse = analyze_run(world.config, frames[::2], seed=100)["species"]["prey"][
            "feature_checks"
        ]
        self.assertEqual(sparse["aging"]["checked_animal_steps"], 0)
        unknown = analyze_run(world.config, frames)["species"]["prey"]["feature_checks"]
        self.assertEqual(unknown["aging"]["status"], "unavailable")
        self.assertIsNone(unknown["aging"]["senescent_fraction"])

    def test_zero_age_final_frame_child_is_a_generation_not_animal_time(self):
        parent = animal(0, "prey")
        child = animal(1, "prey", parent_id=0)
        report = analyze_run(config(), [frame(0, [parent]), frame(1, [parent, child])])
        lifecycle = report["species"]["prey"]["feature_checks"]["lifecycle"]
        self.assertEqual(lifecycle["maximum_body_generation"], 1)
        self.assertEqual(lifecycle["body_generation_animal_steps"], {"0": 1})

    def test_optional_v7_input_evidence_conditions_masks_and_xai(self):
        case = load("life_cycle")
        template = case["brains"][case["species"]["prey"]["brain"]]
        template["movement_history_steps"] = 3  # Explicit optional evidence fixture.
        names = feature_names(template)
        sample = diagnostic(case)
        sample["features"][names.index("Scent blended any strength")] = 0.7
        sample["features"][names.index("Scent blended any freshness")] = 0.5
        sample["features"][names.index("Predator track 1 freshness")] = 0.8
        sample["features"][names.index("Pair opportunity")] = 1
        sample["features"][names.index("Predator 1 present")] = 1
        sample["action_mask"] = {a: a != "eat" for a in sample["action_probabilities"]}
        sample["activations"] = {"layers": [[0.1, 0.3], [0.2]]}
        a = animal(0, "prey")
        a["energy"] = 10
        report = analyze_run(case, [frame(0, [a], diagnostics={"0": sample})], seed=100)
        checks = report["species"]["prey"]["feature_checks"]
        self.assertEqual(checks["sensed_inputs"]["valid_samples"], 1)
        self.assertEqual(
            checks["sensed_inputs"]["groups"]["scent"]["mean_peak_scent_strength"], 0.7
        )
        self.assertEqual(
            checks["sensed_inputs"]["groups"]["movement_history"][
                "positive_confidence_fraction"
            ],
            1,
        )
        self.assertIn("low_energy", checks["prediction_conditions"])
        self.assertIn("mate_opportunity", checks["prediction_conditions"])
        self.assertIn("visible_threat", checks["prediction_conditions"])
        self.assertEqual(checks["masks"]["violation_samples"], 1)
        self.assertEqual(checks["xai"]["maximum_recorded_hidden_layers"], 2)
        self.assertNotIn("features", json.dumps(checks["prediction_conditions"]))

    def test_legacy_and_soft_layouts_missing_invalid_and_stale_samples(self):
        for version in range(1, 8):
            case = config()
            template = case["brains"][case["species"]["prey"]["brain"]]
            template["observation_version"] = version
            template.pop("observation_actions", None)
            if version == 7:
                template["observation_actions"] = case["species"]["prey"][
                    "allowed_actions"
                ]
            good = diagnostic(case)
            a = animal(0, "prey")
            samples = [
                frame(0, [a], diagnostics={"0": good}),
                frame(1, [a], diagnostics={"0": dict(good, features=[float("nan")])}),
                frame(2, [a], diagnostics={"0": dict(good, tick=1)}),
                frame(3, [a], diagnostics={"0": {"updates": 0}}),
            ]
            checks = analyze_run(case, samples)["species"]["prey"]["feature_checks"][
                "sensed_inputs"
            ]
            with self.subTest(version=version):
                self.assertEqual(checks["valid_samples"], 1)
                self.assertEqual(checks["invalid_samples"], 1)
                self.assertEqual(checks["stale_samples_skipped"], 1)
                self.assertEqual(checks["feature_samples"], 2)

    def test_both_consequence_scopes_and_latest_update_metrics(self):
        case = load("life_cycle")
        template = case["brains"]["prey_ppo"]
        template.update(
            social_observation={"history_steps": 4, "max_neighbors": 8},
            consequence_observation=True,
            consequence_scope="both",
            auxiliary_consequence={},
            late_consequence={},
        )
        case["consequence_learning"] = {"enabled": True, "update_schedule": "episode"}
        names = feature_names(template)
        sample = diagnostic(case)
        for name in (
            "Collective walk confidence",
            "Species action eat confidence",
            "Consequence eat confidence",
        ):
            sample["features"][names.index(name)] = 0.5
        sample["late_consequence"] = {
            "adjustments": [0.1] * len(sample["action_probabilities"])
        }
        a = animal(0, "prey")
        reports = [
            frame(0, [a], diagnostics={"0": sample}),
            frame(
                1,
                [a],
                diagnostics={
                    "0": dict(
                        sample, updates=3, training_metrics={"auxiliary_loss": 0.2}
                    )
                },
            ),
            frame(
                2,
                [a],
                diagnostics={
                    "0": dict(
                        sample, updates=3, training_metrics={"auxiliary_loss": 0.2}
                    )
                },
            ),
        ]
        checks = analyze_run(case, reports)["species"]["prey"]["feature_checks"]
        self.assertEqual(checks["configured"]["consequence_publication"], "episode")
        for group in (
            "local_witnesses",
            "general_consequences",
            "context_consequences",
        ):
            self.assertEqual(
                checks["sensed_inputs"]["groups"][group][
                    "positive_confidence_fraction"
                ],
                1,
            )
        self.assertEqual(
            checks["training_metric_samples"]["auxiliary_loss"],
            {"samples": 1, "mean": 0.2},
        )
        self.assertEqual(checks["late_adapter"]["nonzero_fraction"], 1)

    def test_day_night_energy_and_reward_reconstruction_use_effective_costs(self):
        case = config()
        case["day_night"] = {"enabled": True, "cycle_steps": 8, "start_phase": 0}
        case["species"]["prey"]["circadian"] = {
            "night_living_cost_multiplier": 2,
            "night_movement_cost_multiplier": 3,
        }
        case["species"]["prey"]["rewards"]["per_energy_cost"] = -0.2
        world = World(case, 100)
        world.obstacles.clear()
        world.resources.clear()
        world.animals = {0: world.animals[0]}
        world.animals[0].x, world.animals[0].y = 4, 4
        frames = [world.snapshot()]
        expected_reward = 0
        for _ in range(8):
            expected_reward += world.step({0: "rest"}).rewards[0]
            frames.append(world.snapshot())
        report = analyze_run(case, frames)["species"]["prey"]
        self.assertAlmostEqual(
            report["reward_per_agent_step"] * report["agent_steps"], expected_reward
        )
        self.assertIn("night", report["feature_checks"]["light_phases"])
        self.assertIn("bright", report["feature_checks"]["light_phases"])

    def test_complete_summaries_and_summary_only_training_do_not_require_replays(self):
        case = config()
        summaries = [
            {
                "run": i,
                "seed": i,
                "tick": 10,
                "populations": {"prey": 1, "predator": 0},
                "births": {"prey": i},
                "deaths": {},
                "kills": {},
                "lifespans": [],
                "survivors": [{"id": 0, "species": "prey", "age": 10}],
            }
            for i in range(1, 5)
        ]
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "environment.json").write_text(json.dumps(case))
            (root / "summary.json").write_text(json.dumps(summaries))
            with patch(
                "wtf.inspection.analyze.load_chunk",
                side_effect=AssertionError("No replay allowed"),
            ):
                report = analyze_recording(root)
            self.assertEqual(report["runs"], [])
            self.assertEqual(report["experiment"]["completed_episodes"], 4)
            self.assertEqual(
                report["experiment"]["summary_only_episodes"], [1, 2, 3, 4]
            )
            self.assertEqual(
                analyze_recording(root, run=2)["experiment"]["completed_episodes"], 1
            )
            with self.assertRaises(FileNotFoundError):
                analyze_recording(root, run=5)

    def test_partial_recording_coverage_and_champion_metadata_are_separate(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory) / "example"
            test_analysis.AnalysisTests().save(
                root, [frame(0, [animal(0, "prey")])], run=2
            )
            summaries = [
                {
                    "run": i,
                    "seed": i,
                    "tick": 1,
                    "populations": {"prey": 1, "predator": 0},
                    "births": {},
                    "deaths": {},
                    "kills": {},
                }
                for i in (1, 2)
            ]
            (root / "summary.json").write_text(json.dumps(summaries))
            (root / "champions").mkdir()
            (root / "champions/run_0002.json").write_text(
                json.dumps(
                    {
                        "entries": [
                            {
                                "species": "prey",
                                "sex": "female",
                                "criterion": "lifespan",
                                "improved": True,
                                "model_generation": 9,
                                "source": {"run": 2, "body_generation": 0},
                            }
                        ]
                    }
                )
            )
            report = analyze_recording(root)
            self.assertEqual(report["experiment"]["summary_only_episodes"], [1])
            champion = report["experiment"]["champion_pools"][0]
            self.assertEqual(champion["latest_best"]["model_generation"], 9)
            self.assertEqual(champion["latest_best"]["body_generation"], 0)
            self.assertIsNone(
                report["experiment"]["overall"]["species"]["prey"][
                    "births_per_1000_animal_steps"
                ]
            )

    def test_arbitrary_species_and_missing_probabilities_are_not_zeroed(self):
        case = config()
        case["species"]["antelope"] = case["species"].pop("prey")
        a = animal(0, "antelope")
        report = analyze_run(case, [frame(0, [a], diagnostics={"0": {"updates": 0}})])
        checks = report["species"]["antelope"]["feature_checks"]
        self.assertEqual(checks["prediction_conditions"], {})
        self.assertIsNone(checks["masks"]["mean_invalid_probability"])
        del a["generation"]
        result = analyze_run(case, [frame(0, [a])])
        self.assertIsNone(
            result["species"]["antelope"]["feature_checks"]["lifecycle"][
                "maximum_body_generation"
            ]
        )

    def test_visible_conspecific_hunters_are_not_labelled_as_threats(self):
        case = load("life_cycle")
        template = case["brains"]["predator_ppo"]
        names = feature_names(template)
        sample = diagnostic(case, "predator")
        sample["features"][names.index("Predator 1 present")] = 1
        report = analyze_run(
            case, [frame(0, [animal(0, "predator")], diagnostics={"0": sample})]
        )
        conditions = report["species"]["predator"]["feature_checks"][
            "prediction_conditions"
        ]
        self.assertIn("visible_hunter", conditions)
        self.assertNotIn("visible_threat", conditions)

    def test_malformed_policy_distribution_is_reported_not_averaged(self):
        case = config()
        sample = diagnostic(case)
        sample["action_probabilities"] = {"rest": 2.0}
        report = analyze_run(
            case, [frame(0, [animal(0, "prey")], diagnostics={"0": sample})]
        )
        checks = report["species"]["prey"]["feature_checks"]
        self.assertEqual(checks["policy_validation"]["invalid_samples"], 1)
        self.assertEqual(checks["prediction_conditions"], {})

    def test_disk_footprint_is_optional_and_separate_from_semantic_analysis(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory) / "example"
            test_analysis.AnalysisTests().save(root, [frame(0, [animal(0, "prey")])])
            semantic = analyze_recording(root)
            self.assertIsNone(semantic["experiment"]["artifact_sizes"])
            with_sizes = analyze_recording(root, include_artifacts=True)
            self.assertGreater(
                with_sizes["experiment"]["artifact_sizes"]["playback"]["file_bytes"], 0
            )
            (root / "analysis.json").write_text("local analysis output")
            self.assertEqual(
                with_sizes, analyze_recording(root, include_artifacts=True)
            )
            (root / "other-local-file").write_text("storage-only difference")
            self.assertEqual(semantic, analyze_recording(root))

    def test_missing_legacy_outcomes_are_not_recorded_zeros(self):
        case = config()
        record = {"run": 1, "seed": 1, "tick": 5, "lifespans": [], "survivors": []}
        missing = aggregate_episodes(case, compact_episodes(case, [record]))
        for field in (
            "mean_final_population",
            "extinction_episodes",
            "births",
            "mean_births",
            "episodes_with_births",
            "births_per_1000_animal_steps",
            "kills",
        ):
            self.assertIsNone(missing["species"]["prey"][field])
        self.assertIsNone(missing["deaths_by_cause"])
        present = dict(
            record, births={}, kills={}, deaths={}, populations={"predator": 0}
        )
        known = aggregate_episodes(case, compact_episodes(case, [present]))
        self.assertEqual(known["species"]["prey"]["births"], 0)
        self.assertEqual(known["species"]["prey"]["kills"], 0)
        self.assertEqual(known["species"]["predator"]["extinction_episodes"], 1)
        self.assertIsNone(known["species"]["prey"]["mean_final_population"])
        self.assertEqual(known["deaths_by_cause"], {})
        mixed = aggregate_episodes(case, compact_episodes(case, [record, present]))
        self.assertIsNone(mixed["species"]["prey"]["births"])

    def test_missing_summary_file_does_not_mean_zero_completed_episodes(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory) / "example"
            test_analysis.AnalysisTests().save(root, [frame(0, [animal(0, "prey")])])
            context = analyze_recording(root)["experiment"]
            self.assertFalse(context["summary_available"])
            self.assertIsNone(context["completed_episodes"])
            self.assertIsNone(context["overall"]["species"]["prey"]["births"])

    def test_deterministic_onset_is_not_labelled_a_random_lifespan_advantage(self):
        case = load("life_cycle")
        a = animal(0, "prey")
        for deviation in (0, 0.001):
            case["species"]["prey"]["aging"]["onset_deviation_pct"] = deviation
            report = analyze_run(case, [frame(0, [a])], seed=100)
            self.assertFalse(
                report["species"]["prey"]["feature_checks"]["aging"][
                    "lifespan_selection_confounded_by_random_onset"
                ]
            )

    def test_summary_only_mode_uses_captured_execution_metadata(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "environment.json").write_text(json.dumps(config()))
            (root / "summary.json").write_text(
                json.dumps([{"run": 1, "seed": 1, "tick": 1}])
            )
            (root / "manifest.json").write_text(json.dumps({"mode": "train"}))
            self.assertEqual(analyze_recording(root)["mode"], "train")

    def test_champion_indexes_sort_numerically_beyond_four_digit_runs(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "champions").mkdir()
            for run in (9999, 10000):
                (root / f"champions/run_{run:04d}.json").write_text(
                    json.dumps(
                        {
                            "entries": [
                                {
                                    "species": "prey",
                                    "sex": "female",
                                    "criterion": "lifespan",
                                    "improved": True,
                                    "source": {"run": run},
                                }
                            ]
                        }
                    )
                )
            pool = champion_progression(root, {9999, 10000})[0]
            self.assertEqual(pool["last_improvement_run"], 10000)
            self.assertEqual(pool["latest_best"]["run"], 10000)

    def test_summary_rates_pool_exposure_not_episode_percentages(self):
        case = config()
        records = [
            {
                "run": i,
                "seed": i,
                "tick": age,
                "populations": {"prey": 1},
                "births": {"prey": 1},
                "lifespans": [],
                "survivors": [{"id": 0, "species": "prey", "age": age}],
            }
            for i, age in ((1, 10), (2, 100))
        ]
        report = aggregate_episodes(case, compact_episodes(case, records))
        self.assertAlmostEqual(
            report["species"]["prey"]["births_per_1000_animal_steps"], 2000 / 110
        )
