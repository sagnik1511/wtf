"""Visible peer summaries preserve independent brains and legacy sensing."""

# Tests inspect exact state/weight ownership and the optional native boundary.
# pylint: disable=missing-function-docstring,protected-access,c-extension-no-member
import copy
import unittest

from tests.native_core_support import NATIVE_KINDS, _engine, encoded
from tests.test_observation_v8 import configuration
from wtf.config import validate
from wtf.experiment.runner import Experiment
from wtf.experiment.native import NativeExperiment
from wtf.inspection.explainability import feature_names, prepare_model
from wtf.learning.brains import model_signature, model_snapshot, load_model_weights
from wtf.simulation.association import GROUP_NAMES, group_contract
from wtf.simulation.compact_observations import compact_layout


class AssociationTests(unittest.TestCase):
    """Optional local geometry is exact-species, current and personally visible."""

    def test_validation_rejects_malformed_and_unsupported_contracts(self):
        for value in (
            None,
            False,
            [],
            {"radius": True},
            {"radius": 0},
            {"max_neighbors": 33},
            {"unknown": 1},
        ):
            config = configuration()
            next(iter(config["brains"].values()))["group_observation"] = value
            with self.subTest(value=value), self.assertRaises(ValueError):
                validate(config)
        with self.assertRaises(ValueError):
            group_contract({"observation_version": 6, "group_observation": {}})
        with self.assertRaises(ValueError):
            group_contract(
                {"observation_version": 8, "gep_scene": {}, "group_observation": {}}
            )

    def test_known_values_and_visibility_without_hidden_or_foreign_peers(self):
        config = configuration()
        for brain in config["brains"].values():
            brain["group_observation"] = {"radius": 4, "max_neighbors": 2}
        world = Experiment(validate(config)).world
        peers = [a for a in world.animals.values() if a.species == "forager"]
        observer, neighbor = peers
        observer.x, observer.y, observer.heading = 8, 5, 1
        neighbor.x, neighbor.y, neighbor.heading = 10, 5, 2
        foreign = next(a for a in world.animals.values() if a.species != "forager")
        foreign.x, foreign.y = 9, 5
        world.animals = {a.id: a for a in (observer, neighbor, foreign)}
        world.obstacles.clear()
        template = world.config["brains"][
            world.config["species"][observer.species]["brain"]
        ]
        start = compact_layout(template).names.index(GROUP_NAMES[0])
        values = world.observe(observer)[start : start + 8]
        self.assertEqual(values, (0.5, 0.5, 0.0, 0.0, 1.0, 0.5, 0.0, 1.0))
        # Current state edits are reflected without a stale animal-observation cache.
        neighbor.x = 7
        self.assertEqual(world.observe(observer)[start : start + 8], (0.0,) * 8)
        neighbor.x = 10
        world.obstacles.add((9, 5))
        self.assertEqual(world.observe(observer)[start : start + 8], (0.0,) * 8)

    def test_contract_adds_only_eight_physical_inputs_and_preserves_rng(self):
        base = configuration()
        with_groups = copy.deepcopy(base)
        for brain in with_groups["brains"].values():
            brain["group_observation"] = {}
        before, after = Experiment(base), Experiment(validate(with_groups))
        self.assertEqual(before.world.rng.getstate(), after.world.rng.getstate())
        for name, template in before.config["brains"].items():
            layout = compact_layout(template)
            extended = compact_layout(after.config["brains"][name])
            self.assertEqual(extended.width, layout.width + 8)
            self.assertEqual(extended.physical_width, layout.physical_width + 8)
            self.assertEqual(
                extended.names[extended.physical_width - 8 : extended.physical_width],
                GROUP_NAMES,
            )
        identity = next(iter(after.brains))
        with self.assertRaises(ValueError):
            load_model_weights(
                after.brains[identity], model_snapshot(before.brains[identity])
            )
        for identity, brain in after.brains.items():
            self.assertEqual(
                len(feature_names(model_signature(brain.config, brain.actions))),
                len(after.observations[identity]),
            )
            prepare_model(model_snapshot(brain))
        restored = Experiment.restore(after.checkpoint())
        self.assertEqual(encoded(after.checkpoint()), encoded(restored.checkpoint()))
        after.step()
        restored.step()
        self.assertEqual(encoded(after.checkpoint()), encoded(restored.checkpoint()))
        # Model and optimizer ownership is never pooled by the new observation block.
        brains = list(after.brains.values())
        self.assertEqual(len({id(b) for b in brains}), len(brains))

    def test_opt_out_remains_exact_after_observing_with_other_layout(self):
        config = configuration()
        before = Experiment(config)
        other = copy.deepcopy(config)
        for brain in other["brains"].values():
            brain["group_observation"] = {}
        Experiment(validate(other)).step()
        after = Experiment(config)
        for _ in range(8):
            self.assertEqual(encoded(before.checkpoint()), encoded(after.checkpoint()))
            before.step()
            after.step()


@unittest.skipUnless(
    _engine is not None and getattr(_engine, "lifecycle_version", 0) >= 18,
    "Build native group sensing capability 18",
)
class NativeAssociationTests(unittest.TestCase):
    """Both owners keep model, optimizer, RNG and restore parity across policies."""

    def test_nonzero_group_geometry_matches_native_after_explicit_state_edits(self):
        config = configuration()
        for brain in config["brains"].values():
            brain["group_observation"] = {"radius": 6, "max_neighbors": 3}
        reference = Experiment(validate(config))
        peers = [a for a in reference.world.animals.values() if a.species == "forager"]
        for index, animal in enumerate(peers):
            animal.x, animal.y, animal.heading = 8 + 2 * index, 5, 1
        reference.world.obstacles.clear()
        reference.observations = reference.world.observe_all()
        native = NativeExperiment.from_experiment(reference)
        self.assertEqual(
            {str(i): list(v) for i, v in reference.observations.items()},
            _engine.observations(native._handle),
        )
        template = reference.brains[peers[0].id].config
        offset = compact_layout(template).names.index("Group present")
        self.assertEqual(reference.observations[peers[0].id][offset], 1)

    def test_all_neural_families_and_checkpoint_restore(self):
        for kind in NATIVE_KINDS:
            with self.subTest(kind=kind):
                config = configuration(kind)
                for brain in config["brains"].values():
                    brain["group_observation"] = {"radius": 6, "max_neighbors": 3}
                config = validate(config)
                reference, native = Experiment(config), NativeExperiment(config)
                for step in range(8):
                    self.assertEqual(
                        encoded(reference.checkpoint()),
                        encoded(native.checkpoint()),
                        (kind, step),
                    )
                    self.assertEqual(
                        {str(i): list(v) for i, v in reference.observations.items()},
                        _engine.observations(native._handle),
                    )
                    reference.step()
                    native.run(1)
                    if step == 3:
                        reference = Experiment.restore(reference.checkpoint())
                        native = NativeExperiment.restore(native.checkpoint())
                self.assertEqual(
                    encoded(reference.checkpoint()), encoded(native.checkpoint()), kind
                )
