"""Strong lineage requires individual food evidence and productive children."""

# Threshold key lists are an independent validation oracle, not shared implementation.
# pylint: disable=duplicate-code
# These scenarios inspect persisted ownership and preserve explicit legacy fixtures.
# pylint: disable=missing-class-docstring,missing-function-docstring,protected-access
import copy
import json
import tempfile
from pathlib import Path
import unittest

from tests.native_core_support import _engine, encoded, NATIVE_KINDS
from tests.test_lineage_champions import body
from tests.test_simulation import config
from tests.test_reproductive_drive import configuration, force_reproduction
from wtf.storage.library import export_champions, load_initial_models
from wtf.config import fresh_config, validate
from wtf.experiment.lineage import LineageBook, lineage_policy
from wtf.experiment.native import NativeExperiment
from wtf.experiment.runner import Experiment


def settings():
    value = config()
    for spec in value["species"].values():
        spec["champion_selection"] = {
            "criterion": "lineage",
            "lineage_qualification": "self_sufficient",
            "lineage_min_age_steps": 3,
            "lineage_self_sufficiency": {"min_energy_gained": 10},
        }
        spec["reproduction"]["health_threshold"] = 1
    return value


def newborn(i, parents=(-1, -1), species="predator"):
    return body(i, species, age=0, kills=0, food=0, parents=parents)


def feed(animal, age=3):
    animal.age = age
    animal.energy_gained += 20
    animal.kills += 2 if animal.species == "predator" else 0


def archived_policy(source_policy, root):
    """Publish one independent policy fixture and return explicit-path requests."""
    source_config = settings()
    for spec in source_config["species"].values():
        if source_policy == "legacy":
            spec["champion_selection"]["lineage_qualification"] = "legacy"
        elif source_policy == "different_health":
            spec["reproduction"]["health_threshold"] = 2
        elif source_policy == "different_threshold":
            spec["champion_selection"]["lineage_self_sufficiency"][
                "min_energy_gained"
            ] = 11
    source = Experiment(source_config)
    for groups in source.champions.entries.values():
        for pool in groups.values():
            pool["lineage"]["lineage"]["qualified"] = True
    path = root / "champions/run_0001.json"
    export_champions(source, path)
    target_config = settings()
    for entry in json.loads(path.read_text())["entries"]:
        if entry["criterion"] == "lineage":
            target_config["species"][entry["species"]].setdefault("initial_brains", {})[
                entry["sex"]
            ] = {"path": str(path.with_suffix("") / entry["file"])}
    return target_config


class StrongLineageTests(unittest.TestCase):
    def test_fresh_hunter_defaults_and_explicit_modes(self):
        c = config()
        del c["species"]["predator"]["champion_selection"]
        value = fresh_config(c)
        self.assertEqual(
            value["species"]["predator"]["champion_selection"],
            {"criterion": "lineage", "lineage_qualification": "self_sufficient"},
        )
        self.assertNotIn("champion_selection", c["species"]["predator"])
        for mode in ("lifespan", "kills", "food", "health", "balanced"):
            c["species"]["predator"]["champion_selection"] = {"criterion": mode}
            self.assertEqual(
                fresh_config(c)["species"]["predator"]["champion_selection"],
                {"criterion": mode},
            )
        c["species"]["predator"]["champion_selection"] = {
            "criterion": "lineage",
            "lineage_qualification": "legacy",
        }
        self.assertEqual(lineage_policy(fresh_config(c), "predator")["version"], 1)

    def test_all_shipped_hunters_use_strong_lineage(self):
        root = Path(__file__).resolve().parents[1]
        for name in json.loads((root / "packaging_assets.json").read_text()):
            if name.startswith("environments/"):
                c = json.loads((root / name).read_text())
                for spec in c["species"].values():
                    if spec["diet"] == "prey":
                        self.assertEqual(
                            spec["champion_selection"]["criterion"], "lineage", name
                        )
                        self.assertEqual(
                            spec["champion_selection"]["lineage_qualification"],
                            "self_sufficient",
                            name,
                        )

    def test_starting_reserves_one_kill_and_unhealthy_food_do_not_prove(self):
        book = LineageBook(settings())
        a = newborn(0)
        book.observe([a])
        a.age = 1000
        book.observe([a])
        self.assertFalse(book.nodes["0"]["feeding"]["proven"])
        a.energy_gained = 100
        a.kills = 1
        book.observe([a])
        self.assertFalse(book.nodes["0"]["feeding"]["proven"])
        a.kills = 2
        a.health = 1
        book.observe([a])
        self.assertFalse(book.nodes["0"]["feeding"]["proven"])
        a.health = 30
        book.observe([a])
        self.assertTrue(book.nodes["0"]["feeding"]["proven"])
        self.assertFalse(book.rank(a)[1]["qualified"])

    def test_earned_energy_must_cover_realized_debits(self):
        book = LineageBook(settings())
        a = newborn(0)
        a.energy = 20
        book.observe([a])
        a.age, a.energy = 1, 0
        book.observe([a])
        a.age, a.energy, a.energy_gained, a.kills = 3, 1, 20, 2
        book.observe([a])
        self.assertEqual(book.nodes["0"]["feeding"]["spent"], 39)
        self.assertFalse(book.nodes["0"]["feeding"]["proven"])
        a.energy_gained, a.energy = 40, 21
        book.observe([a])
        self.assertTrue(book.nodes["0"]["feeding"]["proven"])

    def test_children_credit_both_parents_once_after_independent_proof(self):
        book = LineageBook(settings())
        parents = [newborn(0), newborn(1)]
        child = newborn(2, parents=(0, 1))
        book.observe(parents + [child])
        for a in parents:
            feed(a)
        child.age = 3
        book.observe(parents + [child])
        self.assertFalse(book.rank(parents[0])[1]["qualified"])
        feed(child)
        book.observe(parents + [child])
        for parent in parents:
            rank, info = book.rank(parent)
            self.assertEqual(rank[0], 1)
            self.assertTrue(info["qualified"])
            self.assertEqual(info["self_sufficient_offspring"], 1)
        before = book.checkpoint()
        book.observe(parents + [child])
        self.assertEqual(book.checkpoint(), before)
        child.health = 0
        book.observe([child])
        self.assertEqual(book.nodes["0"]["self_sufficient_offspring"], 1)
        clone = LineageBook(settings(), json.loads(json.dumps(book.checkpoint())))
        clone.observe(parents + [child])
        self.assertEqual(clone.checkpoint(), book.checkpoint())

    def test_resource_eaters_do_not_need_kills_and_depth_is_secondary(self):
        book = LineageBook(settings())
        parents = [newborn(0, species="prey"), newborn(1, species="prey")]
        child = newborn(2, parents=(0, 1), species="prey")
        book.observe(parents + [child])
        for a in parents + [child]:
            feed(a)
        book.observe(parents + [child])
        self.assertTrue(book.rank(parents[0])[1]["qualified"])
        book.nodes["2"]["generation"] = 999
        self.assertGreater(book.rank(parents[0])[0], book.rank(child)[0])
        book.nodes["0"]["generation"] = 999
        self.assertEqual(book.rank(parents[0])[0][2], 3)

    def test_legacy_ledger_is_not_invented_as_feeding_evidence(self):
        c = settings()
        c["species"]["predator"]["champion_selection"][
            "lineage_qualification"
        ] = "legacy"
        a = newborn(0)
        legacy = LineageBook(c)
        feed(a, age=100)
        legacy.observe([a])
        state = legacy.checkpoint()
        strong = LineageBook(settings(), state)
        strong.observe([a])
        self.assertTrue(strong.partial)
        self.assertFalse(strong.nodes["0"]["feeding"]["proven"])
        self.assertEqual(strong.nodes["0"]["feeding"]["since_energy_gained"], 20)
        self.assertNotIn("feeding", state["nodes"]["0"])

    def test_legacy_checkpoint_restore_keeps_original_policy(self):
        c = config()
        c["species"]["predator"]["champion_selection"] = {
            "criterion": "lineage",
            "lineage_qualification": "legacy",
        }
        e = Experiment(c)
        state = e.checkpoint()
        del state["config"]["species"]["predator"]["champion_selection"][
            "lineage_qualification"
        ]
        state["world"]["config"] = copy.deepcopy(state["config"])
        restored = Experiment.restore(state)
        self.assertEqual(restored.champions.lineage.policies["predator"]["version"], 1)
        self.assertNotIn(
            "lineage_qualification",
            restored.config["species"]["predator"]["champion_selection"],
        )

    def test_loaded_qualification_and_ranks_require_matching_policy(self):
        for source_policy in (
            "legacy",
            "different_threshold",
            "different_health",
            "same",
        ):
            with (
                self.subTest(source_policy=source_policy),
                tempfile.TemporaryDirectory() as temporary,
            ):
                loaded = load_initial_models(
                    archived_policy(source_policy, Path(temporary))
                )
                for groups in loaded.values():
                    for entry in groups.values():
                        provenance = entry["provenance"]
                        self.assertEqual(
                            provenance["lineage_qualified"], source_policy == "same"
                        )
                        self.assertEqual("rank" in provenance, source_policy == "same")
                        self.assertEqual(
                            "source_rank" in provenance, source_policy != "same"
                        )

    def test_foreign_policy_cannot_retain_even_with_numeric_rank_collision(self):
        for source_policy in ("legacy", "different_threshold", "different_health"):
            with (
                self.subTest(source_policy=source_policy),
                tempfile.TemporaryDirectory() as temporary,
            ):
                target = Experiment(archived_policy(source_policy, Path(temporary)))
                for species, groups in target.run_initial_models.items():
                    for sex, entry in groups.items():
                        candidate = target.champions.entries[species][sex]["lineage"]
                        candidate["rank"] = entry["provenance"]["source_rank"]
                        candidate["score"] = candidate["rank"][0]
                        candidate["lineage"]["qualified"] = False
                target.finished_run = True
                native = (
                    NativeExperiment.from_experiment(target)
                    if _engine is not None
                    else None
                )
                self.assertTrue(target.next_run())
                for groups in target.run_initial_models.values():
                    for entry in groups.values():
                        self.assertNotIn("retention_reason", entry["provenance"])
                if native is not None:
                    self.assertTrue(native.next_run())
                    self.assertEqual(
                        encoded(target.checkpoint()), encoded(native.checkpoint())
                    )

    def test_bad_thresholds_rejected(self):
        for key in (
            "min_energy_gained",
            "min_kills",
            "min_energy_coverage",
            "min_offspring",
            "generation_cap",
        ):
            for value in (True, float("nan"), float("inf"), [], "1", None, -1):
                c = settings()
                c["species"]["predator"]["champion_selection"][
                    "lineage_self_sufficiency"
                ][key] = value
                with self.subTest(key=key, value=value), self.assertRaises(ValueError):
                    validate(c)

    @unittest.skipUnless(_engine is not None, "Build the optional C++ engine")
    def test_all_learners_exact_native_chaining_and_recovery(self):
        for kind in NATIVE_KINDS:
            with self.subTest(kind=kind):
                c = configuration(kind)
                c["obstacles"].update(generation="explicit", explicit_cells=[])
                c["experiment"].update(runs=2, world_seed_policy="increment")
                for spec in c["species"].values():
                    spec["initial_population"] = 2
                    spec["body"].update(living_cost=0, movement_cost=0)
                    spec["champion_selection"] = {
                        "criterion": "lineage",
                        "lineage_qualification": "self_sufficient",
                        "lineage_min_age_steps": 1,
                        "lineage_self_sufficiency": {"min_energy_gained": 1},
                    }
                    spec["reproduction"].update(
                        enabled=True,
                        min_age_steps=1,
                        cooldown_steps=2,
                        age_deviation_pct=0,
                        cooldown_deviation_pct=0,
                        health_threshold=1,
                        min_energy=2,
                        energy_cost=1,
                        max_population=12,
                    )
                e = Experiment(c)
                for i, animal in e.world.animals.items():
                    animal.x, animal.y = 2 + i % 2, 2 if animal.species == "prey" else 5
                    animal.sex = "female" if i % 2 == 0 else "male"
                    animal.age = 3
                    animal.energy_gained = 20
                    animal.kills = 2 if animal.species == "predator" else 0
                e.observations = e.world.observe_all()
                force_reproduction(e)
                native = NativeExperiment.from_experiment(e)
                for episode in range(2):
                    while not e.finished_run:
                        if episode == 0 and e.world.tick < 4:
                            # Synthetic matched food/kill counters exercise proof and
                            # both-parent credit transitions for every learner.
                            state = native.checkpoint()
                            for animal in e.world.animals.values():
                                gain = min(
                                    4,
                                    e.world.body(animal)["max_energy"] - animal.energy,
                                )
                                animal.energy += gain
                                animal.energy_gained += gain
                                animal.kills += 2 if animal.species == "predator" else 0
                            for animal in state["world"]["snapshot"]["animals"]:
                                source = e.world.animals[animal["id"]]
                                for field in ("energy", "energy_gained", "kills"):
                                    animal[field] = getattr(source, field)
                            e = Experiment.restore(e.checkpoint())
                            native = NativeExperiment.restore(state)
                        e.step()
                        native.run(1)
                    if episode == 0:
                        self.assertTrue(
                            any(
                                entry["lineage"]["qualified"]
                                for groups in e.champions.entries.values()
                                for pool in groups.values()
                                for key, entry in pool.items()
                                if key == "lineage"
                            )
                        )
                    self.assertEqual(
                        encoded(e.checkpoint()), encoded(native.checkpoint())
                    )
                    if not e.done:
                        self.assertEqual(e.next_run(), native.next_run())
                resumed = NativeExperiment.restore(native.checkpoint())
                self.assertEqual(
                    encoded(resumed.checkpoint()), encoded(native.checkpoint())
                )
