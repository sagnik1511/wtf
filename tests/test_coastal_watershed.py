"""Coastal food-web geography must retain habitat routes and packaged assets."""

# Test names describe the maintained map and preset contracts.
# pylint: disable=missing-class-docstring,missing-function-docstring

from collections import Counter, deque
import json
from pathlib import Path
import unittest

from wtf.config import load
from wtf.experiment.runner import Experiment
from wtf.learning.brain import observation_inputs
from wtf.simulation.geography import Geography
from work.build_geography_previews import preview


ROOT = Path(__file__).resolve().parents[1]


def connected(cells):
    """Return one cardinally connected component of a nonempty cell set."""
    seen = {min(cells)}
    queue = deque(seen)
    while queue:
        x, y = queue.popleft()
        for dx, dy in ((0, -1), (1, 0), (0, 1), (-1, 0)):
            target = x + dx, y + dy
            if target in cells and target not in seen:
                seen.add(target)
                queue.append(target)
    return seen


class CoastalWatershedTests(unittest.TestCase):
    def test_water_routes_join_river_lake_and_coast_around_land_islands(self):
        config = load(ROOT / "environments/coastal_watershed.json")
        geography = Geography(config["terrain"], 64, 40)
        water = set(geography.water)
        self.assertEqual(connected(water), water)
        self.assertTrue(any(y == 0 for _, y in water))
        self.assertTrue(any(x == 63 for x, _ in water))
        self.assertTrue(any(0 < geography.depth(p) < 0.25 for p in water))
        self.assertGreaterEqual(max(geography.elevations.values()), 4)
        dry = {
            (x, y)
            for y in range(40)
            for x in range(64)
            if (x, y) not in water and (x, y) not in geography.obstacles
        }
        components = []
        while dry:
            component = connected(dry)
            components.append(component)
            dry -= component
        # Two river-separated mainland regions and at least two offshore islands.
        self.assertGreaterEqual(len(components), 4)
        self.assertTrue(any(len(cells) >= 100 for cells in components))

    def test_preset_spawns_in_its_habitats_and_keeps_private_brain_contracts(self):
        config = load(ROOT / "environments/coastal_watershed.json")
        experiment = Experiment(config)
        world = experiment.world
        self.assertEqual(
            Counter(a.species for a in world.animals.values()),
            Counter(
                {
                    name: spec["initial_population"]
                    for name, spec in config["species"].items()
                }
            ),
        )
        self.assertEqual(
            sum(bool(world.geography.depth(p)) for p in world.resources),
            config["resources"]["aquatic_patch_count"],
        )
        self.assertEqual(
            len({a.position for a in world.animals.values()}), len(world.animals)
        )
        observations = world.observe_all()
        for animal in world.animals.values():
            spec = config["species"][animal.species]
            mode = spec["habitat"]["mode"]
            wet = bool(world.geography.depth(animal.position))
            if mode == "aquatic":
                self.assertTrue(wet)
            elif mode == "land":
                self.assertFalse(wet)
            self.assertNotIn(animal.position, world.obstacles)
            brain = config["brains"][spec["brain"]]
            self.assertEqual(brain["type"], "a2c")
            self.assertEqual(brain["observation_version"], 8)
            self.assertEqual(len(observations[animal.id]), observation_inputs(brain))
            opposite = [
                mate
                for mate in world.animals.values()
                if mate.species == animal.species
                and mate.sex != animal.sex
                and abs(mate.x - animal.x) + abs(mate.y - animal.y) == 1
            ]
            self.assertTrue(opposite)

    def test_map_assets_and_themed_preview_match_the_authored_configuration(self):
        manifest = json.loads((ROOT / "packaging_assets.json").read_text())
        self.assertIn("maps/coastal_watershed.json", manifest)
        self.assertIn("environments/coastal_watershed.json", manifest)
        config = load(ROOT / "environments/coastal_watershed.json")
        authored = json.loads((ROOT / "maps/coastal_watershed.json").read_text())
        self.assertEqual(config["terrain"], authored)
        svg = preview(config)
        self.assertEqual(
            svg, (ROOT / "docs/assets/geography/coastal_watershed.svg").read_text()
        )
        self.assertIn("prefers-color-scheme: light", svg)
        self.assertIn("Movement follows each species", svg)
        self.assertNotIn("Swim required to enter water", svg)
        self.assertEqual(svg.count('width="16" height="16"'), 64 * 40)


if __name__ == "__main__":
    unittest.main()
