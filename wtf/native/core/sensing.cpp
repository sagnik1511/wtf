#include "context.hpp"
#include "feeding.hpp"
#include "gep_scene.hpp"
#include "observation_layout.hpp"
#include "social.hpp"
#include "world.hpp"
#include <array>
#include <cmath>
#include <set>
#include <tuple>
namespace wtfcore {
void vision_defaults(Value &config) {
    for (auto &entry : config["species"].fields()) {
        if (entry.second.get("habitat").text("mode") == "aquatic" &&
            !entry.second["habitat"].contains("water_only_vision")) {
            auto &habitat = entry.second["habitat"];
            if (!habitat.contains("vision"))
                habitat["vision"] = object(
                    {{"stranded_radius", 2}, {"stranded_animal_limit", 1}});
            if (!habitat["vision"].contains("land_radius"))
                habitat["vision"]["land_radius"] = 2;
        }
        auto &body = entry.second["body"];
        if (!body.contains("field_of_view_degrees"))
            body["field_of_view_degrees"] =
                entry.second.text("diet") == "prey" ? 210 : 150;
    }
}

namespace {
constexpr int directions[4][2] = {{0, -1}, {1, 0}, {0, 1}, {-1, 0}};
using Point = std::pair<int, int>;
double norm(double x, double y) {
    // Compensate both products and their sum, as CPython's vector norm does.
    // This matters on arm64 macOS, where long double has double precision.
    x = std::abs(x);
    y = std::abs(y);
    if (x < y)
        std::swap(x, y);
    if (!x)
        return 0.0;
    const double xx = x * x, yy = y * y, sum = xx + yy;
    const double error =
        std::fma(x, x, -xx) + std::fma(y, y, -yy) + (xx - sum + yy);
    const double root = std::sqrt(sum);
    return root + (std::fma(-root, root, sum) + error) / (2 * root);
}

bool action(const Value &s, const std::string &name) {
    for (const auto &a : s.at("allowed_actions").items())
        if (a.str() == name)
            return true;
    return false;
}
Point relative(Point p, int h) {
    return {p.first * directions[h][0] + p.second * directions[h][1],
            -p.first * directions[h][1] + p.second * directions[h][0]};
}
std::pair<double, double> rotate(double x, double y, int h) {
    return {x * directions[h][0] + y * directions[h][1],
            -x * directions[h][1] + y * directions[h][0]};
}
int due(const Value &a, const Value &r) {
    int d = a.integer("reproduction_due_age", -1);
    if (d >= 0)
        return d;
    bool first = a.integer("last_reproduced_age", -1) < 0;
    std::string prefix = first ? "age" : "cooldown";
    int center = r.integer(first ? "min_age_steps" : "cooldown_steps");
    int deviation =
        r.get(prefix + "_deviation_pct").null()
            ? r.integer(prefix + "_deviation_steps")
            : int(center * r.num(prefix + "_deviation_pct") / 100 + 0.5);
    return (first ? 0 : a.integer("last_reproduced_age")) +
           std::max(1, center - deviation);
}
struct Target {
    int id, x, y, order;
};
struct SpeciesView {
    const Value *rules, *body, *brain;
    std::shared_ptr<const ObservationLayout> plan;
    int category, radius, radius_squared, bonus, limit, field_degrees, top_k,
        version, history_steps, mate_radius_squared, max_population,
        intent_steps;
    int population = 0;
    bool reproduce, attack, eat, swim, observe_attack, observe_eat,
        observe_swim;
    double max_energy, max_health, attack_damage, bite_size, energy_per_food;
    bool water_only = false;
    int land_radius_squared = -1, stranded_radius_squared = -1,
        animal_limit = 0;
    bool blended = false;
    int smell_radius = 0;
    std::vector<std::vector<int>> scent_groups;
    std::vector<std::size_t> members;
};
struct AnimalView {
    const std::string *sex;
    std::size_t species;
    int id, x, y, heading;
    bool male, birth_space = false;
    double energy, health, intent;
    std::array<double, 3> status;
    int stranded_radius_squared = -1, animal_limit = 0;
};
// This read-only projection belongs to one observation phase. State,
// visibility, reproduction eligibility and scent deposits are never cached
// across steps.
struct ObservationPhase {
    World &world;
    DecisionContext decisions;
    const TerrainGrid *terrain;
    int width, height, tick, channels, scent_lifetime = 1;
    std::vector<SpeciesView> species;
    std::vector<AnimalView> animals;
    std::array<std::vector<Target>, 3> targets;
    std::vector<std::array<std::vector<Target>, 3>> relationships;
    std::vector<int> occupied, first_occupant;
    std::set<Point> food_cells;
    std::map<int, int> scent_cells;
    std::map<int, std::size_t> visual_rows;
    std::vector<std::tuple<int, int, Target>> candidates;
    std::map<int, std::optional<std::set<int>>> animal_selection;
    std::vector<unsigned> visible_stamp, scent_stamp;
    std::vector<unsigned char> visible_value;
    std::vector<std::pair<Point, int>> scent_queue;
    unsigned observer_stamp = 0;

    explicit ObservationPhase(World &w, bool mating_only = false)
        : world(w), decisions(w, true), terrain(w.geography().get()),
          width(w.width()), height(w.height()), tick(w.tick()),
          channels(2 * int(w.config.at("species").fields().size())),
          occupied(mating_only ? 0 : width * height, -1),
          first_occupant(mating_only ? 0 : width * height, -1),
          visible_stamp(mating_only ? 0 : width * height),
          scent_stamp(mating_only ? 0 : width * height),
          visible_value(mating_only ? 0 : width * height) {
        const auto &configuration = w.config.at("species").fields();
        std::vector<std::string> names;
        for (const auto &[name, _] : configuration)
            names.push_back(name);
        std::sort(names.begin(), names.end());
        std::map<std::string, std::size_t> species_index;
        species.reserve(configuration.size());
        bool has_scent = false;
        const bool has_water =
            w.has_terrain() && std::any_of(w.geography()->depth.begin(),
                                           w.geography()->depth.end(),
                                           [](double d) { return d != 0; });
        for (const auto &[name, settings] : configuration) {
            SpeciesView view{};
            const auto &habitat = settings.get("habitat");
            if (habitat.text("mode") == "aquatic") {
                view.water_only = habitat.flag("water_only_vision");
                const auto &vision = habitat.get("vision");
                if (!vision.null()) {
                    if (vision.contains("land_radius")) {
                        int radius = vision.integer("land_radius");
                        view.land_radius_squared = radius * radius;
                    }
                    int radius = vision.integer("stranded_radius", 2);
                    view.stranded_radius_squared = radius * radius;
                    view.animal_limit =
                        vision.integer("stranded_animal_limit", 1);
                }
            }
            view.rules = &settings.get("reproduction");
            view.body = &w.body_for_species(name);
            if (mating_only) {
                const auto &body = *view.body;
                view.radius = body.integer("vision_radius");
                view.bonus = has_water ? body.integer("water_vision_bonus") : 0;
                view.limit = view.radius + view.bonus;
                view.radius_squared = view.limit * view.limit;
                view.field_degrees = body.integer("field_of_view_degrees", 360);
                view.reproduce = view.rules->flag("enabled") &&
                                 action(settings, "reproduce");
                view.max_population = view.rules->integer("max_population");
                view.intent_steps = view.rules->integer("intent_steps", 1);
                species_index[name] = species.size();
                species.push_back(std::move(view));
                continue;
            }
            view.brain = &w.config.at("brains").at(settings.text("brain"));
            const auto &body = *view.body, &brain = *view.brain;
            view.plan = w.observation_layout(settings.text("brain"));
            view.category = settings.text("diet") == "resource" ? 1 : 2;
            view.radius = body.integer("vision_radius");
            view.bonus = 0;
            if (has_water)
                view.bonus = body.integer("water_vision_bonus");
            view.limit = view.radius + view.bonus;
            view.radius_squared = view.limit * view.limit;
            view.field_degrees = body.integer("field_of_view_degrees", 360);
            view.top_k = brain.integer("observation_top_k", 1);
            view.version = brain.integer("observation_version", 1);
            view.history_steps = brain.integer("movement_history_steps");
            int mate_radius = view.rules->integer("mate_radius", 2);
            view.mate_radius_squared = mate_radius * mate_radius;
            view.max_population = view.rules->integer("max_population");
            view.intent_steps = view.rules->integer("intent_steps", 1);
            view.reproduce = !view.rules->null() &&
                             view.rules->flag("enabled") &&
                             action(settings, "reproduce");
            view.attack = action(settings, "attack");
            view.eat = action(settings, "eat");
            view.swim = action(settings, "swim");
            view.max_energy = body.num("max_energy");
            view.max_health = body.num("max_health");
            view.attack_damage = body.num("attack_damage");
            view.bite_size = body.num("bite_size");
            view.energy_per_food = body.num("energy_per_food_unit");
            view.observe_attack = view.observe_eat = view.observe_swim =
                brain.get("observation_actions").null();
            if (!brain.get("observation_actions").null())
                for (const auto &entry :
                     brain.at("observation_actions").items()) {
                    view.observe_attack |= entry.str() == "attack";
                    view.observe_eat |= entry.str() == "eat";
                    view.observe_swim |= entry.str() == "swim";
                }
            const auto &scent = brain.get("scent_observation");
            if (!scent.null()) {
                has_scent = true;
                view.blended = scent.text("mode", "separated") == "blended";
                view.smell_radius = scent.integer("radius", 2);
                if (view.blended) {
                    view.scent_groups.emplace_back();
                    for (int channel = 0; channel < channels; ++channel)
                        view.scent_groups.back().push_back(channel);
                } else {
                    for (const auto &entry : scent.at("species").items()) {
                        int base = 2 * int(std::find(names.begin(), names.end(),
                                                     entry.str()) -
                                           names.begin());
                        if (scent.flag("separate_sexes", true)) {
                            view.scent_groups.push_back({base});
                            view.scent_groups.push_back({base + 1});
                        } else {
                            view.scent_groups.push_back({base, base + 1});
                        }
                    }
                }
            }
            species_index[name] = species.size();
            species.push_back(std::move(view));
        }
        const auto &source = static_cast<const World &>(w).animals();
        animals.reserve(source.size());
        for (const auto &a : source) {
            auto index = species_index.at(a.text("species"));
            auto &spec = species[index];
            AnimalView animal{&a.at("sex").str(),
                              index,
                              a.integer("id"),
                              a.integer("x"),
                              a.integer("y"),
                              a.integer("heading"),
                              a.text("sex") == "male",
                              false,
                              a.num("energy"),
                              a.num("health"),
                              0,
                              {0, 0, 0}};
            if (spec.stranded_radius_squared >= 0 &&
                !w.depth(animal.x, animal.y)) {
                animal.stranded_radius_squared = spec.stranded_radius_squared;
                animal.animal_limit = spec.animal_limit;
            }
            animal.intent = std::min(
                1.0,
                double(std::max(0, a.integer("mating_intent_until_tick", -1) -
                                       tick + 1)) /
                    spec.intent_steps);
            if (mating_only) {
                animal.status[2] =
                    spec.reproduce && decisions.eligible(a) ? 1.0 : 0.0;
                spec.members.push_back(animals.size());
                ++spec.population;
                animals.push_back(std::move(animal));
                continue;
            }
            if (spec.reproduce) {
                int deadline = due(a, *spec.rules),
                    last = a.integer("last_reproduced_age", -1),
                    age = a.integer("age");
                animal.status = {
                    last >= 0
                        ? 1
                        : std::min(1.0, double(age) / std::max(1, deadline)),
                    last < 0
                        ? 0
                        : std::min(1.0,
                                   double(std::max(0, deadline - (age + 1))) /
                                       std::max(1, deadline - last)),
                    decisions.eligible(a) ? 1.0 : 0.0};
            }
            int cell = animal.y * width + animal.x;
            occupied[cell] = int(animals.size());
            if (first_occupant[cell] < 0)
                first_occupant[cell] = int(animals.size());
            auto &category = targets[spec.category];
            category.push_back(
                {animal.id, animal.x, animal.y, int(category.size())});
            spec.members.push_back(animals.size());
            ++spec.population;
            animals.push_back(std::move(animal));
        }
        if (mating_only)
            return;
        for (const auto &resource : static_cast<const World &>(w).resources()) {
            double quantity = resource.num("quantity");
            int x = resource.integer("x"), y = resource.integer("y");
            if (quantity > 0)
                food_cells.insert({x, y});
            if (quantity > 0.001)
                targets[0].push_back({-1, x, y, int(targets[0].size())});
        }
        if (has_scent) {
            scent_lifetime =
                w.config.at("scent_trails").integer("lifetime_steps");
            const auto &deposits = w.state.get("sensory_state").get("scent");
            if (!deposits.null())
                for (const auto &entry : deposits.items())
                    scent_cells[entry.items()[0].as_int()] =
                        entry.items()[1].as_int();
        }
        if (std::any_of(species.begin(), species.end(),
                        [](const auto &view) { return view.version >= 8; }))
            relationships.resize(species.size());
        for (std::size_t index = 0; index < species.size(); ++index) {
            if (species[index].version < 8)
                continue;
            const auto &settings = configuration[index].second;
            auto &groups = relationships[index];
            // Static permissions select candidates before top-k, never after
            // it.
            const Value *observer = nullptr;
            for (const auto &body : source)
                if (body.text("species") == configuration[index].first) {
                    observer = &body;
                    break;
                }
            for (const auto &point : targets[0]) {
                if (observer &&
                    resource_allowed(w, *observer, point.x, point.y))
                    groups[0].push_back(point);
            }
            for (const auto &body : source) {
                Target point{body.integer("id"), body.integer("x"),
                             body.integer("y"), 0};
                if (can_hunt(settings, body.text("species"), w.species(body))) {
                    point.order = int(groups[1].size());
                    groups[1].push_back(point);
                }
                if (is_threat(settings, body.text("species"),
                              w.species(body))) {
                    point.order = int(groups[2].size());
                    groups[2].push_back(point);
                }
            }
        }
        std::size_t largest = 0;
        for (const auto &category : targets)
            largest = std::max(largest, category.size());
        candidates.reserve(largest);
    }
    bool in_bounds(Point cell) const {
        return cell.first >= 0 && cell.second >= 0 && cell.first < width &&
               cell.second < height;
    }
    int occupant(Point cell) const {
        return in_bounds(cell) ? occupied[cell.second * width + cell.first]
                               : -1;
    }
    // Occupancy already belongs to this immutable phase. Do not construct a
    // second DecisionContext's positions/food/population/eligibility maps just
    // to query birth cells; eligibility itself is a pure world-state predicate.
    bool birth_space(const Value &first, const Value &second) const {
        for (const auto *parent : {&first, &second}) {
            for (const auto &direction : directions) {
                int x = parent->integer("x") + direction[0];
                int y = parent->integer("y") + direction[1];
                if (occupant({x, y}) < 0 &&
                    world.birth_cell_allowed(*parent, x, y))
                    return true;
            }
        }
        return false;
    }
    bool selected(const AnimalView &observer, int identity) {
        // No selection cache allocation or canonical-world projection for
        // unrestricted observers.
        if (!observer.animal_limit)
            return true;
        auto found = animal_selection.find(observer.id);
        if (found == animal_selection.end())
            found = animal_selection
                        .emplace(observer.id, world.observed_animal_ids(
                                                  world.animal(observer.id)))
                        .first;
        return !found->second || found->second->count(identity);
    }
    bool sees(const AnimalView &observer, int x, int y) {
        const auto &spec = species[observer.species];
        int cell = y * width + x;
        bool bounded = !visible_stamp.empty() && in_bounds({x, y});
        if (bounded && visible_stamp[cell] == observer_stamp)
            return visible_value[cell];
        int dx = x - observer.x, dy = y - observer.y;
        bool field =
            in_visual_field(dx, dy, observer.heading, spec.field_degrees);
        int range =
            spec.radius +
            std::min(spec.bonus, spec.bonus ? world.water_sight_cells(
                                                  observer.x, observer.y, x, y)
                                            : 0);
        const int distance_squared = dx * dx + dy * dy;
        bool allowed = observer.stranded_radius_squared < 0 ||
                       distance_squared <= observer.stranded_radius_squared;
        if (allowed && (spec.water_only || spec.land_radius_squared >= 0)) {
            const bool wet =
                terrain && in_bounds({x, y}) && terrain->depth[cell] > 0;
            allowed = (!spec.water_only || wet) &&
                      (spec.land_radius_squared < 0 || wet ||
                       distance_squared <= spec.land_radius_squared);
        }
        bool visible = allowed && field && distance_squared <= range * range &&
                       world.visible(observer.x, observer.y, x, y);
        if (bounded) {
            visible_stamp[cell] = observer_stamp;
            visible_value[cell] = visible;
        }
        return visible;
    }
};
std::tuple<int, int, int> mate_rank(const SpeciesView &spec,
                                    const AnimalView &mate, int distance) {
    int priority =
        spec.rules->text("mate_observation") == "consenting" && mate.intent <= 0
            ? 1
            : 0;
    return {priority, distance, mate.id};
}
void mating(ObservationPhase &phase, const AnimalView &a,
            std::vector<double> &out, int version) {
    const auto &spec = phase.species[a.species];
    const AnimalView *best = nullptr;
    int bestdist = 0;
    bool pair = false, consent = false;
    for (auto index : spec.members) {
        const auto &b = phase.animals[index];
        if (*b.sex == *a.sex || !phase.selected(a, b.id))
            continue;
        int dx = b.x - a.x, dy = b.y - a.y, distance = dx * dx + dy * dy;
        if (distance > spec.radius_squared || !phase.sees(a, b.x, b.y) ||
            (spec.rules->flag("require_mutual_visibility") &&
             !phase.world.sees(phase.world.animal(b.id),
                               phase.world.animal(a.id))))
            continue;
        if ((spec.rules->text("mate_observation", "nearest") == "nearest" ||
             b.status[2]) &&
            (!best ||
             mate_rank(spec, b, distance) < mate_rank(spec, *best, bestdist))) {
            best = &b;
            bestdist = distance;
        }
        if (!a.status[2] || !b.status[2] ||
            spec.population >= spec.max_population ||
            distance > spec.mate_radius_squared ||
            !phase.world.mating_land_route(
                phase.world.animal(a.id), phase.world.animal(b.id),
                spec.rules->integer("mate_radius", 2)))
            continue;
        if (phase.birth_space(phase.world.animal(a.id),
                              phase.world.animal(b.id))) {
            pair = true;
            consent = consent || b.intent > 0;
        }
    }
    out.push_back(a.male ? 1 : -1);
    out.insert(out.end(), a.status.begin(), a.status.end());
    if (best) {
        double dx = double(best->x - a.x) / std::max(1, spec.limit),
               dy = double(best->y - a.y) / std::max(1, spec.limit);
        if (version >= 5) {
            auto p = rotate(dx, dy, a.heading);
            dx = p.first;
            dy = p.second;
        }
        out.push_back(dx);
        out.push_back(dy);
        if (version < 7)
            out.push_back(std::sqrt(double(bestdist)) /
                          std::max(1, spec.limit));
        out.push_back(1);
        out.push_back(best->status[2]);
    } else {
        auto zero = version >= 5 ? rotate(0.0, 0.0, a.heading)
                                 : std::make_pair(0.0, 0.0);
        out.push_back(zero.first);
        out.push_back(zero.second);
        out.insert(out.end(), version >= 7 ? 2 : 3, 0);
    }
    out.push_back(pair);
    if (version >= 4) {
        out.push_back(a.intent);
        out.push_back(best ? best->intent : 0);
        out.push_back(consent);
    }
}
std::vector<Target> nearest(ObservationPhase &phase, const AnimalView &a,
                            const std::vector<Target> &targets, int k,
                            int radius) {
    auto &candidates = phase.candidates;
    candidates.clear();
    for (const auto &target : targets) {
        if (target.id == a.id ||
            (target.id >= 0 && !phase.selected(a, target.id)))
            continue;
        int dx = target.x - a.x, dy = target.y - a.y,
            distance = dx * dx + dy * dy;
        if (distance <= radius * radius)
            candidates.emplace_back(distance, target.order, target);
    }
    std::sort(candidates.begin(), candidates.end(),
              [](const auto &left, const auto &right) {
                  return std::make_pair(std::get<0>(left), std::get<1>(left)) <
                         std::make_pair(std::get<0>(right), std::get<1>(right));
              });
    std::vector<Target> out;
    out.reserve(std::min<std::size_t>(k, candidates.size()));
    for (const auto &candidate : candidates) {
        const auto &target = std::get<2>(candidate);
        if (phase.sees(a, target.x, target.y)) {
            out.push_back(target);
            if (int(out.size()) == k)
                break;
        }
    }
    return out;
}
Value &sensory(World &w) {
    auto &s = w.state["sensory_state"];
    if (s.null())
        s = object({{"version", 1}, {"visual", Value::array()}});
    return s;
}
void history(ObservationPhase &phase, const AnimalView &a,
             const std::array<std::vector<Target>, 3> &targets, int steps,
             int k, int radius, int version, std::vector<double> &out) {
    World &w = phase.world;
    auto &visual = sensory(w)["visual"];
    if (visual.null())
        visual = Value::array();
    auto row_index = phase.visual_rows.find(a.id);
    if (row_index == phase.visual_rows.end()) {
        phase.visual_rows[a.id] = visual.items().size();
        visual.push(array({a.id, Value::array()}));
    }
    auto *frames = &visual.items()[phase.visual_rows.at(a.id)].items()[1];
    auto &fs = frames->items();
    while (!fs.empty() && fs.front().items()[0].as_int() < phase.tick - steps)
        fs.erase(fs.begin());
    Value current = Value::array();
    for (int c = 0; c < 2; ++c)
        for (auto t : targets[c + 1]) {
            // Python's personal sighting map resolves a position to its first
            // animal.
            if (phase.in_bounds({t.x, t.y})) {
                int first = phase.first_occupant[t.y * phase.width + t.x];
                if (first >= 0)
                    t.id = phase.animals[first].id;
            }
            auto point = array({t.id, c, t.x, t.y});
            bool replaced = false;
            for (auto &entry : current.items())
                if (entry.items()[0].as_int() == t.id) {
                    entry = point;
                    replaced = true;
                    break;
                }
            if (!replaced)
                current.push(point);
        }
    Value row = array({phase.tick, current});
    if (!fs.empty() && fs.back().items()[0].as_int() == phase.tick)
        fs.back() = row;
    else
        fs.push_back(row);
    std::vector<std::pair<int, Value>> latest;
    std::set<int> seen;
    for (auto it = fs.rbegin(); it != fs.rend(); ++it)
        for (const auto &p : it->items()[1].items())
            if (seen.insert(p.items()[0].as_int()).second)
                latest.push_back({it->items()[0].as_int(), p});
    for (int c = 0; c < 2; ++c) {
        std::vector<int> ids;
        for (const auto &p : current.items())
            if (p.items()[1].as_int() == c)
                ids.push_back(p.items()[0].as_int());
        for (const auto &p : latest)
            if (p.second.items()[1].as_int() == c &&
                std::find(ids.begin(), ids.end(),
                          p.second.items()[0].as_int()) == ids.end())
                ids.push_back(p.second.items()[0].as_int());
        ids.erase(
            std::remove_if(ids.begin(), ids.end(),
                           [&](int id) { return !phase.selected(a, id); }),
            ids.end());
        for (int slot = 0; slot < k; ++slot) {
            if (slot >= int(ids.size())) {
                auto start = out.size();
                out.insert(out.end(), version >= 7 ? 7 : 7 + 3 * steps, 0);
                if (version >= 5 && version < 7) {
                    auto z = rotate(0.0, 0.0, a.heading);
                    out[start] = z.first;
                    out[start + 1] = z.second;
                    out[start + 2] = z.first;
                    out[start + 3] = z.second;
                    for (int i = 0; i < steps; ++i) {
                        out[start + 7 + 3 * i] = z.first;
                        out[start + 8 + 3 * i] = z.second;
                    }
                }
                continue;
            }
            int id = ids[slot], when = 0;
            Value point;
            for (const auto &p : latest)
                if (p.second.items()[0].as_int() == id) {
                    when = p.first;
                    point = p.second;
                    break;
                }
            double dx = double(point.items()[2].as_int() - a.x) / radius,
                   dy = double(point.items()[3].as_int() - a.y) / radius;
            auto last = rotate(dx, dy, a.heading);
            std::map<int, std::pair<double, double>> points;
            points[when - phase.tick] = last;
            std::vector<double> lags;
            for (int lag = 1; lag <= steps; ++lag) {
                bool found = false;
                for (const auto &f : fs)
                    if (f.items()[0].as_int() == phase.tick - lag)
                        for (const auto &p : f.items()[1].items())
                            if (p.items()[0].as_int() == id) {
                                auto q =
                                    rotate(double(p.items()[2].as_int() - a.x) /
                                               radius,
                                           double(p.items()[3].as_int() - a.y) /
                                               radius,
                                           a.heading);
                                points[-lag] = q;
                                if (version < 5)
                                    lags.insert(
                                        lags.end(),
                                        {double(p.items()[2].as_int() - a.x) /
                                             radius,
                                         double(p.items()[3].as_int() - a.y) /
                                             radius,
                                         1});
                                else
                                    lags.insert(lags.end(),
                                                {q.first, q.second, 1});
                                found = true;
                            }
                if (!found) {
                    auto z = version >= 5 ? rotate(0.0, 0.0, a.heading)
                                          : std::make_pair(0.0, 0.0);
                    lags.insert(lags.end(), {z.first, z.second, 0});
                }
            }
            double confidence = 1 - double(phase.tick - when) / (steps + 1),
                   visible = 0;
            for (const auto &p : current.items())
                if (p.items()[0].as_int() == id)
                    visible = 1;
            if (version >= 7) {
                double vx = 0, vy = 0, reliability = 0;
                if (points.size() > 1) {
                    auto first = *points.begin(), end = *points.rbegin();
                    double x = end.second.first - first.second.first,
                           y = end.second.second - first.second.second;
                    int span = end.first - first.first;
                    vx = x / span;
                    vy = y / span;
                    Sum path_sum;
                    auto prev = points.begin();
                    for (auto it = std::next(prev); it != points.end(); ++it) {
                        path_sum.add(
                            norm(it->second.first - prev->second.first,
                                 it->second.second - prev->second.second));
                        prev = it;
                    }
                    double path = path_sum.result();
                    reliability = double(points.size() - 1) / steps *
                                  (path ? std::min(1.0, norm(x, y) / path) : 1);
                }
                out.insert(out.end(), {last.first, last.second, vx, vy,
                                       confidence, visible, reliability});
            } else {
                double vx = 0, vy = 0;
                for (auto it = fs.rbegin(); it != fs.rend(); ++it) {
                    int t = it->items()[0].as_int();
                    if (t >= when)
                        continue;
                    bool found = false;
                    for (const auto &p : it->items()[1].items())
                        if (p.items()[0].as_int() == id) {
                            vx = double(point.items()[2].as_int() -
                                        p.items()[2].as_int()) /
                                 ((when - t) * radius);
                            vy = double(point.items()[3].as_int() -
                                        p.items()[3].as_int()) /
                                 ((when - t) * radius);
                            found = true;
                            break;
                        }
                    if (found)
                        break;
                }
                if (version >= 5) {
                    auto p = rotate(vx, vy, a.heading);
                    vx = p.first;
                    vy = p.second;
                }
                out.insert(out.end(), {version >= 5 ? last.first : dx,
                                       version >= 5 ? last.second : dy, vx, vy,
                                       double(phase.tick - when) / steps,
                                       confidence, visible});
                out.insert(out.end(), lags.begin(), lags.end());
            }
        }
    }
}
std::vector<std::string> species_names(World &w) {
    std::vector<std::string> out;
    for (auto &p : w.config.at("species").fields())
        out.push_back(p.first);
    std::sort(out.begin(), out.end());
    return out;
}
void scent(ObservationPhase &phase, const AnimalView &a,
           std::vector<double> &out) {
    auto &w = phase.world;
    // Preserve lazy sensory-state creation even if no scent has been deposited.
    sensory(w);
    const auto &spec = phase.species[a.species];
    const auto &groups = spec.scent_groups;
    using Key = std::tuple<double, double, int, int>;
    std::vector<Key> best(groups.size(), {0, 0, 0, 0});
    std::vector<Point> patch(groups.size());
    std::vector<double> grid(groups.size() * 9);
    constexpr int sectors[9][2] = {{0, 0}, {0, -1}, {1, -1}, {1, 0},  {1, 1},
                                   {0, 1}, {-1, 1}, {-1, 0}, {-1, -1}};
    auto &queue = phase.scent_queue;
    queue.clear();
    Point start{a.x, a.y};
    queue.push_back({start, 0});
    phase.scent_stamp[start.second * phase.width + start.first] =
        phase.observer_stamp;
    for (std::size_t head = 0; head < queue.size(); ++head) {
        auto entry = queue[head];
        auto p = entry.first;
        int distance = entry.second;
        if (w.blocked(p.first, p.second) || w.depth(p.first, p.second))
            continue;
        int dx = p.first - start.first, dy = p.second - start.second,
            cell = p.second * phase.width + p.first;
        if (spec.version < 7 || dx || dy)
            for (std::size_t i = 0; i < groups.size(); ++i) {
                double strength = 0, fresh = 0;
                for (int group : groups[i]) {
                    auto found =
                        phase.scent_cells.find(cell * phase.channels + group);
                    if (found == phase.scent_cells.end())
                        continue;
                    double value =
                        std::max(0.0, 1 - double(phase.tick - found->second) /
                                              phase.scent_lifetime);
                    strength = spec.blended ? std::min(1.0, strength + value)
                                            : std::max(strength, value);
                    fresh = std::max(fresh, value);
                }
                if (spec.version < 7) {
                    Point direction{(dx > 0) - (dx < 0), (dy > 0) - (dy < 0)};
                    if (spec.version >= 5) {
                        auto r = relative(direction, a.heading);
                        direction = {r.second, -r.first};
                    }
                    int sector = 0;
                    while (sectors[sector][0] != direction.first ||
                           sectors[sector][1] != direction.second)
                        ++sector;
                    grid[i * 9 + sector] =
                        std::max(grid[i * 9 + sector], strength);
                }
                Key key{strength, fresh, -(dx * dx + dy * dy), -cell};
                if (strength && key > best[i]) {
                    best[i] = key;
                    patch[i] = {dx, dy};
                }
            }
        if (distance < spec.smell_radius)
            for (const auto &direction : directions) {
                Point next{p.first + direction[0], p.second + direction[1]};
                if (!phase.in_bounds(next))
                    continue;
                int cell_index = next.second * phase.width + next.first;
                if (phase.scent_stamp[cell_index] != phase.observer_stamp) {
                    phase.scent_stamp[cell_index] = phase.observer_stamp;
                    queue.push_back({next, distance + 1});
                }
            }
    }
    if (spec.version < 7) {
        out.insert(out.end(), grid.begin(), grid.end());
        return;
    }
    for (std::size_t i = 0; i < groups.size(); ++i) {
        if (!std::get<0>(best[i]))
            out.insert(out.end(), 4, 0);
        else {
            Point p = relative(patch[i], a.heading);
            double distance = norm(patch[i].first, patch[i].second);
            out.insert(out.end(), {p.first / distance, p.second / distance,
                                   std::get<0>(best[i]), std::get<1>(best[i])});
        }
    }
}

} // namespace
namespace {
bool walking(const std::string &a) {
    return a == "move_forward" || a == "move_backward" || a == "strafe_left" ||
           a == "strafe_right";
}
bool turning(const std::string &action) {
    return action == "turn_left" || action == "turn_right";
}
bool progressing(const World &w, const Value &a, const std::string &action) {
    const auto &rules = w.species(a).get("reproduction");
    return rules.num("mate_progress_reward") > 0 &&
           (walking(action) ||
            (rules.text("mate_progress_mode", "distance") == "aligned" &&
             turning(action)));
}
double approach_distance(int x0, int y0, int x1, int y1) {
    int dx = x0 - x1, dy = y0 - y1;
    return std::sqrt(double(dx * dx + dy * dy));
}
double approach_score(int x, int y, int heading, const AnimalView &mate,
                      bool aligned) {
    double distance = approach_distance(x, y, mate.x, mate.y);
    if (!aligned || !distance)
        return distance;
    int dot = (mate.x - x) * directions[heading][0] +
              (mate.y - y) * directions[heading][1];
    return distance + (1.0 - dot / distance);
}
void clean_progress(World &w, const std::string &field,
                    const std::set<int> &living) {
    if (!w.state.contains(field))
        return;
    auto &rows = w.state[field].fields();
    rows.erase(std::remove_if(rows.begin(), rows.end(),
                              [&](const auto &e) {
                                  return !living.count(std::stoi(e.first));
                              }),
               rows.end());
    if (rows.empty())
        w.state.erase(field);
}
void progress_event(WorldStep &result, const std::string &kind, int id,
                    int target, double amount, const std::string &cause) {
    result.rewards[id] += amount;
    result.events.push(object({{"kind", kind},
                               {"actor", id},
                               {"target", target},
                               {"amount", amount},
                               {"cause", cause},
                               {"mate", -1},
                               {"position", Value()}}));
}
} // namespace
Value begin_approach_progress(World &w,
                              const std::map<int, std::string> &actions) {
    Value result = Value::array();
    bool active = false;
    for (const auto &a : w.animals()) {
        active |= progressing(w, a, actions.at(a.integer("id")));
    }
    if (!active)
        return result;
    ObservationPhase phase(w, true);
    for (const auto &a : phase.animals) {
        if (!progressing(w, w.animal(a.id), actions.at(a.id)))
            continue;
        ++phase.observer_stamp;
        const auto &spec = phase.species[a.species];
        if (spec.rules->num("mate_progress_reward") > 0 && a.status[2] &&
            spec.population < spec.max_population) {
            const AnimalView *best = nullptr;
            int bestdist = 0;
            for (auto index : spec.members) {
                const auto &b = phase.animals[index];
                if (*a.sex == *b.sex || !b.status[2] ||
                    !phase.selected(a, b.id))
                    continue;
                int dx = b.x - a.x, dy = b.y - a.y,
                    distance = dx * dx + dy * dy;
                if (distance > spec.radius_squared ||
                    !phase.sees(a, b.x, b.y) ||
                    (spec.rules->flag("require_mutual_visibility") &&
                     !phase.world.sees(phase.world.animal(b.id),
                                       phase.world.animal(a.id))))
                    continue;
                if (!best || mate_rank(spec, b, distance) <
                                 mate_rank(spec, *best, bestdist)) {
                    best = &b;
                    bestdist = distance;
                }
            }
            if (best)
                result.push(array(
                    {a.id, best->id, a.x, a.y,
                     approach_score(a.x, a.y, a.heading, *best,
                                    spec.rules->text("mate_progress_mode",
                                                     "distance") == "aligned"),
                     a.heading}));
        }
    }
    return result;
}
void finish_approach_progress(World &w, const Value &before,
                              WorldStep &result) {
    if (before.items().empty() && !w.state.contains("mate_progress"))
        return;
    std::set<int> living;
    for (const auto &a : w.animals())
        living.insert(a.integer("id"));
    clean_progress(w, "mate_progress", living);
    if (before.items().empty())
        return;
    ObservationPhase phase(w, true);
    std::set<int> moved, forced;
    for (const auto &e : result.events.items()) {
        const auto &kind = e.text("kind");
        if (kind == "moved")
            moved.insert(e.integer("actor"));
        else if (kind == "displaced" || kind == "contest_moved" ||
                 kind == "drifted")
            forced.insert(e.integer("actor"));
    }
    std::map<int, const AnimalView *> views;
    for (const auto &a : phase.animals)
        views[a.id] = &a;
    for (const auto &entry : before.items()) {
        const auto &v = entry.items();
        int id = v[0].as_int(), target = v[1].as_int(), x = v[2].as_int(),
            y = v[3].as_int();
        if (!views.count(id) || !views.count(target))
            continue;
        const auto &a = *views.at(id), &mate = *views.at(target);
        ++phase.observer_stamp;
        const auto &rules = *phase.species[a.species].rules;
        bool aligned =
            rules.text("mate_progress_mode", "distance") == "aligned";
        const auto &action = w.animal(id).text("last_action");
        int heading = v[5].as_int();
        if (aligned) {
            if (forced.count(id))
                continue;
            if (turning(action)) {
                if (a.x != x || a.y != y || a.heading == heading)
                    continue;
            } else if (!moved.count(id))
                continue;
        } else if (a.x == x && a.y == y)
            continue;
        if (!a.status[2] || !mate.status[2] || !phase.selected(a, mate.id) ||
            !phase.sees(a, mate.x, mate.y) ||
            (w.species(w.animal(id))
                 .get("reproduction")
                 .flag("require_mutual_visibility") &&
             !w.sees(w.animal(target), w.animal(id))) ||
            (!w.habitat_suitable(w.animal(id), x, y) ||
             !w.habitat_suitable(w.animal(id), a.x, a.y)))
            continue;
        double current = approach_score(a.x, a.y, a.heading, mate, aligned),
               own_before = approach_score(x, y, heading, mate, aligned),
               initial = v[4].number();
        std::string key = std::to_string(id);
        if (!w.state.contains("mate_progress"))
            w.state["mate_progress"] = Value::object();
        auto &ledger = w.state["mate_progress"];
        Value old = ledger.contains(key) ? ledger.at(key)
                                         : array({target, initial, 0.0});
        const auto &row = old.items();
        double best = row[0].as_int() == target
                          ? std::min(row[1].number(), initial)
                          : initial,
               improvement = std::min(best - current, own_before - current),
               credit =
                   std::min(std::max(0.0, improvement) /
                                std::max(1, phase.species[a.species].radius),
                            1.0 - row[2].number());
        ledger[key] =
            array({target, std::min(best, current), row[2].number() + credit});
        if (credit > 0)
            progress_event(result, "mate_progress", id, target,
                           credit * rules.num("mate_progress_reward"),
                           aligned && turning(action) ? "ready_alignment"
                                                      : "ready_approach");
    }
}
void advance_scent(World &w, const Value &dead) {
    const auto &trails = w.config.get("scent_trails");
    if (trails.null() || !trails.flag("enabled"))
        return;
    auto &s = sensory(w)["scent"];
    if (s.null())
        s = Value::array();
    auto &cells = s.items();
    int lifetime = trails.integer("lifetime_steps");
    cells.erase(std::remove_if(cells.begin(), cells.end(),
                               [&](const Value &r) {
                                   return w.tick() - r.items()[1].as_int() >=
                                          lifetime;
                               }),
                cells.end());
    auto names = species_names(w);
    int channels = 2 * int(names.size());
    auto deposit = [&](const Value &a) {
        if (w.blocked(a.integer("x"), a.integer("y")) ||
            w.depth(a.integer("x"), a.integer("y")))
            return;
        int group =
            2 * int(std::find(names.begin(), names.end(), a.text("species")) -
                    names.begin()) +
            (a.text("sex") == "male");
        int key =
            (a.integer("y") * w.width() + a.integer("x")) * channels + group;
        cells.erase(std::remove_if(cells.begin(), cells.end(),
                                   [&](const Value &r) {
                                       return r.items()[0].as_int() == key;
                                   }),
                    cells.end());
        cells.push_back(array({key, w.tick()}));
    };
    for (const auto &a : w.animals())
        deposit(a);
    if (!dead.null())
        for (const auto &a : dead.items())
            deposit(a);
}
std::map<int, std::vector<double>> observe(World &w) {
    ObservationPhase phase(w);
    if (w.social())
        w.social()->prepare(w);
    if (!w.state.get("sensory_state").null()) {
        std::set<int> living;
        for (const auto &animal : phase.animals)
            living.insert(animal.id);
        auto &visual = sensory(w)["visual"].items();
        visual.erase(std::remove_if(visual.begin(), visual.end(),
                                    [&](const Value &row) {
                                        return !living.count(
                                            row.items()[0].as_int());
                                    }),
                     visual.end());
    }
    if (!w.state.get("sensory_state").get("visual").null()) {
        const auto &visual = w.state.at("sensory_state").at("visual").items();
        for (std::size_t index = 0; index < visual.size(); ++index)
            phase.visual_rows[visual[index].items()[0].as_int()] = index;
    }
    std::map<int, std::vector<double>> result;
    for (const auto &a : phase.animals) {
        ++phase.observer_stamp;
        const auto &spec = phase.species[a.species];
        int k = spec.top_k, v = spec.version, h = a.heading,
            radius = spec.limit;
        auto &out = result[a.id];
        out.reserve(64 + 32 * k);
        out = {a.energy / spec.max_energy, a.health / spec.max_health,
               double(directions[h][0]), double(directions[h][1])};
        for (int offset = 0; offset < 4; ++offset) {
            const auto &direction = directions[(h + offset) % 4];
            Point cell{a.x + direction[0], a.y + direction[1]};
            out.push_back(w.has_terrain()
                              ? !w.movement_reason(w.animal(a.id), cell.first,
                                                   cell.second, "move_forward",
                                                   phase.occupant(cell) >= 0)
                                     .empty()
                              : (w.blocked(cell.first, cell.second) ||
                                 phase.occupant(cell) >= 0));
        }
        std::array<std::vector<Target>, 3> selected;
        for (int category = 0; category < 3; ++category) {
            if (spec.brain->contains("gep_scene"))
                selected[category] = {};
            else
                selected[category] =
                    nearest(phase, a,
                            v >= 8 ? phase.relationships[a.species][category]
                                   : phase.targets[category],
                            k, radius);
            for (int slot = 0; slot < k; ++slot) {
                if (slot >= int(selected[category].size())) {
                    auto zero =
                        v >= 5 ? rotate(0.0, 0.0, h) : std::make_pair(0.0, 0.0);
                    out.push_back(zero.first);
                    out.push_back(zero.second);
                    out.insert(out.end(), v >= 7 ? 1 : 2, 0);
                    continue;
                }
                const auto &target = selected[category][slot];
                double dx = double(target.x - a.x) / radius,
                       dy = double(target.y - a.y) / radius;
                if (v >= 5) {
                    auto point = rotate(dx, dy, h);
                    out.push_back(point.first);
                    out.push_back(point.second);
                } else {
                    out.push_back(dx);
                    out.push_back(dy);
                }
                if (v < 7)
                    out.push_back(norm(target.x - a.x, target.y - a.y) /
                                  radius);
                out.push_back(1);
            }
        }
        if (v >= 2) {
            double elevation = w.elevation(a.x, a.y);
            auto flow = w.flow(a.x, a.y);
            auto projected =
                v >= 5 ? rotate(flow.first / 4, flow.second / 4, h)
                       : std::make_pair(flow.first / 4, flow.second / 4);
            out.insert(out.end(), {w.depth(a.x, a.y) / 10, projected.first,
                                   projected.second, elevation / 100});
            for (int offset = 0; offset < 4; ++offset) {
                const auto &d = directions[(h + offset) % 4];
                int x = a.x + d[0], y = a.y + d[1];
                out.push_back(w.depth(x, y) / 10);
                out.push_back((w.elevation(x, y) - elevation) / 100);
            }
        }
        if (v >= 3)
            mating(phase, a, out, v);
        if (v >= 5) {
            Point front{a.x + directions[h][0], a.y + directions[h][1]};
            int target = phase.occupant(front);
            bool attack =
                spec.attack && target >= 0 &&
                can_hunt(w.species(w.animal(a.id)),
                         w.animal(phase.animals[target].id).text("species"),
                         w.species(w.animal(phase.animals[target].id))) &&
                spec.attack_damage > 0;
            bool eat = spec.eat && a.energy < spec.max_energy &&
                       spec.bite_size > 0 &&
                       resource_conversion(w, w.animal(a.id)).number() > 0 &&
                       ((phase.food_cells.count(front) &&
                         resource_allowed(w, w.animal(a.id), front.first,
                                          front.second)) ||
                        (phase.food_cells.count({a.x, a.y}) &&
                         resource_allowed(w, w.animal(a.id), a.x, a.y)));
            if (v < 7 || spec.observe_attack)
                out.push_back(attack);
            if (v < 7 || spec.observe_eat)
                out.push_back(eat);
            if (v < 7 || spec.observe_swim)
                out.push_back(spec.swim &&
                              w.movement_reason(w.animal(a.id), front.first,
                                                front.second, "swim",
                                                phase.occupant(front) >= 0)
                                  .empty());
        }
        if (spec.history_steps)
            history(phase, a, selected, spec.history_steps, k, radius, v, out);
        if (!spec.brain->get("scent_observation").null())
            scent(phase, a, out);
        if (v >= 8) {
            auto mode =
                w.species(w.animal(a.id)).get("habitat").text("mode", "land");
            const auto &direction = directions[h];
            out.insert(out.end(),
                       {w.depth(a.x, a.y) / 10,
                        w.depth(a.x + direction[0], a.y + direction[1]) / 10,
                        double(mode == "aquatic"), double(mode == "flying")});
        }
        if (!spec.brain->get("group_observation").null()) {
            const auto &g = spec.brain->at("group_observation");
            int range = g.integer("radius", 6),
                maximum = g.integer("max_neighbors", 8);
            std::vector<std::pair<std::pair<int, int>, const AnimalView *>>
                peers;
            peers.reserve(maximum);
            for (auto slot : spec.members) {
                const auto &b = phase.animals[slot];
                int dx = b.x - a.x, dy = b.y - a.y, squared = dx * dx + dy * dy;
                const auto key = std::make_pair(squared, b.id);
                if (b.id == a.id || squared > range * range ||
                    (peers.size() == static_cast<std::size_t>(maximum) &&
                     key >= peers.back().first) ||
                    !phase.selected(a, b.id) || !phase.sees(a, b.x, b.y))
                    continue;
                auto position =
                    std::lower_bound(peers.begin(), peers.end(), key,
                                     [](const auto &entry, const auto &value) {
                                         return entry.first < value;
                                     });
                peers.insert(position, {key, &b});
                if (peers.size() > static_cast<std::size_t>(maximum))
                    peers.pop_back();
            }
            if (peers.empty())
                out.insert(out.end(), 8, 0.0);
            else {
                double dx = 0, dy = 0, hx = 0, hy = 0, count = peers.size();
                for (const auto &entry : peers) {
                    const auto &b = *entry.second;
                    dx += b.x - a.x;
                    dy += b.y - a.y;
                    hx += directions[b.heading][0];
                    hy += directions[b.heading][1];
                }
                auto center = rotate(dx / count / range, dy / count / range, h);
                auto heading = rotate(hx / count, hy / count, h);
                const auto &b = *peers.front().second;
                auto nearest = rotate(double(b.x - a.x) / range,
                                      double(b.y - a.y) / range, h);
                out.insert(out.end(),
                           {count / maximum, center.first, center.second,
                            heading.first, heading.second, nearest.first,
                            nearest.second, 1.0});
            }
        }
        if (w.social()) {
            const auto &plan = spec.plan;
            auto social =
                w.social()->observe(w, w.animal(a.id), *spec.brain,
                                    v >= 7 ? &plan->actions : nullptr);
            out.insert(out.end(), social.begin(), social.end());
        }
        if (v == 6)
            out = spec.plan->encode_soft(out);
        if (spec.brain->contains("gep_scene"))
            out = encode_gep_scene(
                w, w.animal(a.id), *spec.brain, out, *spec.plan,
                [&](int x, int y) { return phase.sees(a, x, y); },
                [&](int x, int y) {
                    const int slot = phase.occupant({x, y});
                    // Occupancy stores phase slots; scene lookups require
                    // stable identities, which diverge after deaths or
                    // reordered imports.
                    return slot < 0 ? -1 : phase.animals[slot].id;
                },
                [&](int identity) { return phase.selected(a, identity); },
                [&](const Value &target) {
                    return phase.decisions.eligible(target);
                },
                spec.limit);
    }
    return result;
}
Value world_metrics(World &w) {
    Value population = Value::object();
    for (const auto &s : w.config.at("species").fields())
        population[s.first] = 0;
    for (const auto &a : w.animals())
        population[a.text("species")] =
            population.at(a.text("species")).as_int() + 1;
    // CPython 3.12/3.13 sum preserves its integer prefix and compensates only
    // later float operands. Integer operands in the float phase bypass the
    // correction, so converting every quantity to double changes exact metrics.
    std::int64_t integer_food = 0;
    bool floating_food = false;
    Sum food_sum;
    for (const auto &resource : w.resources()) {
        const auto &quantity = resource.at("quantity");
        if (!floating_food && quantity.integer()) {
            integer_food += quantity.i64();
        } else if (!floating_food) {
            food_sum.value =
                static_cast<double>(integer_food) + quantity.number();
            floating_food = true;
        } else if (quantity.integer()) {
            food_sum.value += quantity.number();
        } else {
            food_sum.add(quantity.number());
        }
    }
    Value food = floating_food ? Value(food_sum.result()) : Value(integer_food);
    Value result = object(
        {{"tick", w.tick()}, {"populations", population}, {"food", food}});
    const auto &old = w.frame.at("metrics");
    for (const auto *key :
         {"deaths", "energy_gained", "kills", "births", "mutations"})
        result[key] = old.at(key);
    return result;
}
} // namespace wtfcore
