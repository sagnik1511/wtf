#include "gep_scene.hpp"
#include "feeding.hpp"
#include <array>
#include <cmath>
#include <set>
namespace wtfcore {
namespace {
constexpr int DX[] = {0, 1, 0, -1};
constexpr int DY[] = {-1, 0, 1, 0};
const std::vector<std::string> roles = {"Food", "Edible animal", "Threat",
                                        "Peer", "Mate",          "Competition"};
double saturation(double value, double scale) {
    return value / (value + scale);
}
bool allows(const Value &spec, const std::string &action) {
    for (const auto &entry : spec.at("allowed_actions").items())
        if (entry.str() == action)
            return true;
    return false;
}
} // namespace
std::vector<std::string> gep_scene_names(const Value &config) {
    const auto &rules = config.at("gep_scene");
    if (!std::holds_alternative<Value::ObjectPtr>(rules.data))
        throw std::runtime_error("Invalid GEP scene contract");
    for (const auto &[key, unused] : rules.fields()) {
        (void)unused;
        if (key != "species" && key != "distance_bands" &&
            key != "movement_directions" && key != "abundance_scale")
            throw std::runtime_error("Unknown GEP scene field");
    }
    auto integer = [&](const std::string &key, int fallback) {
        const auto &value = rules.get(key);
        if (value.null())
            return fallback;
        if (!std::holds_alternative<std::int64_t>(value.data) &&
            !std::holds_alternative<std::uint64_t>(value.data))
            throw std::runtime_error("Invalid GEP scene integer");
        return value.as_int();
    };
    int bands = integer("distance_bands", 2),
        directions = integer("movement_directions", 4);
    double scale = rules.num("abundance_scale", 2);
    if (!rules.at("species").is_array() || !rules.at("species").array_size() ||
        bands < 1 || bands > 4 || (directions != 4 && directions != 8) ||
        !std::isfinite(scale) || scale < .000001 || scale > 1000 ||
        std::holds_alternative<bool>(rules.get("abundance_scale").data))
        throw std::runtime_error(
            "Invalid GEP scene dimensions or abundance scale");
    std::set<std::string> distinct;
    for (const auto &name : rules.at("species").items())
        if (!std::holds_alternative<std::string>(name.data) ||
            name.str().empty() || !distinct.insert(name.str()).second)
            throw std::runtime_error("Invalid GEP scene species order");
    if (9 + 6 * directions + 18 + distinct.size() * bands +
            (config.get("scent_observation").null() ? 0 : 4) >
        4096)
        throw std::runtime_error("GEP scene is too wide");
    std::vector<std::string> names = {
        "Hunger",      "Health",       "Maturity",   "Cooldown", "Self ready",
        "Water depth", "Flow forward", "Flow right", "Elevation"};
    std::vector<std::string> sides =
        rules.integer("movement_directions", 4) == 4
            ? std::vector<std::string>{"front", "right", "back", "left"}
            : std::vector<std::string>{"front",      "front-right", "right",
                                       "back-right", "back",        "back-left",
                                       "left",       "front-left"};
    for (const auto &side : sides)
        for (const auto *part :
             {"passable", "effort", "habitat danger", "peer blocker",
              "edible blocker", "threat blocker"})
            names.push_back("Move " + side + " " + part);
    for (const auto &role : roles)
        for (const auto *part : {"forward", "right", "pressure"})
            names.push_back(role + " role " + part);
    for (const auto &name : rules.at("species").items())
        for (int band = 0; band < rules.integer("distance_bands", 2); ++band)
            names.push_back("Species " + name.str() + " band " +
                            std::to_string(band + 1) + " density");
    if (!config.get("scent_observation").null())
        for (const auto *part :
             {"direction forward", "direction right", "strength", "freshness"})
            names.push_back(std::string("Scent ") + part);
    return names;
}
std::vector<double> encode_gep_scene(
    World &world, const Value &animal, const Value &config,
    const std::vector<double> &basis, const ObservationLayout &layout,
    const std::function<bool(int, int)> &visible,
    const std::function<int(int, int)> &occupant,
    const std::function<bool(int)> &selected,
    const std::function<bool(const Value &)> &eligible, int sight_limit) {
    const auto &rules = config.at("gep_scene");
    const auto &body = world.body(animal), &spec = world.species(animal);
    auto value = [&](const std::string &name) {
        return basis.at(layout.index(name));
    };
    int x = animal.integer("x"), y = animal.integer("y"),
        h = animal.integer("heading");
    int limit = std::max(1, sight_limit),
        bands = rules.integer("distance_bands", 2);
    double scale = rules.num("abundance_scale", 2),
           source_depth = world.depth(x, y);
    std::vector<double> out = {
        1 - value("Energy"),   value("Health"),     value("Maturity"),
        value("Cooldown"),     value("Self ready"), value("Water depth"),
        value("Flow forward"), value("Flow right"), value("Elevation")};
    std::vector<std::pair<int, int>> offsets =
        rules.integer("movement_directions", 4) == 4
            ? std::vector<std::pair<int, int>>{{1, 0}, {0, 1}, {-1, 0}, {0, -1}}
            : std::vector<std::pair<int, int>>{{1, 0},  {1, 1},  {0, 1},
                                               {-1, 1}, {-1, 0}, {-1, -1},
                                               {0, -1}, {1, -1}};
    int rx = DX[(h + 1) % 4], ry = DY[(h + 1) % 4];
    auto mode = habitat_mode(spec);
    for (const auto &[f, r] : offsets) {
        int tx = x + f * DX[h] + r * rx, ty = y + f * DY[h] + r * ry;
        double wet = world.depth(tx, ty);
        std::string action =
            mode == "land" && (source_depth || wet) && allows(spec, "swim")
                ? "swim"
                : "move_forward";
        auto free = [&](int px, int py) {
            return world
                .movement_reason(animal, px, py, action, occupant(px, py) >= 0)
                .empty();
        };
        bool passable = free(tx, ty);
        if (f && r)
            passable = passable && (free(x + f * DX[h], y + f * DY[h]) ||
                                    free(x + r * rx, y + r * ry));
        double effort =
            body.num("movement_cost") * habitat_movement_multiplier(spec) +
            world.terrain_move_cost(animal, tx, ty, action).number();
        double danger = 0;
        if (mode == "aquatic" && !wet) {
            effort += spec.get("habitat").num("dry_energy_cost", 2);
            danger = spec.get("habitat").num("dry_damage", 1) /
                     body.num("max_health");
        } else if (mode == "land" && wet)
            danger = wet / 10;
        int id = occupant(tx, ty);
        const Value *target = id >= 0 && selected(id) && visible(tx, ty)
                                  ? &world.animal(id)
                                  : nullptr;
        out.insert(out.end(),
                   {double(passable),
                    std::min(1.0, effort / body.num("max_energy")),
                    std::min(1.0, danger),
                    double(target &&
                           target->text("species") == animal.text("species")),
                    double(target && can_hunt(spec, target->text("species"),
                                              world.species(*target))),
                    double(target && is_threat(spec, target->text("species"),
                                               world.species(*target)))});
    }
    std::array<std::array<double, 3>, 6> totals{};
    std::vector<std::vector<double>> density(rules.at("species").items().size(),
                                             std::vector<double>(bands));
    auto contribute = [&](int role, int px, int py, double amount = 1.0) {
        int dx = px - x, dy = py - y;
        double distance = std::sqrt(double(dx * dx + dy * dy));
        double weight = amount / (1.0 + distance / limit);
        auto &row = totals[role];
        if (distance) {
            row[0] += weight * (dx * DX[h] + dy * DY[h]) / distance;
            row[1] += weight * (dx * rx + dy * ry) / distance;
        }
        row[2] += weight;
    };
    std::vector<const Value *> nearby;
    for (const auto &target : world.animals())
        if (target.integer("id") != animal.integer("id") &&
            selected(target.integer("id")) &&
            std::abs(target.integer("x") - x) <= limit &&
            std::abs(target.integer("y") - y) <= limit &&
            visible(target.integer("x"), target.integer("y")))
            nearby.push_back(&target);
    std::sort(nearby.begin(), nearby.end(), [](const Value *a, const Value *b) {
        return a->integer("id") < b->integer("id");
    });
    for (const auto *target : nearby) {
        int tx = target->integer("x"), ty = target->integer("y"), dx = tx - x,
            dy = ty - y;
        double distance = std::sqrt(double(dx * dx + dy * dy));
        std::size_t group = 0;
        while (group < rules.at("species").items().size() &&
               rules.at("species").items()[group].str() !=
                   target->text("species"))
            ++group;
        if (group < density.size())
            for (int band = 0; band < bands; ++band) {
                double membership =
                    bands == 1
                        ? 1
                        : std::max(
                              0.0,
                              1.0 -
                                  std::abs(
                                      std::max(0.0, std::min(1.0, distance /
                                                                      limit)) *
                                          (bands - 1) -
                                      band));
                density[group][band] += membership;
            }
        if (can_hunt(spec, target->text("species"), world.species(*target)))
            contribute(1, tx, ty);
        if (is_threat(spec, target->text("species"), world.species(*target)))
            contribute(2, tx, ty);
        if (target->text("species") == animal.text("species")) {
            contribute(3, tx, ty);
            if (target->text("sex") != animal.text("sex") && eligible(*target))
                contribute(4, tx, ty);
            if (spec.get("competition").flag("enabled"))
                contribute(5, tx, ty);
        }
    }
    for (const auto &resource : world.resources()) {
        int px = resource.integer("x"), py = resource.integer("y");
        if (std::abs(px - x) <= limit && std::abs(py - y) <= limit &&
            resource.num("quantity") > 0 &&
            resource_allowed(world, animal, px, py) && visible(px, py)) {
            const auto &capacity =
                world.depth(px, py) &&
                        !world.config.get("aquatic_resources").null()
                    ? world.config.at("aquatic_resources")
                    : world.config.at("resources");
            contribute(0, px, py,
                       std::min(1.0, resource.num("quantity") /
                                         capacity.num("capacity_per_patch")));
        }
    }
    for (const auto &row : totals)
        out.insert(out.end(),
                   {row[2] ? row[0] / row[2] : 0, row[2] ? row[1] / row[2] : 0,
                    saturation(row[2], scale)});
    for (const auto &group : density)
        for (double amount : group)
            out.push_back(saturation(amount, scale));
    if (!config.get("scent_observation").null()) {
        std::vector<std::size_t> channels;
        for (std::size_t i = 0; i < layout.names.size(); ++i)
            if (layout.names[i].compare(0, 6, "Scent ") == 0)
                channels.push_back(i);
        double f = 0, r = 0, fresh = 0, total = 0, strength = 0;
        for (std::size_t i = 0; i < channels.size(); i += 4) {
            double amount = basis.at(channels.at(i + 2));
            f += basis.at(channels[i]) * amount;
            r += basis.at(channels[i + 1]) * amount;
            fresh += basis.at(channels[i + 3]) * amount;
            strength = std::max(strength, amount);
            total += amount;
        }
        out.insert(out.end(), {total ? f / total : 0, total ? r / total : 0,
                               strength, total ? fresh / total : 0});
    }
    return out;
}
} // namespace wtfcore
