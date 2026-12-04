#include "preference_contests.hpp"
#include "feeding.hpp"
#include <algorithm>
#include <cmath>
namespace wtfcore {
namespace {
Value number(const Value &v, const char *key, Value fallback) {
    return v.contains(key) ? v.at(key) : fallback;
}
CellPosition position(const Value &a) {
    return {a.integer("x"), a.integer("y")};
}
const int dxs[] = {0, 1, 0, -1}, dys[] = {-1, 0, 1, 0};
bool move(const std::string &a) {
    return a == "move_forward" || a == "move_backward" || a == "strafe_left" ||
           a == "strafe_right" || a == "swim";
}
Value location(const Value &a) { return array({a.at("x"), a.at("y")}); }
Value ev(const std::string &kind, int actor, int target = -1,
         Value amount = 0.0, const std::string &cause = "", Value pos = {}) {
    return object({{"kind", kind},
                   {"actor", actor},
                   {"target", target},
                   {"amount", amount},
                   {"cause", cause},
                   {"mate", -1},
                   {"position", pos}});
}
std::optional<CellPosition> food_patch(World &w, const Value &a) {
    const auto &b = w.body(a);
    const auto &s = w.species(a);
    if (!eats_resources(s) || a.num("energy") >= b.num("max_energy") ||
        b.num("bite_size") <= 0 || resource_conversion(w, a).number() <= 0)
        return {};
    int h = a.integer("heading"), x = a.integer("x"), y = a.integer("y");
    for (auto p : {CellPosition{x, y}, CellPosition{x + dxs[h], y + dys[h]}})
        if (resource_allowed(w, a, p.first, p.second))
            for (const auto &r : w.resources())
                if (position(r) == p && r.num("quantity") > 0)
                    return p;
    return {};
}
} // namespace
bool preference_enabled(const Value &s) {
    const auto &r = s.get("competition");
    return r.flag("enabled") && r.text("mode", "challenge") == "preference";
}
std::vector<double> preference_scores(const std::vector<double> &v,
                                      bool probabilities, double temperature,
                                      const std::vector<bool> &mask) {
    if ((!mask.empty() && mask.size() != v.size()) || v.empty() ||
        !std::isfinite(temperature) || temperature <= 0)
        throw std::runtime_error("Invalid contest scores");
    for (double x : v)
        if (!std::isfinite(x))
            throw std::runtime_error("Nonfinite contest scores");
    if (probabilities && temperature == 1 && mask.empty())
        return v;
    std::vector<double> values = v;
    double peak = -INFINITY;
    for (std::size_t i = 0; i < v.size(); ++i) {
        values[i] = (!mask.empty() && !mask[i]) ? -INFINITY
                    : probabilities ? (v[i] > 0 ? std::log(v[i]) : -INFINITY)
                                    : v[i];
        peak = std::max(peak, values[i]);
    }
    if (!std::isfinite(peak))
        throw std::runtime_error("No supported contest action");
    double total = 0;
    for (auto &x : values) {
        x = std::exp((x - peak) / temperature);
        total += x;
    }
    for (auto &x : values)
        x /= total;
    return values;
}
std::vector<double> decision_preferences(Controller &b,
                                         const std::vector<double> &o, double t,
                                         bool random) {
    if (random)
        return std::vector<double>(b.actions().size(),
                                   1.0 / b.actions().size());
    auto d = b.diagnostics(o, false);
    bool p = d.contains("action_probabilities");
    const auto &rows = d.at(p ? "action_probabilities" : "action_values");
    std::vector<double> raw;
    std::vector<bool> mask;
    for (const auto &a : b.actions()) {
        raw.push_back(rows.at(a).number());
        if (!p && d.contains("action_mask"))
            mask.push_back(d.at("action_mask").at(a).boolean());
    }
    return preference_scores(raw, p, t, mask);
}
PreferenceContests::PreferenceContests(World &w,
                                       const std::map<int, std::string> &a,
                                       const std::map<int, double> &s)
    : world_(w), actions_(a), scores_(s) {
    std::size_t required = 0;
    for (const auto &animal : w.animals())
        if (preference_enabled(w.species(animal))) {
            ++required;
            int id = animal.integer("id");
            auto it = s.find(id);
            if (it == s.end() || !std::isfinite(it->second) || it->second < 0 ||
                it->second > 1)
                throw std::runtime_error(
                    "Preference mode needs finite selected-action scores");
            if (move(a.at(id)))
                destinations_.push_back(
                    {id, w.movement_destination(animal, a.at(id))});
        }
    if (required != s.size())
        throw std::runtime_error("Unexpected preference score identity");
}
int PreferenceContests::fight(int l, int r, Value &events,
                              const std::string &kind) {
    auto &left = world_.animal(l);
    auto &right = world_.animal(r);
    const auto &rules = world_.species(left).at("competition");
    Value cost = number(rules, "energy_cost", 1.0);
    if (engaged_.count(l) || engaged_.count(r) ||
        std::min(scores_.at(l), scores_.at(r)) <=
            rules.num("preference_threshold", 0.5) ||
        std::min(left.num("energy"), right.num("energy")) <= cost.number() ||
        std::min(left.num("health"), right.num("health")) <= 0 ||
        !world_.habitat_suitable(left, left.integer("x"), left.integer("y")) ||
        !world_.habitat_suitable(right, right.integer("x"), right.integer("y")))
        return -1;
    engaged_.insert(l);
    engaged_.insert(r);
    world_.terrain_charge(left, cost, events, "competition_attempt");
    world_.terrain_charge(right, cost, events, "competition_attempt");
    auto strength = [&](const Value &a) {
        const auto &b = world_.body(a);
        return a.num("health") / b.num("max_health") +
               a.num("energy") / b.num("max_energy");
    };
    double ls = strength(left), rs = strength(right);
    int win = ls > rs   ? l
              : rs > ls ? r
                        : (world_.rng.below(2) ? r : l),
        lose = win == l ? r : l;
    auto &w = world_.animal(win);
    auto &loser = world_.animal(lose);
    Value damage =
        minimum(loser.at("health"),
                world_.combat_damage(w, number(rules, "damage", 5.0)));
    loser["health"] = subtract(loser.at("health"), damage);
    events.push(ev("contest_won", win, lose, damage, kind, location(w)));
    events.push(ev("contest_lost", lose, win, damage, kind, location(loser)));
    if (damage.number() != 0) {
        events.push(ev("damage_dealt", win, lose, damage, "competition"));
        events.push(ev("damage_taken", lose, win, damage, "competition"));
    }
    if (loser.num("health") <= 0)
        deaths.insert(lose);
    return win;
}
int PreferenceContests::winner(std::vector<int> ids, Value &e,
                               const std::string &kind) {
    std::sort(ids.begin(), ids.end(), [&](int a, int b) {
        return scores_.at(a) > scores_.at(b) ||
               (scores_.at(a) == scores_.at(b) && a < b);
    });
    if (ids.size() == 1)
        return ids[0];
    int won = fight(ids[0], ids[1], e, kind);
    if (won >= 0)
        return won;
    std::vector<int> best;
    for (int id : ids)
        if (scores_.at(id) == scores_.at(ids[0]))
            best.push_back(id);
    return best.size() == 1 ? best[0] : best[world_.rng.below(best.size())];
}
std::vector<int> PreferenceContests::claimants(const std::vector<int> &ids,
                                               Value &e) {
    std::vector<std::vector<int>> groups;
    std::vector<std::pair<std::string, int>> names;
    for (int id : ids) {
        const auto &a = world_.animal(id);
        auto key = scores_.count(id) && world_.species(a)
                                            .at("competition")
                                            .flag("blocked_path", true)
                       ? std::make_pair(a.text("species"), -1)
                       : std::make_pair(std::string{}, id);
        auto it = std::find(names.begin(), names.end(), key);
        if (it == names.end()) {
            names.push_back(key);
            groups.push_back({id});
        } else
            groups[it - names.begin()].push_back(id);
    }
    std::vector<int> result;
    for (auto &g : groups) {
        if (g.size() > 1) {
            handled_.insert(g.begin(), g.end());
            result.push_back(winner(g, e, "blocked_path"));
        } else
            result.push_back(g[0]);
    }
    return result;
}
bool PreferenceContests::yield(int mover_id, int resident_id,
                               CellPosition destination, Value &events,
                               std::map<CellPosition, int> &positions,
                               std::set<CellPosition> &occupied) {
    auto &mover = world_.animal(mover_id);
    auto &resident = world_.animal(resident_id);
    const auto &action = actions_.at(mover_id);
    bool present = occupied.erase(destination) > 0;
    auto reason = world_.movement_block_reason(
        mover, destination.first, destination.second, action, &occupied);
    if (present)
        occupied.insert(destination);
    if (!reason.empty())
        return false;
    std::optional<CellPosition> retreat;
    double cost = 0;
    if (resident.num("health") > 0) {
        std::vector<CellPosition> choices;
        for (int i = 0; i < 4; ++i)
            choices.push_back({resident.integer("x") + dxs[i],
                               resident.integer("y") + dys[i]});
        auto distance = [&](CellPosition p) {
            int dx = p.first - mover.integer("x"),
                dy = p.second - mover.integer("y");
            return dx * dx + dy * dy;
        };
        std::sort(choices.begin(), choices.end(), [&](auto a, auto b) {
            return distance(a) > distance(b) ||
                   (distance(a) == distance(b) && a < b);
        });
        for (auto cell : choices) {
            if (!world_.habitat_suitable(resident, cell.first, cell.second) ||
                !world_
                     .movement_block_reason(resident, cell.first, cell.second,
                                            "move_forward", &occupied)
                     .empty())
                continue;
            double charge =
                world_.body(resident).num("movement_cost") *
                    habitat_movement_multiplier(world_.species(resident)) +
                world_
                    .terrain_move_cost(resident, cell.first, cell.second,
                                       "move_forward")
                    .number();
            if (charge >= resident.num("energy"))
                continue;
            retreat = cell;
            cost = charge;
            break;
        }
        if (!retreat)
            return false;
    }
    if (retreat) {
        world_.terrain_charge(resident, cost, events, "competition_movement");
        positions.erase(position(resident));
        occupied.erase(position(resident));
        resident["x"] = retreat->first;
        resident["y"] = retreat->second;
        positions[*retreat] = resident_id;
        occupied.insert(*retreat);
        events.push(
            ev("displaced", resident_id, -1, 0.0, "yield", location(resident)));
    }
    world_.terrain_charge(mover,
                          world_.terrain_move_cost(mover, destination.first,
                                                   destination.second, action),
                          events, "competition_movement");
    positions.erase(position(mover));
    occupied.erase(position(mover));
    mover["x"] = destination.first;
    mover["y"] = destination.second;
    positions[destination] = mover_id;
    occupied.insert(destination);
    auto &es = events.items();
    es.erase(std::remove_if(es.begin(), es.end(),
                            [&](const Value &e) {
                                return e.integer("actor") == mover_id &&
                                       e.text("kind") == "movement_blocked";
                            }),
             es.end());
    events.push(
        ev("moved", mover_id, -1, 0.0, action == "move_forward" ? "" : action));
    return true;
}
std::vector<int> PreferenceContests::finish(Value &events) {
    std::map<CellPosition, int> positions;
    std::set<CellPosition> occupied;
    for (const auto &a : world_.animals())
        if (a.num("health") > 0) {
            positions[position(a)] = a.integer("id");
            occupied.insert(position(a));
        }
    std::set<int> moved;
    for (const auto &e : events.items())
        if (e.text("kind") == "moved")
            moved.insert(e.integer("actor"));
    for (const auto &[id, dest] : destinations_) {
        if (moved.count(id) || handled_.count(id) || engaged_.count(id))
            continue;
        auto &m = world_.animal(id);
        if (m.num("health") <= 0 ||
            world_.movement_destination(m, actions_.at(id)) != dest ||
            !world_.species(m).at("competition").flag("blocked_path", true))
            continue;
        auto found = positions.find(dest);
        int target = found == positions.end() ? -1 : found->second;
        if (target < 0 ||
            world_.animal(target).text("species") != m.text("species") ||
            engaged_.count(target))
            continue;
        bool present = occupied.erase(dest) > 0;
        auto reason = world_.movement_block_reason(m, dest.first, dest.second,
                                                   actions_.at(id), &occupied);
        if (present)
            occupied.insert(dest);
        if (!reason.empty())
            continue;
        int win = winner({id, target}, events, "blocked_path");
        handled_.insert(id);
        for (int candidate : {id, target})
            if (world_.animal(candidate).num("health") <= 0) {
                auto cell = position(world_.animal(candidate));
                positions.erase(cell);
                occupied.erase(cell);
            }
        if (win == id)
            yield(id, target, dest, events, positions, occupied);
    }
    struct Group {
        std::string species;
        CellPosition patch;
        std::vector<int> ids;
    };
    std::vector<Group> groups;
    for (const auto &a : world_.animals()) {
        int id = a.integer("id");
        if (!scores_.count(id) || a.num("health") <= 0 ||
            actions_.at(id) != "eat" ||
            !world_.species(a).at("competition").flag("food", true))
            continue;
        auto patch = food_patch(world_, a);
        if (!patch)
            continue;
        auto it =
            std::find_if(groups.begin(), groups.end(), [&](const Group &g) {
                return g.species == a.text("species") && g.patch == *patch;
            });
        if (it == groups.end())
            groups.push_back({a.text("species"), *patch, {id}});
        else
            it->ids.push_back(id);
    }
    std::vector<int> priority;
    for (const auto &g : groups) {
        if (g.ids.size() < 2)
            continue;
        double demand = 0;
        for (int id : g.ids) {
            const auto &a = world_.animal(id);
            const auto &b = world_.body(a);
            demand += std::min(b.num("bite_size"),
                               (b.num("max_energy") - a.num("energy")) /
                                   resource_conversion(world_, a).number());
        }
        for (const auto &r : world_.resources())
            if (position(r) == g.patch && r.num("quantity") < demand) {
                priority.push_back(winner(g.ids, events, "food"));
                break;
            }
    }
    return priority;
}
} // namespace wtfcore
