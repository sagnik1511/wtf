#include "gep_policy.hpp"
#include "gep_scene.hpp"
#include <map>
#include <queue>
#include <regex>
#include <tuple>
namespace wtfcore {
namespace {
struct Rules {
    int capacity = 128, shared_capacity = 512, neighbors = 5,
        return_horizon = 16, diagnostics_matches = 3;
    double bandwidth = 0.35, merge_distance = 0.08, recency_half_life = 2000,
           personal_weight = 1, species_weight = 1, significance_weight = 2,
           novelty_weight = 1, evidence_weight = 0.25, recency_weight = 0.25;
    std::string metric = "weighted_euclidean";
    Value group_weights;
    explicit Rules(const Value &config) {
        const auto &r = config.get("gep");
        const std::set<std::string> groups = {"internal", "food",      "threat",
                                              "mating",   "geography", "scent",
                                              "neighbors"};
        const std::map<std::string, std::tuple<double, double, bool>> bounds = {
            {"capacity", {1, 4096, true}},
            {"shared_capacity", {1, 16384, true}},
            {"neighbors", {1, 64, true}},
            {"return_horizon", {1, 128, true}},
            {"diagnostics_matches", {0, 5, true}},
            {"bandwidth", {0.000001, 10, false}},
            {"merge_distance", {0, 2, false}},
            {"recency_half_life", {1, 1000000000, false}},
            {"personal_weight", {0, 100, false}},
            {"species_weight", {0, 100, false}},
            {"significance_weight", {0, 100, false}},
            {"novelty_weight", {0, 100, false}},
            {"evidence_weight", {0, 100, false}},
            {"recency_weight", {0, 100, false}}};
        if (config.contains("gep")) {
            if (r.null() || !std::holds_alternative<Value::ObjectPtr>(r.data))
                throw std::runtime_error("Invalid GEP settings");
            for (const auto &[key, value] : r.fields()) {
                if (key == "metric" || key == "group_weights")
                    continue;
                auto found = bounds.find(key);
                if (found == bounds.end())
                    throw std::runtime_error("Unknown GEP setting");
                auto [low, high, integer] = found->second;
                if (std::holds_alternative<bool>(value.data) ||
                    !std::isfinite(value.number()) || value.number() < low ||
                    value.number() > high || (integer && !value.integer()))
                    throw std::runtime_error("Invalid GEP setting");
            }
        }
        capacity = r.integer("capacity", capacity);
        shared_capacity = r.integer("shared_capacity", shared_capacity);
        neighbors = r.integer("neighbors", neighbors);
        return_horizon = r.integer("return_horizon", return_horizon);
        diagnostics_matches =
            r.integer("diagnostics_matches", diagnostics_matches);
        bandwidth = r.num("bandwidth", bandwidth);
        merge_distance = r.num("merge_distance", merge_distance);
        recency_half_life = r.num("recency_half_life", recency_half_life);
        personal_weight = r.num("personal_weight", personal_weight);
        species_weight = r.num("species_weight", species_weight);
        significance_weight = r.num("significance_weight", significance_weight);
        novelty_weight = r.num("novelty_weight", novelty_weight);
        evidence_weight = r.num("evidence_weight", evidence_weight);
        recency_weight = r.num("recency_weight", recency_weight);
        metric = r.text("metric", metric);
        group_weights = r.get("group_weights");
        if (!group_weights.null()) {
            if (!std::holds_alternative<Value::ObjectPtr>(group_weights.data))
                throw std::runtime_error("Invalid GEP group weights");
            for (const auto &[key, value] : group_weights.fields())
                if (!groups.count(key) ||
                    std::holds_alternative<bool>(value.data) ||
                    !std::isfinite(value.number()) || value.number() < 0 ||
                    value.number() > 100)
                    throw std::runtime_error("Invalid GEP group weights");
        }
        bool positive = false;
        for (const auto &name : groups)
            positive = positive || group_weights.num(name, 1) > 0;
        if (capacity < 1 || capacity > 4096 || shared_capacity < 1 ||
            shared_capacity > 16384 || neighbors < 1 || neighbors > 64 ||
            return_horizon < 1 || return_horizon > 128 ||
            diagnostics_matches < 0 || diagnostics_matches > 5 ||
            bandwidth <= 0 || recency_half_life <= 0 || !positive ||
            personal_weight + species_weight <= 0 ||
            (metric != "weighted_euclidean" && metric != "cosine" &&
             metric != "hybrid"))
            throw std::runtime_error("Invalid GEP settings");
    }
};
bool starts(const std::string &value, const std::string &prefix) {
    return value.rfind(prefix, 0) == 0;
}
std::string group(const std::string &name) {
    if (starts(name, "Species ") || starts(name, "Peer "))
        return "neighbors";
    if (starts(name, "Scent "))
        return "scent";
    if (name == "Energy" || name == "Hunger" || name == "Health")
        return "internal";
    for (auto prefix : {"Food ", "Prey ", "Edible animal ", "Eat ", "Attack "})
        if (starts(name, prefix))
            return "food";
    if (starts(name, "Predator ") || starts(name, "Threat "))
        return "threat";
    for (auto prefix : {"Mate ", "Pair ", "Self ", "Consenting "})
        if (starts(name, prefix))
            return "mating";
    if (name == "Sex" || name == "Maturity" || name == "Cooldown")
        return "mating";
    return "geography";
}
struct Operation {
    std::string kind;
    std::vector<std::vector<std::size_t>> indices;
};
struct Projection {
    std::shared_ptr<const ObservationLayout> layout;
    std::vector<std::string> names;
    std::size_t input_width = 0;
    std::vector<Operation> operations;
    explicit Projection(const Value &config)
        : layout(shared_observation_layout(config)) {
        input_width = layout->width();
        if (config.contains("gep_scene")) {
            names = gep_scene_names(config);
            input_width = names.size();
            for (std::size_t i = 0; i < names.size(); ++i)
                operations.push_back({"copy", {{i}}});
            return;
        }
        if (layout->version != 7 && layout->version != 8)
            throw std::runtime_error("GEP requires V7 or V8 observations");
        const std::regex target("^(Food|Prey|Predator|Edible animal|Threat) "
                                "([0-9]+) (forward|right|present)$");
        std::map<std::string, std::map<int, std::map<std::string, std::size_t>>>
            targets;
        std::vector<std::size_t> scent;
        for (std::size_t i = 0; i < layout->physical_width; ++i) {
            std::smatch match;
            const auto &name = layout->names[i];
            if (std::regex_match(name, match, target))
                targets[match[1]][std::stoi(match[2])][match[3]] = i;
            else if (starts(name, "Scent "))
                scent.push_back(i);
        }
        std::set<std::string> seen;
        for (std::size_t i = 0; i < layout->physical_width; ++i) {
            const auto &name = layout->names[i];
            if (name == "Heading x" || name == "Heading y" ||
                name.find(" track ") != std::string::npos)
                continue;
            std::smatch match;
            if (std::regex_match(name, match, target)) {
                std::string category = match[1];
                if (!seen.insert(category).second)
                    continue;
                Operation op;
                op.kind = "target";
                for (const auto &[slot, indices] : targets.at(category)) {
                    (void)slot;
                    op.indices.push_back({indices.at("forward"),
                                          indices.at("right"),
                                          indices.at("present")});
                }
                for (auto part :
                     {"direction forward", "direction right", "pressure"})
                    names.push_back(category + " " + part);
                operations.push_back(std::move(op));
            } else if (starts(name, "Scent ")) {
                if (!seen.insert("scent").second)
                    continue;
                for (auto part : {"direction forward", "direction right",
                                  "strength", "freshness"})
                    names.push_back(std::string("Scent ") + part);
                operations.push_back({"scent", {scent}});
            } else {
                names.push_back(name == "Energy" ? "Hunger" : name);
                operations.push_back(
                    {name == "Energy" ? "hunger" : "copy", {{i}}});
            }
        }
    }
    std::vector<double> compact(const std::vector<double> &o) const {
        if (o.size() != input_width ||
            std::any_of(o.begin(), o.end(),
                        [](double v) { return !std::isfinite(v); }))
            throw std::runtime_error(
                "Invalid GEP observation width or non-finite value");
        std::vector<double> out;
        out.reserve(names.size());
        for (const auto &op : operations) {
            if (op.kind == "copy" || op.kind == "hunger") {
                double value = o[op.indices[0][0]];
                out.push_back(op.kind == "hunger" ? 1.0 - value : value);
            } else if (op.kind == "target") {
                double forward = 0, right = 0, total = 0, absent = 1;
                for (const auto &index : op.indices) {
                    double f = o[index[0]], r = o[index[1]],
                           distance = std::sqrt(f * f + r * r),
                           pressure = std::clamp(o[index[2]], 0.0, 1.0) /
                                      (1.0 + distance);
                    absent *= 1.0 - pressure;
                    if (distance) {
                        forward += pressure * f / distance;
                        right += pressure * r / distance;
                    }
                    total += pressure;
                }
                out.push_back(total ? forward / total : 0.0);
                out.push_back(total ? right / total : 0.0);
                out.push_back(1.0 - absent);
            } else {
                double forward = 0, right = 0, freshness = 0, total = 0,
                       strength = 0;
                const auto &ix = op.indices[0];
                for (std::size_t i = 0; i < ix.size(); i += 4) {
                    double value = std::clamp(o[ix[i + 2]], 0.0, 1.0);
                    forward += o[ix[i]] * value;
                    right += o[ix[i + 1]] * value;
                    freshness += o[ix[i + 3]] * value;
                    strength = std::max(strength, value);
                    total += value;
                }
                out.push_back(total ? forward / total : 0.0);
                out.push_back(total ? right / total : 0.0);
                out.push_back(strength);
                out.push_back(total ? freshness / total : 0.0);
            }
        }
        return out;
    }
};
struct Case {
    std::vector<double> state;
    std::string action, owner;
    std::int64_t count = 1, last_seen = 0;
    double mean_return = 0, m2 = 0, significance = 0;
    Value value() const {
        return object({{"state", values(state)},
                       {"action", action},
                       {"count", count},
                       {"mean_return", mean_return},
                       {"m2", m2},
                       {"last_seen", last_seen},
                       {"significance", significance},
                       {"owner", owner}});
    }
};
bool same_case(const Case &a, const Case &b) {
    return a.state == b.state && a.action == b.action && a.owner == b.owner &&
           a.count == b.count && a.mean_return == b.mean_return &&
           a.m2 == b.m2 && a.significance == b.significance;
}
} // namespace
struct GEPMemory::Impl {
    Value config;
    Rules rules;
    Projection projection;
    std::vector<double> weights;
    std::vector<Case> rows;
    std::map<std::string, std::vector<std::size_t>> action_rows;
    int capacity;
    std::int64_t clock = 0;
    Impl(const Value &c, int cap, const Value &state)
        : config(c), rules(c), projection(c),
          capacity(cap < 0 ? rules.capacity : cap) {
        if (capacity < 1 || capacity > 16384)
            throw std::runtime_error("Invalid GEP memory capacity");
        std::map<std::string, int> group_counts;
        for (const auto &name : projection.names)
            ++group_counts[group(name)];
        // Configurable vector widths do not change a group's total influence.
        for (const auto &name : projection.names)
            weights.push_back(rules.group_weights.num(group(name), 1.0) /
                              group_counts.at(group(name)));
        if (std::none_of(weights.begin(), weights.end(),
                         [](double value) { return value > 0; }))
            throw std::runtime_error(
                "GEP requires a weighted available feature");
        if (state.null())
            return;
        if (state.fields().size() != 2 || !state.contains("clock") ||
            !state.contains("rows"))
            throw std::runtime_error("Invalid GEP memory envelope");
        if (!state.at("clock").integer())
            throw std::runtime_error("Invalid GEP clock");
        clock = state.at("clock").i64();
        if (clock < 0 || clock > 4503599627370496LL ||
            state.at("rows").items().size() >
                static_cast<std::size_t>(capacity))
            throw std::runtime_error("Invalid GEP memory capacity or clock");
        for (const auto &row : state.at("rows").items()) {
            if (row.fields().size() != 8)
                throw std::runtime_error("Invalid GEP prototype");
            Case item;
            item.state = numbers(row.at("state"));
            item.action = row.at("action").str();
            item.owner = row.at("owner").str();
            if (!row.at("count").integer() || !row.at("last_seen").integer())
                throw std::runtime_error("Invalid GEP integer statistics");
            item.count = row.at("count").i64();
            item.last_seen = row.at("last_seen").i64();
            item.mean_return = row.num("mean_return");
            item.m2 = row.num("m2");
            item.significance = row.num("significance");
            if (item.state.size() != projection.names.size() ||
                item.count < 1 || item.count > 4503599627370496LL ||
                item.last_seen < 0 || item.last_seen > clock ||
                !std::isfinite(item.mean_return) || !std::isfinite(item.m2) ||
                !std::isfinite(item.significance) || item.m2 < 0 ||
                item.significance < 0 ||
                std::any_of(
                    item.state.begin(), item.state.end(),
                    [](double x) { return !std::isfinite(x); }))
                throw std::runtime_error(
                    "Invalid GEP return statistics or compact state");
            const auto &allowed = config.get("observation_actions");
            if (!allowed.null() &&
                std::none_of(
                    allowed.items().begin(), allowed.items().end(),
                    [&](const auto &a) { return a.str() == item.action; }))
                throw std::runtime_error("Invalid GEP action");
            append(std::move(item));
        }
    }
    void append(Case row) {
        rows.push_back(std::move(row));
        try {
            action_rows[rows.back().action].push_back(rows.size() - 1);
        } catch (...) {
            auto found = action_rows.find(rows.back().action);
            if (found != action_rows.end() && found->second.empty())
                action_rows.erase(found);
            rows.pop_back();
            throw;
        }
    }
    double distance(const std::vector<double> &a,
                    const std::vector<double> &b) const {
        double squared = 0, dot = 0, aa = 0, bb = 0, total = 0;
        if (rules.metric == "weighted_euclidean") {
            for (std::size_t i = 0; i < weights.size(); ++i) {
                double w = weights[i];
                squared += w * (a[i] - b[i]) * (a[i] - b[i]);
                total += w;
            }
            return total ? std::sqrt(squared / total) : 0.0;
        }
        for (std::size_t i = 0; i < weights.size(); ++i) {
            double w = weights[i];
            if (rules.metric == "hybrid") {
                squared += w * (a[i] - b[i]) * (a[i] - b[i]);
                total += w;
            }
            dot += w * a[i] * b[i];
            aa += w * a[i] * a[i];
            bb += w * b[i] * b[i];
        }
        double cosine =
            !aa && !bb ? 0.0
            : !aa || !bb
                ? 1.0
                : 1.0 - std::clamp(dot / std::sqrt(aa * bb), -1.0, 1.0);
        if (rules.metric == "cosine")
            return cosine;
        double euclidean = total ? std::sqrt(squared / total) : 0.0;
        return (euclidean + cosine) * 0.5;
    }
    double retention(const Case &row, double novelty) const {
        double age = static_cast<double>(
            std::max<std::int64_t>(0, clock - row.last_seen));
        double recent =
            std::exp2(-std::min(1024.0, age / rules.recency_half_life));
        return rules.significance_weight * std::log1p(row.significance) +
               rules.novelty_weight * novelty +
               rules.evidence_weight *
                   std::log1p(static_cast<double>(row.count)) +
               rules.recency_weight * recent;
    }
    void trim() {
        if (rows.size() <= static_cast<std::size_t>(capacity))
            return;
        const auto &incoming = rows.back();
        std::vector<double> distances;
        double novelty = 1.0;
        bool found = false;
        for (std::size_t i = 0; i + 1 < rows.size(); ++i) {
            double d = rows[i].action == incoming.action
                           ? distance(rows[i].state, incoming.state)
                           : 1.0;
            distances.push_back(d);
            if (rows[i].action == incoming.action) {
                novelty = found ? std::min(novelty, d) : d;
                found = true;
            }
        }
        distances.push_back(novelty);
        const bool preserve_actions =
            action_rows.size() <= static_cast<std::size_t>(capacity);
        std::size_t victim = rows.size();
        std::tuple<double, std::int64_t, std::size_t> best;
        for (std::size_t i = 0; i < rows.size(); ++i) {
            if (preserve_actions && action_rows.at(rows[i].action).size() == 1)
                continue;
            auto priority = std::make_tuple(retention(rows[i], distances[i]),
                                            rows[i].last_seen, i);
            if (victim == rows.size() || priority < best) {
                victim = i;
                best = priority;
            }
        }
        rows.erase(rows.begin() + static_cast<std::ptrdiff_t>(victim));
        for (auto it = action_rows.begin(); it != action_rows.end();) {
            auto &indices = it->second;
            indices.erase(std::remove(indices.begin(), indices.end(), victim),
                          indices.end());
            for (auto &index : indices)
                if (index > victim)
                    --index;
            if (indices.empty())
                it = action_rows.erase(it);
            else
                ++it;
        }
    }
};
GEPMemory::GEPMemory(const Value &c, int capacity, const Value &state)
    : impl_(std::make_unique<Impl>(c, capacity, state)) {}
GEPMemory::~GEPMemory() = default;
GEPMemory::GEPMemory(GEPMemory &&) noexcept = default;
GEPMemory &GEPMemory::operator=(GEPMemory &&) noexcept = default;
void GEPMemory::add(const std::vector<double> &state, const std::string &action,
                    double outcome, const std::string &owner) {
    auto &b = *impl_;
    if (state.size() != b.weights.size() || !std::isfinite(outcome) ||
        std::any_of(state.begin(), state.end(),
                    [](double x) { return !std::isfinite(x); }))
        throw std::runtime_error("Invalid GEP sample");
    ++b.clock;
    double nearest = std::numeric_limits<double>::infinity();
    std::size_t index = b.rows.size();
    const auto found = b.action_rows.find(action);
    if (found != b.action_rows.end())
        for (std::size_t i : found->second)
            if (b.rows[i].owner == owner) {
                double d = b.distance(state, b.rows[i].state);
                if (d < nearest) {
                    nearest = d;
                    index = i;
                }
            }
    if (nearest <= b.rules.merge_distance) {
        auto &row = b.rows[index];
        ++row.count;
        double delta = outcome - row.mean_return;
        row.mean_return += delta / static_cast<double>(row.count);
        row.m2 += delta * (outcome - row.mean_return);
        for (std::size_t i = 0; i < state.size(); ++i)
            row.state[i] +=
                (state[i] - row.state[i]) / static_cast<double>(row.count);
        row.last_seen = b.clock;
        row.significance = std::max(row.significance, std::fabs(outcome));
    } else {
        Case row;
        row.state = state;
        row.action = action;
        row.owner = owner;
        row.mean_return = outcome;
        row.last_seen = b.clock;
        row.significance = std::fabs(outcome);
        b.append(std::move(row));
        b.trim();
    }
}
void GEPMemory::merge(const GEPMemory &other) {
    auto &b = *impl_;
    const auto &source = *other.impl_;
    if (&b == &source)
        return;
    auto common_clock = std::max(b.clock, source.clock);
    auto own_shift = common_clock - b.clock,
         other_shift = common_clock - source.clock;
    for (auto &row : b.rows)
        row.last_seen += own_shift;
    for (const auto &incoming : source.rows) {
        if (std::any_of(b.rows.begin(), b.rows.end(), [&](const auto &row) {
                return same_case(row, incoming);
            }))
            continue;
        auto row = incoming;
        row.last_seen += other_shift;
        b.append(std::move(row));
    }
    b.clock = common_clock;
    while (b.rows.size() > static_cast<std::size_t>(b.capacity))
        b.trim();
}
Value GEPMemory::checkpoint() const {
    Value rows = Value::array();
    for (const auto &row : impl_->rows)
        rows.push(row.value());
    return object({{"clock", impl_->clock}, {"rows", rows}});
}
std::vector<GEPMatch>
GEPMemory::neighbors(const std::vector<double> &state,
                     const std::string &action,
                     const std::set<std::string> &exclude) const {
    const auto &b = *impl_;
    std::priority_queue<std::pair<double, std::size_t>> nearest;
    const auto found = b.action_rows.find(action);
    if (found != b.action_rows.end())
        for (std::size_t i : found->second)
            if (!exclude.count(b.rows[i].owner)) {
                auto candidate =
                    std::make_pair(b.distance(state, b.rows[i].state), i);
                if (nearest.size() <
                    static_cast<std::size_t>(b.rules.neighbors))
                    nearest.push(candidate);
                else if (candidate < nearest.top()) {
                    nearest.pop();
                    nearest.push(candidate);
                }
            }
    std::vector<std::pair<double, std::size_t>> candidates;
    while (!nearest.empty()) {
        candidates.push_back(nearest.top());
        nearest.pop();
    }
    std::reverse(candidates.begin(), candidates.end());
    auto count = candidates.size();
    std::vector<GEPMatch> out;
    out.reserve(count);
    for (std::size_t i = 0; i < count; ++i) {
        auto [distance, index] = candidates[i];
        const auto &row = b.rows[index];
        // Match CPython's float exponentiation before applying the scale.
        // A multiplied square can differ from libm pow by one ULP and change
        // recorded matching evidence (and eventually weighted action scores).
        double ratio = distance / b.rules.bandwidth,
               similarity = std::exp(-0.5 * std::pow(ratio, 2.0)),
               age = static_cast<double>(
                   std::max<std::int64_t>(0, b.clock - row.last_seen)),
               recency =
                   0.1 + 0.9 * std::exp2(-std::min(
                                   1024.0, age / b.rules.recency_half_life));
        out.push_back({distance, similarity,
                       similarity * recency * static_cast<double>(row.count),
                       row.mean_return, row.significance, row.count});
    }
    return out;
}
std::vector<double> GEPMemory::compact(const std::vector<double> &o) const {
    return impl_->projection.compact(o);
}
const std::vector<std::string> &GEPMemory::names() const {
    return impl_->projection.names;
}
std::set<std::string> GEPMemory::owners() const {
    std::set<std::string> out;
    for (const auto &row : impl_->rows)
        out.insert(row.owner);
    return out;
}
std::size_t GEPMemory::size() const { return impl_->rows.size(); }
namespace {
struct GEPPublication {
    std::vector<double> state;
    std::string action, owner;
    double outcome = 0;
    Value encoded_state, restored;
    Value value() const {
        if (!restored.null())
            return restored;
        return object(
            {{"state", encoded_state.null() ? values(state) : encoded_state},
             {"action", action},
             {"return", outcome},
             {"owner", owner}});
    }
};
struct GEPPending {
    GEPPublication sample;
    double discount = 1;
    int age = 0;
    Value restored;
    bool advanced = false;
    Value value() const {
        if (!restored.null()) {
            if (!advanced)
                return restored;
            Value out = restored;
            out["return"] = sample.outcome;
            out["discount"] = discount;
            out["age"] = age;
            return out;
        }
        return object({{"state", values(sample.state)},
                       {"action", sample.action},
                       {"return", sample.outcome},
                       {"discount", discount},
                       {"age", age},
                       {"owner", sample.owner}});
    }
};
} // namespace
struct GEPPolicy::Impl {
    Value config;
    std::vector<std::string> actions;
    Rules rules;
    GEPMemory memory;
    Random rng;
    std::shared_ptr<GEPMemory> shared;
    std::string owner;
    std::vector<bool> mask;
    std::int64_t steps = 0, updates = 0;
    double epsilon = 0;
    std::vector<GEPPending> pending;
    std::vector<GEPPublication> shared_updates;
    explicit Impl(const Value &state)
        : config(state.at("config")), rules(config),
          memory(config, -1, state.at("memory")) {
        for (const auto &a : state.at("actions").items())
            actions.push_back(a.str());
        if (actions.empty())
            throw std::runtime_error("Invalid GEP actions");
        if (std::set<std::string>(actions.begin(), actions.end()).size() !=
            actions.size())
            throw std::runtime_error("Invalid GEP actions");
        mask.assign(actions.size(), true);
        rng.restore(state.at("rng_state"));
        if (!state.at("steps").integer() || !state.at("updates").integer())
            throw std::runtime_error("Invalid GEP counters");
        steps = state.at("steps").i64();
        updates = state.at("updates").i64();
        epsilon = state.num("epsilon");
        pending.reserve(rules.return_horizon);
        shared_updates.reserve(1);
        owner = state.at("owner").str();
        if (steps < 0 || steps > 4503599627370496LL || updates < 0 ||
            updates > steps || !std::isfinite(epsilon) || epsilon < 0 ||
            epsilon > 1)
            throw std::runtime_error("Invalid GEP continuation");
        for (int which = 0; which < 2; ++which) {
            const auto &rows = state.at(which ? "shared_updates" : "pending");
            if (rows.items().size() >
                static_cast<std::size_t>(rules.return_horizon -
                                         (which ? 0 : 1)))
                throw std::runtime_error("Invalid GEP pending capacity");
            for (const auto &row : rows.items()) {
                auto compact = numbers(row.at("state"));
                if (row.fields().size() !=
                        static_cast<std::size_t>(which ? 4 : 6) ||
                    compact.size() != memory.names().size() ||
                    std::any_of(
                        compact.begin(), compact.end(),
                        [](double value) { return !std::isfinite(value); }) ||
                    std::find(actions.begin(), actions.end(),
                              row.text("action")) == actions.end() ||
                    !std::isfinite(row.num("return")))
                    throw std::runtime_error("Invalid GEP pending sample");
                (void)row.at("owner").str();
                if (!which &&
                    (!row.at("age").integer() || row.integer("age") < 1 ||
                     row.integer("age") >= rules.return_horizon ||
                     !std::isfinite(row.num("discount")) ||
                     row.num("discount") < 0 || row.num("discount") > 1))
                    throw std::runtime_error("Invalid GEP pending return");
                GEPPublication sample;
                sample.state = std::move(compact);
                sample.action = row.text("action");
                sample.owner = row.at("owner").str();
                sample.outcome = row.num("return");
                if (which) {
                    sample.restored = row;
                    shared_updates.push_back(std::move(sample));
                } else {
                    // Keep untouched restored state encodings and row ordering
                    // exact.
                    sample.encoded_state = row.at("state");
                    GEPPending item;
                    item.sample = std::move(sample);
                    item.discount = row.num("discount");
                    item.age = row.integer("age");
                    item.restored = row;
                    pending.push_back(std::move(item));
                }
            }
        }
        const auto saved = memory.checkpoint();
        for (const auto &row : saved.at("rows").items())
            if (std::find(actions.begin(), actions.end(), row.text("action")) ==
                actions.end())
                throw std::runtime_error("Invalid GEP saved action");
    }
    std::pair<std::vector<double>, Value>
    scores(const std::vector<double> &state, bool explain = false) const {
        std::vector<double> scores;
        Value details = Value::array();
        auto excluded = memory.owners();
        excluded.insert(owner);
        const std::set<std::string> no_exclusions;
        for (const auto &action : actions) {
            double numerator = 0, denominator = 0;
            std::int64_t personal_count = 0, shared_count = 0;
            Value cases = Value::array();
            for (int source = 0; source < 2; ++source) {
                const auto *bank = source ? shared.get() : &memory;
                double factor =
                    source ? rules.species_weight : rules.personal_weight;
                if (!bank || factor <= 0)
                    continue;
                auto matches = bank->neighbors(
                    state, action, source ? excluded : no_exclusions);
                for (const auto &match : matches) {
                    double weight = factor * match.weight;
                    numerator += weight * match.mean_return;
                    denominator += weight;
                    (source ? shared_count : personal_count) += match.count;
                }
                if (explain)
                    for (std::size_t i = 0;
                         i < std::min(matches.size(),
                                      static_cast<std::size_t>(
                                          rules.diagnostics_matches));
                         ++i) {
                        const auto &m = matches[i];
                        cases.push(
                            object({{"source", source ? "species" : "personal"},
                                    {"similarity", m.similarity},
                                    {"count", m.count},
                                    {"mean_return", m.mean_return},
                                    {"importance", m.significance}}));
                    }
            }
            double score = denominator ? numerator / denominator : 0;
            scores.push_back(score);
            if (explain)
                details.push(object({{"action", action},
                                     {"score", score},
                                     {"personal_count", personal_count},
                                     {"shared_count", shared_count},
                                     {"cases", cases}}));
        }
        return {scores, details};
    }
    std::string choose(const std::vector<double> &observation, Random &random,
                       const std::vector<bool> &valid, bool training,
                       bool baseline) const {
        std::vector<std::size_t> indices;
        for (std::size_t i = 0; i < valid.size(); ++i)
            if (valid[i])
                indices.push_back(i);
        if (indices.empty())
            throw std::runtime_error("GEP policy has no available action");
        if (baseline || (training && random.random() < epsilon))
            return actions[indices[random.below(indices.size())]];
        auto values = scores(memory.compact(observation)).first;
        auto best = indices[0];
        for (auto i : indices)
            if (values[i] > values[best])
                best = i;
        return actions[best];
    }
};
GEPPolicy::GEPPolicy(const Value &state)
    : impl_(std::make_unique<Impl>(state)) {}
GEPPolicy::~GEPPolicy() = default;
GEPPolicy::GEPPolicy(GEPPolicy &&) noexcept = default;
GEPPolicy &GEPPolicy::operator=(GEPPolicy &&) noexcept = default;
std::string GEPPolicy::choose(const std::vector<double> &o, bool train,
                              bool baseline) {
    return impl_->choose(o, impl_->rng, impl_->mask, train, baseline);
}
void GEPPolicy::learn(const std::vector<double> &o, const std::string &action,
                      double reward, const std::vector<double> *next, bool term,
                      bool trunc) {
    (void)next;
    auto &b = *impl_;
    if (!std::isfinite(reward) || std::find(b.actions.begin(), b.actions.end(),
                                            action) == b.actions.end())
        throw std::runtime_error("Invalid GEP learning sample");
    GEPPending sample;
    sample.sample.state = b.memory.compact(o);
    sample.sample.action = action;
    sample.sample.owner = b.owner;
    b.pending.push_back(std::move(sample));
    ++b.steps;
    const auto &explore = b.config.at("exploration");
    b.epsilon = std::max(explore.num("minimum"),
                         b.epsilon * explore.num("decay_per_decision"));
    std::size_t waiting = 0;
    for (std::size_t i = 0; i < b.pending.size(); ++i) {
        auto &item = b.pending[i];
        item.sample.outcome = item.sample.outcome + item.discount * reward;
        item.discount = item.discount * b.config.num("discount_factor");
        ++item.age;
        item.advanced = true;
        if (item.age >= b.rules.return_horizon || term || trunc) {
            b.memory.add(item.sample.state, item.sample.action,
                         item.sample.outcome, item.sample.owner);
            b.shared_updates.push_back(std::move(item.sample));
            ++b.updates;
        } else {
            if (waiting != i)
                b.pending[waiting] = std::move(item);
            ++waiting;
        }
    }
    b.pending.resize(waiting);
    auto &published = b.shared_updates;
    if (published.size() > static_cast<std::size_t>(b.rules.return_horizon))
        published.erase(published.begin(),
                        published.end() - b.rules.return_horizon);
}
Value GEPPolicy::checkpoint() {
    const auto &b = *impl_;
    Value actions = Value::array();
    for (const auto &a : b.actions)
        actions.push(a);
    Value pending = Value::array(), publications = Value::array();
    for (const auto &item : b.pending)
        pending.push(item.value());
    for (const auto &item : b.shared_updates)
        publications.push(item.value());
    return object({{"config", b.config},
                   {"actions", actions},
                   {"memory", b.memory.checkpoint()},
                   {"steps", b.steps},
                   {"updates", b.updates},
                   {"epsilon", b.epsilon},
                   {"rng_state", b.rng.checkpoint()},
                   {"pending", pending},
                   {"shared_updates", publications},
                   {"owner", b.owner},
                   {"precision", "float64"}});
}
Value GEPPolicy::model_state() {
    const auto &b = *impl_;
    return object({{"config", b.config},
                   {"memory", b.memory.checkpoint()},
                   {"precision", "float64"},
                   {"updates", b.updates}});
}
Value GEPPolicy::diagnostics(const std::vector<double> &o, bool activations) {
    (void)activations;
    const auto &b = *impl_;
    auto compact = b.memory.compact(o);
    auto [scores, matches] = b.scores(compact, true);
    Value outputs = Value::object(), mask = Value::object();
    for (std::size_t i = 0; i < b.actions.size(); ++i) {
        outputs[b.actions[i]] = scores[i];
        mask[b.actions[i]] = static_cast<bool>(b.mask[i]);
    }
    Value summary =
        object({{"version", 1},
                {"matching", b.rules.metric},
                {"memory_size", static_cast<std::int64_t>(b.memory.size())},
                {"shared_memory_size",
                 static_cast<std::int64_t>(b.shared ? b.shared->size() : 0)},
                {"matches", matches}});
    // Direct scenes already store these exact values in features. Names belong
    // to static configuration and are derived by the viewer, not repeated per
    // frame.
    if (!b.config.contains("gep_scene")) {
        Value features = Value::array();
        for (std::size_t i = 0; i < compact.size(); ++i)
            features.push(object(
                {{"label", b.memory.names()[i]}, {"value", compact[i]}}));
        summary["compact_features"] = std::move(features);
    }
    return object({{"algorithm", "gep"},
                   {"features", values(o)},
                   {"action_values", outputs},
                   {"action_mask", mask},
                   {"updates", b.updates},
                   {"steps", b.steps},
                   {"exploration", b.epsilon},
                   {"gep", std::move(summary)}});
}
std::int64_t GEPPolicy::updates() const { return impl_->updates; }
void GEPPolicy::use_world_inputs() {}
Value GEPPolicy::rng_state() const { return impl_->rng.checkpoint(); }
void GEPPolicy::set_context(const Value &context) {
    if (context.contains("mask")) {
        impl_->mask.clear();
        for (const auto &v : context.at("mask").items())
            impl_->mask.push_back(v.boolean());
        if (impl_->mask.size() != impl_->actions.size())
            throw std::runtime_error("Invalid GEP mask");
    }
    if (context.contains("owner"))
        impl_->owner = context.text("owner");
    if (context.contains("shared"))
        impl_->shared = std::make_shared<GEPMemory>(
            impl_->config, impl_->rules.shared_capacity, context.at("shared"));
}
void GEPPolicy::set_shared(std::shared_ptr<GEPMemory> memory,
                           const std::string &owner) {
    impl_->shared = std::move(memory);
    impl_->owner = owner;
}
std::shared_ptr<GEPMemory> GEPPolicy::shared_memory() const {
    return impl_->shared;
}
Value GEPPolicy::take_shared_updates() {
    Value out = Value::array();
    for (const auto &sample : impl_->shared_updates)
        out.push(sample.value());
    impl_->shared_updates.clear();
    return out;
}
void GEPPolicy::publish_shared_updates(GEPMemory &memory) {
    try {
        for (const auto &sample : impl_->shared_updates)
            memory.add(sample.state, sample.action, sample.outcome,
                       sample.owner);
    } catch (...) {
        // The previous Value drain removed the entire queue before publishing.
        impl_->shared_updates.clear();
        throw;
    }
    impl_->shared_updates.clear();
}
std::string GEPPolicy::trial_action(const std::vector<double> &o, Random &rng,
                                    Value &memory, const Value &context,
                                    std::vector<double> *preferences) {
    (void)memory;
    std::vector<bool> mask = impl_->mask;
    if (context.contains("mask")) {
        mask.clear();
        for (const auto &v : context.at("mask").items())
            mask.push_back(v.boolean());
    }
    if (preferences)
        *preferences = impl_->scores(impl_->memory.compact(o)).first;
    return impl_->choose(o, rng, mask, true, false);
}
Value make_gep_state(const Value &config,
                     const std::vector<std::string> &actions, const Value &rng,
                     const Value &training_rng) {
    (void)training_rng;
    Value names = Value::array();
    for (const auto &a : actions)
        names.push(a);
    return object({{"config", config},
                   {"actions", names},
                   {"memory", object({{"clock", 0}, {"rows", Value::array()}})},
                   {"steps", 0},
                   {"updates", 0},
                   {"epsilon", config.at("exploration").at("initial")},
                   {"rng_state", rng},
                   {"pending", Value::array()},
                   {"shared_updates", Value::array()},
                   {"owner", ""},
                   {"precision", "float64"}});
}
Value merge_gep_parameters(const Value &config, const Value &left,
                           const Value &right) {
    GEPMemory a(config, -1, left.at("memory")),
        b(config, -1, right.at("memory"));
    a.merge(b);
    return object({{"memory", a.checkpoint()}});
}
} // namespace wtfcore
