#pragma once
#include "value.hpp"
namespace wtfcore {
inline void lifecycle_defaults(Value &config) {
    for (auto &entry : config["species"].fields()) {
        auto &spec = entry.second;
        if (!spec.contains("aging"))
            spec["aging"] =
                object({{"enabled", true},
                        {"onset_age_steps",
                         spec.text("diet") == "resource" ? 650 : 900},
                        {"onset_deviation_pct", 20},
                        {"health_decay_increment", 0.0002}});
        if (!spec.contains("reproduction"))
            continue;
        auto &rules = spec["reproduction"];
        if (!rules.contains("require_mutual_visibility"))
            rules["require_mutual_visibility"] = true;
        else if (!std::holds_alternative<bool>(
                     rules.at("require_mutual_visibility").data))
            throw std::runtime_error(
                "reproduction.require_mutual_visibility must be boolean");
        std::string observation = rules.text("mate_observation", "nearest");
        if (observation != "nearest" && observation != "eligible" &&
            observation != "consenting")
            throw std::runtime_error("Invalid mate_observation");
        std::string progress = rules.text("mate_progress_mode", "distance");
        if (progress != "distance" && progress != "aligned")
            throw std::runtime_error("Invalid mate_progress_mode");
        if (!rules.contains("intent_steps"))
            rules["intent_steps"] = 5;
        if (!rules.contains("mate_radius"))
            rules["mate_radius"] = spec.text("diet") == "resource" ? 2 : 3;
        if (!rules.contains("intent_persistence"))
            rules["intent_persistence"] = "safe_movement";
        if (!rules.contains("youth_drive"))
            rules["youth_drive"] = Value::object();
        if (!rules.contains("mate_observation"))
            rules["mate_observation"] = "eligible";
        if (!rules.contains("mate_progress_reward"))
            rules["mate_progress_reward"] = 0.5;
        auto &youth = rules["youth_drive"];
        if (!youth.contains("rise_steps"))
            youth["rise_steps"] = 50;
        if (!youth.contains("peak_steps"))
            youth["peak_steps"] = 200;
        if (!youth.contains("fall_steps"))
            youth["fall_steps"] = 400;
        if (!youth.contains("birth_reward_multiplier"))
            youth["birth_reward_multiplier"] = 2.0;
        if (!youth.contains("intent_steps"))
            youth["intent_steps"] = 15;
    }
}
inline double youth_drive(const Value &spec, const Value &animal) {
    const auto &rules = spec.get("reproduction");
    const auto &youth = rules.get("youth_drive");
    if (youth.null() || !rules.flag("enabled"))
        return 0.0;
    int elapsed = animal.integer("age") - rules.integer("min_age_steps");
    if (elapsed <= 0)
        return 0.0;
    int rise = youth.integer("rise_steps", 50),
        peak = youth.integer("peak_steps", 200),
        fall = youth.integer("fall_steps", 400);
    double envelope =
        elapsed < rise ? double(elapsed) / rise
        : elapsed <= rise + peak
            ? 1.0
            : std::max(0.0, 1.0 - double(elapsed - rise - peak) / fall);
    return envelope *
           std::max(0.0, std::min(1.0, animal.num("health") /
                                           spec.at("body").num("max_health")));
}
inline int intent_limit(const Value &rules) {
    int base = rules.integer("intent_steps", 1);
    return rules.contains("youth_drive")
               ? std::max(base,
                          rules.at("youth_drive").integer("intent_steps", 15))
               : base;
}
inline int intent_duration(const Value &spec, const Value &animal) {
    const auto &rules = spec.get("reproduction");
    int base = rules.integer("intent_steps", 1);
    return std::max(base, static_cast<int>(base +
                                           (intent_limit(rules) - base) *
                                               youth_drive(spec, animal) +
                                           0.5));
}
inline double birth_reward(const Value &spec, const Value &animal) {
    double base = spec.at("rewards").num("per_offspring");
    const auto &youth = spec.get("reproduction").get("youth_drive");
    if (youth.null() || youth.num("birth_reward_multiplier", 2.0) == 1)
        return base;
    return base * (1.0 + (youth.num("birth_reward_multiplier", 2.0) - 1.0) *
                             youth_drive(spec, animal));
}
} // namespace wtfcore
