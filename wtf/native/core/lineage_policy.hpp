#pragma once
#include "value.hpp"
namespace wtfcore {
inline Value lineage_policy(const Value &config, const std::string &name) {
    const auto &spec = config.at("species").at(name);
    const auto &selection = spec.get("champion_selection");
    Value policy =
        object({{"version", 1},
                {"family", "founder_descendants"},
                {"diet", spec.at("diet")},
                {"min_age_steps",
                 selection.contains("lineage_min_age_steps")
                     ? selection.at("lineage_min_age_steps")
                     : Value(std::max(1, spec.get("reproduction")
                                             .integer("min_age_steps", 1)))}});
    if (selection.text("lineage_qualification", "legacy") ==
        "self_sufficient") {
        const auto &settings = selection.get("lineage_self_sufficiency");
        policy["version"] = 2;
        policy["qualification"] = "self_sufficient";
        policy["min_health"] =
            spec.get("reproduction").contains("health_threshold")
                ? spec.at("reproduction").at("health_threshold")
                : Value(0);
        policy["min_energy_gained"] =
            settings.contains("min_energy_gained")
                ? settings.at("min_energy_gained")
                : spec.at("body").at("initial_energy");
        policy["min_kills"] = settings.contains("min_kills")
                                  ? settings.at("min_kills")
                                  : Value(spec.text("diet") == "prey" ? 2 : 0);
        policy["min_energy_coverage"] = settings.contains("min_energy_coverage")
                                            ? settings.at("min_energy_coverage")
                                            : Value(1.0);
        policy["min_offspring"] = settings.contains("min_offspring")
                                      ? settings.at("min_offspring")
                                      : Value(1);
        policy["generation_cap"] = settings.contains("generation_cap")
                                       ? settings.at("generation_cap")
                                       : Value(3);
    }
    return policy;
}
inline void selection_defaults(Value &config) {
    for (auto &entry : config["species"].fields()) {
        auto &spec = entry.second;
        if (spec.text("diet") != "prey")
            continue;
        if (!spec.contains("champion_selection"))
            spec["champion_selection"] = object({{"criterion", "lineage"}});
        auto &policy = spec["champion_selection"];
        if (policy.text("criterion") == "lineage" &&
            !policy.contains("lineage_qualification"))
            policy["lineage_qualification"] = "self_sufficient";
    }
}
} // namespace wtfcore
