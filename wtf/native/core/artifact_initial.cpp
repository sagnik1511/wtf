#include "artifact_initial.hpp"
#include "artifact_codec.hpp"
#include "lineage_policy.hpp"
#include "run_genesis.hpp"
#include <cstdlib>
#include <map>
#include <regex>
#ifndef _WIN32
#include <pwd.h>
#endif
namespace wtfcore {
namespace {
using Path = std::filesystem::path;
const std::vector<std::string> criteria = {"health", "kills",    "lifespan",
                                           "food",   "balanced", "lineage"};
bool mapping(const Value &v) {
    return std::holds_alternative<Value::ObjectPtr>(v.data);
}
bool under(const Path &child, const Path &parent) {
    auto a = child.begin(), b = parent.begin();
    for (; b != parent.end(); ++a, ++b)
        if (a == child.end() || *a != *b)
            return false;
    return a != child.end();
}
Path resolved(const Path &path) {
    return std::filesystem::weakly_canonical(std::filesystem::absolute(path));
}
Path requested_path(std::string text) {
    if (!text.empty() && text[0] == '~') {
        auto slash = text.find('/');
        std::string user = text.substr(1, slash == std::string::npos
                                              ? std::string::npos
                                              : slash - 1),
                    home;
        if (user.empty()) {
            if (auto p = std::getenv("HOME"))
                home = p;
        }
#ifndef _WIN32
        else if (auto p = getpwnam(user.c_str()))
            home = p->pw_dir;
#endif
        if (home.empty())
            throw std::runtime_error(
                "Cannot resolve saved-brain home directory");
        text = home + (slash == std::string::npos ? "" : text.substr(slash));
    }
    Path path(text);
    return path.is_absolute() ? path : std::filesystem::current_path() / path;
}
Value balanced(const Value &config, const std::string &species) {
    const auto &p = config.at("species").at(species).get("champion_selection");
    return object(
        {{"version", 1},
         {"survival_steps_per_kill", p.contains("survival_steps_per_kill")
                                         ? p.at("survival_steps_per_kill")
                                         : Value(300)},
         {"max_survival_bonus", p.contains("max_survival_bonus")
                                    ? p.at("max_survival_bonus")
                                    : Value(2)}});
}
std::string selection(const Value &spec, const std::string &sex) {
    const auto &specific = spec.get("champion_selection_by_sex");
    if (specific.contains(sex))
        return specific.at(sex).str();
    return spec.get("champion_selection")
        .text("criterion",
              spec.text("diet") == "resource" ? "lifespan" : "kills");
}
Value read_artifact(const Path &path) {
    Value a = artifact::read_json(path);
    int version = a.integer("brain_artifact_version");
    if (version < 1 || version > 3)
        throw std::runtime_error("Unsupported saved-brain format: " +
                                 path.string());
    if (std::find(criteria.begin(), criteria.end(), a.text("criterion")) ==
        criteria.end())
        throw std::runtime_error("Invalid saved-brain criterion: " +
                                 path.string());
    for (auto key : {"artifact_id", "model_generation", "source", "model",
                     "score", "rank"})
        if (!a.contains(key))
            throw std::runtime_error("Incomplete saved-brain metadata: " +
                                     path.string());
    if (!a.at("model_generation").integer() ||
        a.at("model_generation").number() < 1)
        throw std::runtime_error("Invalid model generation: " + path.string());
    if (!mapping(a.at("source")) || !a.at("source").contains("species"))
        throw std::runtime_error("Missing saved-brain species: " +
                                 path.string());
    if (version >= 2 && a.at("source").text("sex") != "female" &&
        a.at("source").text("sex") != "male")
        throw std::runtime_error("Missing saved-brain sex: " + path.string());
    if (version == 3) {
        a["model"] = artifact::read_model(path, a.at("model"));
        Path root = resolved(path).parent_path().parent_path().parent_path();
        auto file = a.text("training_config_file", "training_config.json");
        if (file != "training_config.json" &&
            !std::regex_match(file, std::regex("configs/[0-9a-f]{64}\\.json")))
            throw std::runtime_error(
                "Invalid champion configuration reference");
        auto config_path = resolved(root / file);
        if (!under(config_path, root))
            throw std::runtime_error("Champion configuration outside archive");
        a["training_config"] = artifact::read_json(config_path);
    }
    return a;
}
std::vector<Value> catalog(const Path &input) {
    Path root = resolved(input);
    std::vector<Value> result;
    if (!std::filesystem::is_directory(root))
        return result;
    std::vector<Path> manifests;
    for (const auto &entry : std::filesystem::directory_iterator(root)) {
        auto name = entry.path().filename().string();
        if (name.empty() || name[0] == '.')
            continue;
        auto file = entry.path() / "manifest.json";
        if (std::filesystem::is_regular_file(file))
            manifests.push_back(file);
    }
    std::sort(manifests.begin(), manifests.end());
    for (const auto &path : manifests) {
        Path manifest_path = resolved(path);
        if (!under(manifest_path, root))
            throw std::runtime_error("Library manifest outside brain library");
        Value manifest = artifact::read_json(manifest_path);
        int version = manifest.integer("library_version");
        if (version != 1 && version != 2)
            throw std::runtime_error("Unsupported library version: " +
                                     path.string());
        for (const auto &entry : manifest.at("entries").items()) {
            auto model_path = resolved(path.parent_path() / entry.text("file"));
            if (!under(model_path, resolved(path.parent_path())))
                throw std::runtime_error(
                    "Saved brain path outside its generation");
            Value row = entry;
            row["path"] = model_path.string();
            row["created_at"] = manifest.at("created_at");
            result.push_back(std::move(row));
        }
    }
    return result;
}
int integer_compare(const Value &a, const Value &b) {
    auto ai = std::get_if<std::int64_t>(&a.data),
         bi = std::get_if<std::int64_t>(&b.data);
    if (ai && bi)
        return *ai < *bi ? -1 : *ai > *bi ? 1 : 0;
    auto au = std::get_if<std::uint64_t>(&a.data),
         bu = std::get_if<std::uint64_t>(&b.data);
    if (au && bu)
        return *au < *bu ? -1 : *au > *bu ? 1 : 0;
    if (ai && *ai < 0)
        return -1;
    if (bi && *bi < 0)
        return 1;
    auto x = ai ? std::uint64_t(*ai) : *au, y = bi ? std::uint64_t(*bi) : *bu;
    return x < y ? -1 : x > y ? 1 : 0;
}
int rank_compare(const Value &a, const Value &b) {
    for (std::size_t i = 0; i < std::min(a.array_size(), b.array_size()); ++i) {
        auto x = a.array_value(i), y = b.array_value(i);
        int result = x.integer() && y.integer() ? integer_compare(x, y)
                     : x.number() < y.number()  ? -1
                     : x.number() > y.number()  ? 1
                                                : 0;
        if (result)
            return result;
    }
    return a.array_size() < b.array_size()   ? -1
           : a.array_size() > b.array_size() ? 1
                                             : 0;
}
bool later(const Value &a, const Value &b, bool best) {
    if (best) {
        int rank = rank_compare(a.at("rank"), b.at("rank"));
        if (rank)
            return rank > 0;
    }
    if (a.text("created_at") != b.text("created_at"))
        return a.text("created_at") > b.text("created_at");
    return a.text("artifact_id") > b.text("artifact_id");
}
Value source_sex(const Value &entry) {
    return entry.contains("sex") ? entry.at("sex")
                                 : entry.get("source").get("sex");
}
} // namespace
Value load_initial_models_native(const Value &config, const Path &root) {
    Value selected = Value::object();
    std::vector<Value> choices;
    bool choices_loaded = false;
    std::map<Path, Value> artifacts;
    for (const auto &[name, spec] : config.at("species").fields()) {
        std::vector<std::string> actions;
        for (const auto &a : spec.at("allowed_actions").items())
            actions.push_back(a.str());
        Value signature = native_model_signature(
            config.at("brains").at(spec.text("brain")), actions);
        bool requested = false;
        for (auto sex : {"female", "male"}) {
            const auto &requests = spec.get("initial_brains");
            bool explicit_sex = requests.contains(sex);
            Value request =
                explicit_sex ? requests.at(sex) : spec.get("initial_brain");
            if (request.null())
                continue;
            requested = true;
            Path path;
            if (request.contains("path"))
                path = requested_path(request.text("path"));
            else {
                if (!choices_loaded) {
                    choices = catalog(root);
                    choices_loaded = true;
                }
                std::vector<const Value *> matches, legacy;
                for (const auto &entry : choices) {
                    auto criterion = request.text("metric");
                    if (entry.text("species") != name ||
                        entry.text("criterion") != criterion ||
                        !equivalent(entry.get("signature"), signature))
                        continue;
                    if (criterion == "balanced" &&
                        !equivalent(entry.get("selection_policy"),
                                    balanced(config, name)))
                        continue;
                    if (criterion == "lineage" &&
                        !equivalent(entry.get("selection_policy"),
                                    lineage_policy(config, name)))
                        continue;
                    auto recorded = source_sex(entry);
                    if (recorded.null())
                        legacy.push_back(&entry);
                    else if (recorded.str() == sex)
                        matches.push_back(&entry);
                }
                if (matches.empty())
                    matches = legacy;
                if (matches.empty()) {
                    if (explicit_sex)
                        throw std::runtime_error(
                            "No compatible " + request.text("metric") +
                            " champion for " + name + ":" + sex);
                    continue;
                }
                const Value *best = matches.front();
                for (auto candidate : matches)
                    if (later(*candidate, *best,
                              request.text("selection") == "best"))
                        best = candidate;
                path = best->text("path");
            }
            auto cache = resolved(path);
            if (!artifacts.count(cache))
                artifacts[cache] = read_artifact(path);
            const auto &a = artifacts.at(cache);
            if (a.at("source").text("species") != name)
                throw std::runtime_error("Saved brain species does not match " +
                                         name + ": " + path.string());
            auto recorded = a.at("source").get("sex");
            if (!recorded.null() && recorded.str() != sex) {
                if (explicit_sex)
                    throw std::runtime_error("Saved brain sex does not match " +
                                             name + ":" + sex + ": " +
                                             path.string());
                continue;
            }
            if (!equivalent(a.at("model").get("signature"), signature))
                throw std::runtime_error(
                    "Saved brain is incompatible with " + name +
                    " algorithm, architecture or actions: " + path.string());
            Value provenance =
                      object({{"artifact_id", a.at("artifact_id")},
                              {"path", cache.string()},
                              {"sex", recorded},
                              {"criterion", a.at("criterion")},
                              {"score", a.at("score")},
                              {"model_generation", a.at("model_generation")},
                              {"rank", a.at("rank")}}),
                  champion = Value::object();
            for (auto key : {"criterion", "score", "rank", "source",
                             "selection_policy", "lineage", "training_config"})
                if (a.contains(key))
                    champion[key] = a.at(key);
            Value origin =
                object({{"experiment_id", a.get("experiment_id")},
                        {"run_complete", a.get("run_complete")},
                        {"continued_from_run", a.get("continued_from_run")}});
            if (a.text("criterion") == "lineage") {
                bool matching = equivalent(a.get("selection_policy"),
                                           lineage_policy(config, name));
                provenance["lineage_qualified"] =
                    matching && a.get("lineage").flag("qualified");
                if (!matching) {
                    provenance["source_rank"] = provenance.at("rank");
                    provenance.erase("rank");
                }
            }
            if (selection(spec, sex) == "balanced") {
                auto policy = balanced(config, name);
                const auto &source = a.at("source");
                double kills = source.num("kills"),
                       bonus =
                           kills > 0
                               ? std::min(
                                     source.num("age") /
                                         policy.num("survival_steps_per_kill"),
                                     policy.num("max_survival_bonus"))
                               : 0;
                provenance["chaining_criterion"] = "balanced";
                provenance["balanced_score"] =
                    kills > 0 ? Value(kills + bonus) : source.at("kills");
            }
            selected[name][sex] =
                object({{"model", a.at("model")},
                        {"provenance", provenance},
                        {"champion", champion},
                        {"champion_parent", a.get("parent_artifact")},
                        {"champion_origin", origin}});
        }
        if (requested && selected.get(name).null())
            throw std::runtime_error(
                "No compatible " +
                spec.get("initial_brain").text("metric", "saved") +
                " champions for " + name);
    }
    return selected;
}
} // namespace wtfcore
