#include "artifact_runner.hpp"
#include "artifact_codec.hpp"
#include "artifact_recording.hpp"
#include "run_genesis.hpp"
#include "social.hpp"
#include <atomic>
#include <chrono>
#include <ctime>
#include <deque>
#include <fstream>
#include <iomanip>
#include <map>
#include <random>
#include <set>
#include <sstream>
#include <tuple>
namespace wtfcore {
namespace {
using Path = std::filesystem::path;
std::string padded(int n, int width) {
    std::ostringstream s;
    s << std::setfill('0') << std::setw(width) << n;
    return s.str();
}
std::string component(const std::string &s) {
    bool safe = !s.empty();
    for (unsigned char c : s)
        safe &= (c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z') ||
                (c >= '0' && c <= '9') || c == '_' || c == '-';
    return safe ? s : "species_" + artifact::sha256(s).substr(0, 16);
}
std::pair<std::string, std::string> generation() {
    auto now = std::chrono::system_clock::now();
    auto us = std::chrono::duration_cast<std::chrono::microseconds>(
                  now.time_since_epoch())
                  .count();
    std::time_t stamp = std::chrono::system_clock::to_time_t(now);
    std::tm utc{};
#ifdef _WIN32
    gmtime_s(&utc, &stamp);
#else
    gmtime_r(&stamp, &utc);
#endif
    std::ostringstream id, created;
    auto micros = us % 1000000;
    id << "gen_" << std::put_time(&utc, "%Y%m%dT%H%M%S") << std::setfill('0')
       << std::setw(6) << micros << "Z_";
    static std::atomic<std::uint64_t> counter{0};
    std::random_device entropy;
    id << artifact::sha256(std::to_string(us) + ":" +
                           std::to_string(entropy()) + ":" +
                           std::to_string(counter++))
              .substr(0, 8);
    created << std::put_time(&utc, "%Y-%m-%dT%H:%M:%S") << '.'
            << std::setfill('0') << std::setw(6) << micros << "+00:00";
    return {id.str(), created.str()};
}
int compare_rank(const Value &a, const Value &b) {
    for (std::size_t i = 0; i < std::min(a.array_size(), b.array_size()); ++i) {
        double x = a.array_value(i).number(), y = b.array_value(i).number();
        if (x < y)
            return -1;
        if (x > y)
            return 1;
    }
    return a.array_size() < b.array_size()   ? -1
           : a.array_size() > b.array_size() ? 1
                                             : 0;
}
Value select(const Value &object_value,
             std::initializer_list<const char *> fields) {
    Value out = Value::object();
    for (auto key : fields)
        if (object_value.contains(key))
            out[key] = object_value.at(key);
    return out;
}
std::set<Path> files(const Path &folder) {
    std::set<Path> out;
    if (std::filesystem::is_directory(folder))
        for (const auto &e : std::filesystem::directory_iterator(folder))
            if (e.is_regular_file())
                out.insert(e.path());
    return out;
}
std::string csv_cell(const std::string &s) {
    if (s.find_first_of(",\r\n\"") == std::string::npos)
        return s;
    std::string r = "\"";
    for (char c : s) {
        r += c;
        if (c == '\"')
            r += '\"';
    }
    return r + '\"';
}
std::string scalar(const Value &v) { return v.null() ? "" : artifact::json(v); }
// One synchronous periodic save, bounded to four MiB of encoded payloads.
struct PayloadCache {
    std::map<const void *, std::pair<std::string, std::string>> values;
    std::deque<const void *> order;
    std::pair<std::string, std::string> oversized;
    std::size_t bytes = 0;
    const std::pair<std::string, std::string> &encoded(const Value &model) {
        const void *key = std::get<Value::ObjectPtr>(model.data).get();
        auto found = values.find(key);
        if (found != values.end())
            return found->second;
        auto payload = artifact::encode_model(model);
        constexpr std::size_t limit = 4 * 1024 * 1024;
        if (payload.first.size() > limit) {
            oversized = std::move(payload);
            return oversized;
        }
        while (!order.empty() && bytes + payload.first.size() > limit) {
            bytes -= values.at(order.front()).first.size();
            values.erase(order.front());
            order.pop_front();
        }
        bytes += payload.first.size();
        order.push_back(key);
        return values.emplace(key, std::move(payload)).first->second;
    }
};
struct Exported {
    Path directory;
    Value manifest, provenance;
};
Exported export_champions(Session &session, const Path &destination,
                          const Path &shared_root, const std::string &label,
                          const Value &entries, bool update_artifacts,
                          PayloadCache *encoding = nullptr) {
    if (entries.fields().empty())
        return {};
    auto meta = session.metadata();
    auto [id, created] = generation();
    bool local = shared_root.empty();
    Path final = local ? destination.parent_path() / destination.stem()
                       : shared_root / id;
    Path root = final.parent_path();
    std::filesystem::create_directories(root);
    if (std::filesystem::exists(final))
        throw std::runtime_error("Champion generation already exists: " +
                                 final.string());
    Path staging = root / ("." + id);
    if (!std::filesystem::create_directory(staging))
        throw std::runtime_error("Champion staging collision");
    Value manifest = object({{"library_version", 2},
                             {"generation_id", id},
                             {"created_at", created},
                             {"label", label},
                             {"entries", Value::array()}}),
          provenance = Value::object();
    std::map<const void *, Value> model_refs, config_refs;
    try {
        for (const auto &[name, groups] : entries.fields())
            for (const auto &[sex, criteria] : groups.fields()) {
                Value initial = meta.get("run_initial_models")
                                    .get(name)
                                    .get(sex)
                                    .get("provenance");
                for (const auto &[criterion, entry] : criteria.fields()) {
                    Value previous = meta.get("champion_artifacts")
                                         .get(name)
                                         .get(sex)
                                         .get(criterion);
                    bool retained =
                        meta.flag("improvement_only") && !previous.null() &&
                        equivalent(previous.get("rank"), entry.at("rank"));
                    std::string artifact_id =
                        retained ? previous.text("artifact_id")
                                 : id + ":" + component(name) + ":" + sex +
                                       ":" + criterion;
                    Value artifact = object(
                        {{"brain_artifact_version", 3},
                         {"artifact_id", artifact_id},
                         {"model_generation",
                          retained ? previous.at("model_generation")
                                   : Value((initial.null()
                                                ? 0
                                                : initial.integer(
                                                      "model_generation")) +
                                           1)},
                         {"parent_artifact",
                          retained ? previous.get("parent_artifact") : initial},
                         {"experiment_id", label},
                         {"training_config_file", "training_config.json"},
                         {"run_complete", session.finished()},
                         {"continued_from_run",
                          meta.integer("run_index") &&
                                  (meta.flag("legacy_brain_retention")
                                       ? meta.at("config")
                                             .at("experiment")
                                             .flag("retain_brains_between_runs")
                                       : meta.at("config")
                                             .at("experiment")
                                             .flag("chain_best_brains", true))
                              ? Value(meta.integer("run_index"))
                              : Value()}});
                    for (const auto &[key, value] : entry.fields())
                        artifact[key] = value;
                    if (retained)
                        for (auto key : {"experiment_id", "run_complete",
                                         "continued_from_run"})
                            if (previous.contains(key))
                                artifact[key] = previous.at(key);
                    Value training_config = artifact.contains("training_config")
                                                ? artifact.at("training_config")
                                                : meta.at("config");
                    artifact.erase("training_config");
                    auto config_identity =
                        std::get<Value::ObjectPtr>(training_config.data).get();
                    if (!config_refs.count(config_identity)) {
                        std::string text =
                                        artifact::json(training_config) + "\n",
                                    digest = artifact::sha256(text),
                                    relative = "configs/" + digest + ".json";
                        artifact::write_data(staging / relative, text);
                        config_refs[config_identity] = relative;
                    }
                    artifact["training_config_file"] =
                        config_refs.at(config_identity);
                    const auto &model = entry.at("model");
                    auto model_identity =
                        std::get<Value::ObjectPtr>(model.data).get();
                    if (!model_refs.count(model_identity)) {
                        const auto *payload =
                            encoding ? &encoding->encoded(model) : nullptr;
                        model_refs[model_identity] = artifact::write_model(
                            model, staging, root / "models", payload);
                    }
                    artifact["model"] = model_refs.at(model_identity);
                    Path relative =
                        Path(component(name)) / sex / (criterion + ".json");
                    artifact::write_json(staging / relative, artifact);
                    Value row = object(
                        {{"artifact_id", artifact_id},
                         {"species", name},
                         {"sex", sex},
                         {"criterion", criterion},
                         {"score", entry.at("score")},
                         {"rank", entry.at("rank")},
                         {"signature", model.at("signature")},
                         {"file", relative.generic_string()},
                         {"source", entry.at("source")},
                         {"model_generation", artifact.at("model_generation")},
                         {"improved", !retained}});
                    if (criterion == "balanced" || criterion == "lineage")
                        row["selection_policy"] = entry.at("selection_policy");
                    if (criterion == "lineage")
                        row["lineage"] = entry.at("lineage");
                    manifest["entries"].push(row);
                    provenance[name][sex][criterion] = object(
                        {{"artifact_id", artifact_id},
                         {"path", (std::filesystem::absolute(final) / relative)
                                      .string()},
                         {"criterion", criterion},
                         {"score", entry.at("score")},
                         {"sex", sex},
                         {"model_generation", artifact.at("model_generation")},
                         {"source_run",
                          entry.at("source").contains("run")
                              ? entry.at("source").at("run")
                              : Value(meta.integer("run_index") + 1)},
                         {"rank", entry.at("rank")}});
                    for (auto key : {"parent_artifact", "experiment_id",
                                     "run_complete", "continued_from_run"})
                        provenance[name][sex][criterion][key] =
                            artifact.at(key);
                }
            }
        artifact::write_json(staging / "manifest.json", manifest);
        artifact::publish_models(staging, root / "models");
        std::filesystem::rename(staging, final);
    } catch (...) {
        std::error_code ec;
        std::filesystem::remove_all(staging, ec);
        throw;
    }
    Value index = manifest;
    index["library_directory"] = std::filesystem::absolute(final).string();
    if (local)
        index["model_directory"] = final.filename().string();
    artifact::write_json(destination, index);
    if (update_artifacts &&
        (local || meta.get("champion_artifacts").fields().empty()))
        session.set_champion_artifacts(provenance);
    return {final, index, provenance};
}
} // namespace
struct ArtifactJob::Impl {
    std::unique_ptr<Session> &current;
    Value options, storage, recording;
    Path folder, library;
    std::string label, format, suffix;
    std::unique_ptr<ArtifactRecorder> recorder;
    std::ofstream metrics;
    std::vector<std::string> species;
    bool has_terrain = false, has_aging = false, save_brains = true,
         closed = false, finalized = false;
    int start_tick = 0;
    Value completed_run;
    std::vector<Path> checkpoints;
    Value saved = Value::object();
    using Key = std::tuple<std::string, std::string, std::string>;
    std::map<Key, std::string> digests;
    struct StepExport {
        Path index, directory;
        std::set<std::string> models;
    };
    std::vector<StepExport> steps;
    std::set<Path> owned_models;
    Impl(std::unique_ptr<Session> &s, const Value &o)
        : current(s), options(o), storage(o.get("storage_options")),
          recording(o.get("recording")), folder(o.text("folder")),
          library(o.text("library_root")), label(o.text("label")),
          format(o.text("checkpoint_format", "binary")),
          save_brains(o.flag("save_brains", true)) {
        if (!current || folder.empty())
            throw std::runtime_error(
                "Native artifact job requires session and output folder");
        if (format != "binary" && format != "compact" && format != "json")
            throw std::runtime_error("Invalid checkpoint format");
        suffix = format == "binary"    ? ".bin.xz"
                 : format == "compact" ? ".json.gz"
                                       : ".json";
        const auto meta = current->metadata();
        const auto &config = meta.at("config");
        if (storage.null())
            storage = config.at("experiment");
        if (label.empty())
            label = folder.filename().string();
        std::filesystem::create_directories(folder);
        for (auto name : {"environment.json", "manifest.json", "metrics.csv",
                          "run_seeds.json", "summary.json"})
            if (std::filesystem::exists(folder / name))
                throw std::runtime_error(
                    std::string("Native artifact target already exists: ") +
                    name);
        if (std::filesystem::exists(folder / "checkpoints") &&
            !std::filesystem::is_empty(folder / "checkpoints"))
            throw std::runtime_error("Native checkpoint folder is not empty");
        std::filesystem::create_directories(folder / "checkpoints");
        artifact::write_json(folder / "environment.json", config);
        Value manifest = options.get("manifest");
        if (manifest.null()) {
            Value initial = Value::object();
            for (const auto &[name, groups] :
                 meta.at("initial_models").fields())
                for (const auto &[sex, model] : groups.fields())
                    initial[name][sex] = model.at("provenance");
            manifest = object(
                {{"engine", "cpp"},
                 {"mode", meta.at("mode")},
                 {"initialized_from", initial},
                 {"randomization_seed", meta.get("randomization_seed")},
                 {"checkpoint_version",
                  format == "binary"
                      ? (storage.flag("checkpoint_shared_metadata") ? 4 : 3)
                  : format == "compact" ? 2
                                        : 1},
                 {"checkpoint_format", format},
                 {"storage_policy", storage},
                 {"recording_settings", recording},
                 {"recording_profile", recording.text("profile", "full")},
                 {"playback_recording", recording.flag("enabled")},
                 {"guard_lineage_chaining", meta.get("guard_lineage_chaining")},
                 {"promote_only_improved", meta.get("improvement_only")},
                 {"freeze_evaluation_brains",
                  meta.get("freeze_evaluation_brains")},
                 {"early_stopping",
                  config.at("experiment").get("early_stopping")}});
        }
        artifact::write_json(folder / "manifest.json", manifest);
        for (const auto &[name, spec] : config.at("species").fields()) {
            species.push_back(name);
            has_aging |= spec.get("aging").flag("enabled");
        }
        has_terrain = config.contains("terrain");
        metrics.open(folder / "metrics.csv", std::ios::out | std::ios::binary);
        if (!metrics)
            throw std::runtime_error("Cannot create metrics.csv");
        std::vector<std::string> fields = {"run",  "seed",       "tick",
                                           "food", "starvation", "predation"};
        if (has_terrain)
            fields.push_back("drowning");
        if (has_aging)
            fields.push_back("aging");
        for (const auto &name : species)
            for (auto key : {"population", "energy_gained", "kills", "births",
                             "mutations"})
                fields.push_back(name + "_" + key);
        for (std::size_t i = 0; i < fields.size(); ++i) {
            if (i)
                metrics << ',';
            metrics << csv_cell(fields[i]);
        }
        metrics << "\r\n";
        if (!recording.null() && recording.flag("enabled", true))
            recorder = std::make_unique<ArtifactRecorder>(
                folder, config, meta.text("mode"), recording);
        start_tick = current->world().tick();
        record(world_metrics(current->world()));
        if (recorder &&
            (!current->finished() ||
             (done() && !meta.get("early_stopping").flag("stopped"))))
            recorder->begin_run(*current);
        artifact::write_json(folder / "run_seeds.json", meta.at("run_seeds"));
    }
    bool done() const {
        auto m = current->metadata();
        return current->finished() &&
               (m.integer("run_index") + 1 >=
                    m.at("config").at("experiment").integer("runs") ||
                m.get("early_stopping").flag("stopped"));
    }
    void record(const Value &m) {
        auto meta = current->metadata();
        std::vector<Value> values = {Value(meta.integer("run_index") + 1),
                                     current->world().state.at("seed"),
                                     m.at("tick"),
                                     m.at("food"),
                                     m.at("deaths").contains("starvation")
                                         ? m.at("deaths").at("starvation")
                                         : Value(0),
                                     m.at("deaths").contains("predation")
                                         ? m.at("deaths").at("predation")
                                         : Value(0)};
        if (has_terrain)
            values.push_back(m.at("deaths").contains("drowning")
                                 ? m.at("deaths").at("drowning")
                                 : Value(0));
        if (has_aging)
            values.push_back(m.at("deaths").contains("aging")
                                 ? m.at("deaths").at("aging")
                                 : Value(0));
        for (const auto &name : species)
            for (auto key : {"populations", "energy_gained", "kills", "births",
                             "mutations"})
                values.push_back(m.get(key).contains(name) ? m.at(key).at(name)
                                                           : Value(0));
        for (std::size_t i = 0; i < values.size(); ++i) {
            if (i)
                metrics << ',';
            metrics << csv_cell(scalar(values[i]));
        }
        metrics << "\r\n";
        if (!metrics)
            throw std::runtime_error("Metrics write failed");
    }
    void checkpoint(const std::string &name) {
        Path path = folder / "checkpoints" / (name + suffix);
        if (std::filesystem::exists(path))
            throw std::runtime_error("Refusing to replace checkpoint: " +
                                     path.string());
        artifact::write_checkpoint(
            path, current->checkpoint_metadata(),
            [&](const artifact::BrainSink &sink) {
                current->visit_brains(sink);
            },
            format == "binary" && storage.flag("checkpoint_shared_metadata"));
        checkpoints.push_back(path);
        int keep = storage.integer("checkpoint_keep_last", 2);
        while (keep > 0 && checkpoints.size() > std::size_t(keep)) {
            std::filesystem::remove(checkpoints.front());
            checkpoints.erase(checkpoints.begin());
        }
    }
    void step_brains() {
        auto meta = current->metadata();
        int interval = storage.integer("brain_save_every_steps", 250),
            tick = current->world().tick();
        if (!interval || tick % interval)
            return;
        double margin = storage.num("brain_save_min_score_delta");
        Value next = saved;
        std::map<Key, std::string> changed;
        PayloadCache encoding;
        const auto entries = current->champion_entries();
        for (const auto &[name, groups] : entries.fields())
            for (const auto &[sex, criteria] : groups.fields())
                for (const auto &[criterion, entry] : criteria.fields()) {
                    const auto &previous =
                        saved.get(name).get(sex).get(criterion);
                    if (!previous.null() &&
                        (compare_rank(entry.at("rank"), previous.at("rank")) <=
                             0 ||
                         entry.at("rank").array_value(0).number() -
                                 previous.at("rank").array_value(0).number() <
                             margin))
                        continue;
                    const auto &model = entry.at("model");
                    const auto digest = encoding.encoded(model).second;
                    Key key{name, sex, criterion};
                    auto found = digests.find(key);
                    if (found != digests.end() && found->second == digest)
                        continue;
                    next[name][sex][criterion] = entry;
                    changed[key] = digest;
                }
        if (changed.empty())
            return;
        Path root = folder / "champions" / "steps",
             index =
                 root / ("step_" + padded(meta.integer("run_index") + 1, 4) +
                         "_" + padded(tick, 9) + ".json");
        if (steps.empty() && std::filesystem::exists(root / "latest.json"))
            throw std::runtime_error("Periodic brain archive already exists");
        auto previous_models = files(root / "models");
        auto exported = export_champions(*current, index, {}, label, next,
                                         false, &encoding);
        artifact::write_json(root / "latest.json", exported.manifest);
        saved = next;
        for (const auto &[key, digest] : changed)
            digests[key] = digest;
        for (const auto &path : files(root / "models"))
            if (!previous_models.count(path))
                owned_models.insert(path);
        std::set<std::string> retained;
        for (const auto &[key, digest] : digests) {
            (void)key;
            retained.insert(digest + ".bin.xz");
        }
        steps.push_back({index, exported.directory, retained});
        int keep = storage.integer("brain_keep_last", 2);
        while (keep > 0 && steps.size() > std::size_t(keep)) {
            std::filesystem::remove(steps.front().index);
            std::filesystem::remove_all(steps.front().directory);
            steps.erase(steps.begin());
        }
        retained.clear();
        for (const auto &step : steps)
            retained.insert(step.models.begin(), step.models.end());
        for (auto it = owned_models.begin(); it != owned_models.end();)
            if (!retained.count(it->filename().string())) {
                std::filesystem::remove(*it);
                it = owned_models.erase(it);
            } else
                ++it;
    }
    void end_episode() {
        if (recorder)
            recorder->end_run(current.get());
        auto meta = current->metadata();
        int run = meta.integer("run_index") + 1;
        if (save_brains && meta.text("mode") == "train") {
            try {
                auto path =
                    folder / "champions" / ("run_" + padded(run, 4) + ".json");
                export_champions(*current, path, {}, label,
                                 current->champion_entries(), true);
                if (!library.empty())
                    export_champions(*current,
                                     folder / "champions" /
                                         ("shared_" + padded(run, 4) + ".json"),
                                     library, label,
                                     current->champion_entries(), true);
            } catch (...) {
                checkpoint("library_error");
                throw;
            }
        }
        meta = current->metadata();
        completed_run = object(
            {{"run", run},
             {"seed", current->world().state.at("seed")},
             {"metrics", meta.get("last_record")},
             {"early_stopped", meta.get("early_stopping").flag("stopped")},
             {"stagnant_runs",
              meta.get("early_stopping").integer("stagnant_runs")}});
        int every = meta.at("config")
                        .at("experiment")
                        .integer("checkpoint_every_runs", 1);
        if (!done() && every > 0 && run % every == 0)
            checkpoint("run_" + padded(run, 4));
    }
    void finish() {
        if (finalized)
            return;
        auto meta = current->metadata();
        artifact::write_json(folder / "run_seeds.json", meta.at("run_seeds"));
        artifact::write_json(folder / "summary.json", meta.at("summaries"));
        if (meta.get("early_stopping").integer("patience_runs"))
            artifact::write_json(folder / "early_stopping.json",
                                 meta.at("early_stopping"));
        checkpoint("final");
        if (current->training_backend()) {
            auto manifest = artifact::read_json(folder / "manifest.json");
            manifest["training_accelerator"] =
                current->training_device_status();
            artifact::write_json(folder / "manifest.json", manifest);
        }
        if (current->world().social() &&
            current->world().social()->has_knowledge())
            artifact::write_data(
                folder / "consequences.json.xz",
                artifact::json(current->world().social()->knowledge_export()));
        if (recorder)
            recorder->close(true);
        metrics.close();
        finalized = closed = true;
    }
    Value status() const {
        auto meta = current->metadata();
        Value last = meta.get("last_record");
        if (last.null())
            last = world_metrics(current->world());
        return object({{"tick", current->world().tick()},
                       {"run_index", meta.at("run_index")},
                       {"finished_run", current->finished()},
                       {"done", done()},
                       {"total_updates", current->updates()},
                       {"last_record", last},
                       {"seed", current->world().state.at("seed")},
                       {"population", int(current->world().animals().size())},
                       {"start_tick", start_tick},
                       {"artifact_closed", closed}});
    }
    Value advance(int max_steps) {
        if (max_steps < 1)
            throw std::runtime_error("Artifact batch steps must be positive");
        if (closed) {
            if (done())
                return status();
            throw std::runtime_error("Native artifact job is closed");
        }
        completed_run = Value();
        if (done()) {
            finish();
            return status();
        }
        if (current->finished()) {
            Value state = current->checkpoint();
            state["run_index"] = state.integer("run_index") + 1;
            auto next =
                std::make_unique<Session>(start_native_run(std::move(state)));
            next->inherit_training_backend(*current);
            current = std::move(next);
            start_tick = current->world().tick();
            artifact::write_json(folder / "run_seeds.json",
                                 current->metadata().at("run_seeds"));
            record(world_metrics(current->world()));
            if (recorder)
                recorder->begin_run(*current);
        }
        auto meta = current->metadata();
        int old = current->world().tick(),
            remaining =
                meta.at("config").at("world").integer("max_steps") - old,
            budget = std::min({max_steps, 250, remaining});
        for (int interval :
             {storage.integer("checkpoint_every_steps", 500),
              save_brains && meta.text("mode") == "train"
                  ? storage.integer("brain_save_every_steps", 250)
                  : 0})
            if (interval)
                budget = std::min(budget, interval - old % interval);
        budget = std::max(1, budget);
        if (recorder && recorder->active())
            current->run_capture(budget, recording, [&](const Value &frame) {
                recorder->capture(frame);
            });
        else
            current->run(budget, "", Value::object());
        meta = current->metadata();
        for (const auto &m : meta.at("history").items())
            if (m.integer("tick") > old)
                record(m);
        if (current->finished())
            end_episode();
        else {
            int tick = current->world().tick(),
                interval = storage.integer("checkpoint_every_steps", 500);
            if (interval && tick % interval == 0)
                checkpoint("run_" + padded(meta.integer("run_index") + 1, 4) +
                           "_step_" + padded(tick, 9));
            if (save_brains && meta.text("mode") == "train")
                step_brains();
        }
        metrics.flush();
        if (!metrics)
            throw std::runtime_error("Metrics flush failed");
        if (done())
            finish();
        Value report = status();
        if (!completed_run.null())
            report["completed_run"] = completed_run;
        return report;
    }
};
ArtifactJob::ArtifactJob(std::unique_ptr<Session> &session,
                         const Value &options)
    : impl_(std::make_unique<Impl>(session, options)) {}
ArtifactJob::~ArtifactJob() {
    if (impl_ && !impl_->closed) {
        try {
            close(false);
        } catch (...) {
        }
    }
}
Value ArtifactJob::advance(int steps) { return impl_->advance(steps); }
Value ArtifactJob::status() const { return impl_->status(); }
void ArtifactJob::close(bool completed) {
    if (impl_->closed)
        return;
    if (completed) {
        if (!impl_->done())
            throw std::runtime_error("Cannot complete unfinished artifact job");
        impl_->finish();
        return;
    }
    if (impl_->recorder)
        impl_->recorder->close(false);
    impl_->metrics.close();
    impl_->closed = true;
}
} // namespace wtfcore
