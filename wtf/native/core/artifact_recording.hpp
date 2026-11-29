#pragma once
#include "session.hpp"
#include <filesystem>
#include <memory>
namespace wtfcore {
class ArtifactRecorder {
    struct Impl;
    std::unique_ptr<Impl> impl_;

  public:
    ArtifactRecorder(const std::filesystem::path &, const Value &config,
                     const std::string &mode, const Value &options);
    ~ArtifactRecorder();
    bool begin_run(Session &);
    bool active() const;
    void capture(const Value &frame);
    void end_run(Session * = nullptr);
    void close(bool completed);
};
Value replay_delta_header();
Value replay_delta(const Value &previous, const Value &frame);
} // namespace wtfcore
