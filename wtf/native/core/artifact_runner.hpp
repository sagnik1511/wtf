#pragma once
#include "session.hpp"
#include <memory>
namespace wtfcore {
// Owns artifact scheduling/retention while the shared native session stays
// live.
class ArtifactJob {
    struct Impl;
    std::unique_ptr<Impl> impl_;

  public:
    ArtifactJob(std::unique_ptr<Session> &current, const Value &options);
    ~ArtifactJob();
    Value advance(int max_steps = 250);
    Value status() const;
    void close(bool completed = false);
};
} // namespace wtfcore
