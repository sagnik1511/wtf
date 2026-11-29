#pragma once
#include "value.hpp"
#include <filesystem>
#include <functional>
#include <memory>
#include <unordered_map>
namespace wtfcore::artifact {
using Path = std::filesystem::path;
constexpr std::size_t max_record = 256u * 1024u * 1024u;
std::string json(const Value &value, bool sorted = false);
Value parse_json(const std::string &text);
Value read_json(const Path &path);
void write_json(const Path &path, const Value &value);
std::string sha256(const std::string &bytes);
std::string
read_data(const Path &path,
          std::size_t limit = std::numeric_limits<std::size_t>::max());
// Incremental content-magic-detected input. Compression trailers are verified
// when reads reach EOF; read_exact rejects partial values and record headers.
class InputFile {
    struct Impl;
    std::unique_ptr<Impl> impl_;

  public:
    explicit InputFile(const Path &path);
    ~InputFile();
    InputFile(const InputFile &) = delete;
    InputFile &operator=(const InputFile &) = delete;
    std::string read(std::size_t size);
    std::string read_exact(std::size_t size);
};
// Compression follows the destination suffix; close publishes atomically.
class OutputFile {
    struct Impl;
    std::unique_ptr<Impl> impl_;

  public:
    explicit OutputFile(const Path &path, int level = 6,
                        bool small_dictionary = false);
    ~OutputFile();
    OutputFile(const OutputFile &) = delete;
    OutputFile &operator=(const OutputFile &) = delete;
    void write(const std::string &bytes);
    void close();
};
void write_data(const Path &path, const std::string &bytes, int level = 6,
                bool small_dictionary = false);
class BinaryEncoder {
    std::unordered_map<std::string, std::size_t> symbols_;
    void put(std::string &out, const Value &value, int depth);

  public:
    std::string encode(const Value &value);
};
class BinaryDecoder {
    std::vector<std::string> symbols_;

  public:
    Value decode(const std::string &bytes);
};
class RecordReader {
    InputFile &file_;
    BinaryDecoder decoder_;

  public:
    explicit RecordReader(InputFile &file, bool magic_consumed = false);
    bool next(Value &value);
};
class RecordWriter {
    std::function<void(const std::string &)> sink_;
    BinaryEncoder encoder_;

  public:
    explicit RecordWriter(OutputFile &file);
    explicit RecordWriter(std::function<void(const std::string &)> sink);
    void write(const Value &value);
};
std::string encode_records(const std::vector<Value> &values);
std::vector<Value> decode_records(const std::string &bytes);
using BrainSink = std::function<void(const std::string &, const Value &)>;
using BrainSource = std::function<void(const BrainSink &)>;
// BrainSource is synchronous; each detached brain is consumed before the next.
void write_checkpoint(const Path &path, const Value &metadata,
                      const BrainSource &brains, bool shared_metadata = false);
void write_checkpoint(const Path &path, const Value &state,
                      bool shared_metadata = false);
Value read_checkpoint(const Path &path);
std::pair<std::string, std::string> encode_model(const Value &model);
Value write_model(
    const Value &model, const Path &staging, const Path &pool,
    const std::pair<std::string, std::string> *encoding = nullptr);
void publish_models(const Path &staging, const Path &pool);
Value read_model(const Path &artifact_path, const Value &reference);
} // namespace wtfcore::artifact
