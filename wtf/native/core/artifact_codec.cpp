#include "artifact_codec.hpp"
#include <array>
#include <atomic>
#include <charconv>
#include <chrono>
#include <climits>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iomanip>
#include <iterator>
#include <locale.h>
#include <lzma.h>
#ifdef __APPLE__
#include <xlocale.h>
#endif
#include <map>
#include <set>
#include <sstream>
#include <unordered_set>
#include <zlib.h>
#ifdef _WIN32
#include <windows.h>
#endif
namespace wtfcore::artifact {
namespace {
constexpr const char magic[] = {'W', 'T', 'F', 'B', 1};
constexpr std::uint64_t safe = 9007199254740991ULL;
void check(bool condition, const char *message) {
    if (!condition)
        throw std::runtime_error(message);
}
std::uint32_t codepoint(const std::string &s, std::size_t &i) {
    check(i < s.size(), "Truncated UTF-8");
    auto first = static_cast<unsigned char>(s[i++]);
    if (first < 128)
        return first;
    int n = first >= 0xf0 ? 3 : first >= 0xe0 ? 2 : first >= 0xc2 ? 1 : -1;
    check(n >= 0 && first <= 0xf4, "Invalid UTF-8");
    std::uint32_t c = first & ((1u << (6 - n)) - 1);
    for (int k = 0; k < n; ++k) {
        check(i < s.size(), "Truncated UTF-8");
        auto b = static_cast<unsigned char>(s[i++]);
        check((b & 0xc0) == 0x80, "Invalid UTF-8");
        c = (c << 6) | (b & 63);
    }
    check(c >= (n == 1   ? 128u
                : n == 2 ? 2048u
                         : 65536u) &&
              c <= 0x10ffff && !(c >= 0xd800 && c <= 0xdfff),
          "Invalid UTF-8 scalar");
    return c;
}
void utf8(std::string &out, std::uint32_t c) {
    check(c <= 0x10ffff && !(c >= 0xd800 && c <= 0xdfff),
          "Invalid Unicode scalar");
    if (c < 128)
        out += char(c);
    else if (c < 2048) {
        out += char(0xc0 | (c >> 6));
        out += char(0x80 | (c & 63));
    } else if (c < 65536) {
        out += char(0xe0 | (c >> 12));
        out += char(0x80 | ((c >> 6) & 63));
        out += char(0x80 | (c & 63));
    } else {
        out += char(0xf0 | (c >> 18));
        out += char(0x80 | ((c >> 12) & 63));
        out += char(0x80 | ((c >> 6) & 63));
        out += char(0x80 | (c & 63));
    }
}
void quote(std::string &out, const std::string &s) {
    static const char h[] = "0123456789abcdef";
    auto escaped = [&](std::uint32_t c) {
        out += "\\u";
        for (int shift = 12; shift >= 0; shift -= 4)
            out += h[(c >> shift) & 15];
    };
    out += '"';
    for (std::size_t i = 0; i < s.size();) {
        auto c = codepoint(s, i);
        switch (c) {
        case '"':
            out += "\\\"";
            break;
        case '\\':
            out += "\\\\";
            break;
        case '\b':
            out += "\\b";
            break;
        case '\f':
            out += "\\f";
            break;
        case '\n':
            out += "\\n";
            break;
        case '\r':
            out += "\\r";
            break;
        case '\t':
            out += "\\t";
            break;
        default:
            if (c < 32 || c >= 127) {
                if (c > 65535) {
                    c -= 65536;
                    escaped(0xd800 + (c >> 10));
                    escaped(0xdc00 + (c & 1023));
                } else
                    escaped(c);
            } else
                out += char(c);
        }
    }
    out += '"';
}
std::string float_text(double x) {
    check(std::isfinite(x), "Nonfinite JSON number");
    if (x == 0)
        return std::signbit(x) ? "-0.0" : "0.0";
    char buf[64];
    auto r =
        std::to_chars(buf, buf + sizeof(buf), x, std::chars_format::general);
    check(r.ec == std::errc(), "Float conversion failed");
    std::string s(buf, r.ptr);
    bool negative = s[0] == '-';
    std::size_t begin = negative ? 1 : 0;
    auto e = s.find('e');
    int exp = e == std::string::npos ? 0 : std::stoi(s.substr(e + 1));
    std::string mantissa =
        s.substr(begin, (e == std::string::npos ? s.size() : e) - begin);
    auto dot = mantissa.find('.');
    int point = dot == std::string::npos ? int(mantissa.size()) : int(dot);
    std::string digits;
    for (char c : mantissa)
        if (c != '.')
            digits += c;
    std::size_t leading = 0;
    while (leading + 1 < digits.size() && digits[leading] == '0')
        ++leading;
    point -= int(leading);
    digits.erase(0, leading);
    int scientific = point - 1 + exp;
    while (digits.size() > 1 && digits.back() == '0')
        digits.pop_back();
    std::string out = negative ? "-" : "";
    if (scientific >= -4 && scientific < 16) {
        int p = scientific + 1;
        if (p <= 0)
            out += "0." + std::string(-p, '0') + digits;
        else if (p >= int(digits.size()))
            out += digits + std::string(p - int(digits.size()), '0') + ".0";
        else
            out += digits.substr(0, p) + "." + digits.substr(p);
    } else {
        out += digits[0];
        if (digits.size() > 1)
            out += "." + digits.substr(1);
        out += 'e';
        out += scientific < 0 ? '-' : '+';
        auto n = std::to_string(std::abs(scientific));
        if (n.size() < 2)
            out += '0';
        out += n;
    }
    return out;
}
void json_put(std::string &out, const Value &v, bool sorted, int depth) {
    check(depth <= 128, "JSON nesting too deep");
    if (v.null()) {
        out += "null";
        return;
    }
    if (auto p = std::get_if<bool>(&v.data)) {
        out += *p ? "true" : "false";
        return;
    }
    if (auto p = std::get_if<std::int64_t>(&v.data)) {
        out += std::to_string(*p);
        return;
    }
    if (auto p = std::get_if<std::uint64_t>(&v.data)) {
        out += std::to_string(*p);
        return;
    }
    if (auto p = std::get_if<double>(&v.data)) {
        out += float_text(*p);
        return;
    }
    if (auto p = std::get_if<std::string>(&v.data)) {
        quote(out, *p);
        return;
    }
    if (v.is_array()) {
        out += '[';
        for (std::size_t i = 0; i < v.array_size(); ++i) {
            if (i)
                out += ',';
            json_put(out, v.array_value(i), sorted, depth + 1);
        }
        out += ']';
        return;
    }
    out += '{';
    std::vector<const std::pair<std::string, Value> *> fields;
    for (const auto &p : v.fields())
        fields.push_back(&p);
    if (sorted)
        std::sort(fields.begin(), fields.end(),
                  [](auto a, auto b) { return a->first < b->first; });
    bool first = true;
    for (auto p : fields) {
        if (!first)
            out += ',';
        first = false;
        quote(out, p->first);
        out += ':';
        json_put(out, p->second, sorted, depth + 1);
    }
    out += '}';
}
double parse_float(const std::string &token, char **end) {
    // JSON decimal syntax is independent of the host process locale.
    struct NumericLocale {
#ifdef _WIN32
        _locale_t value = _create_locale(LC_NUMERIC, "C");
        ~NumericLocale() {
            if (value)
                _free_locale(value);
        }
#else
        locale_t value = newlocale(LC_NUMERIC_MASK, "C", nullptr);
        ~NumericLocale() {
            if (value)
                freelocale(value);
        }
#endif
    };
    static NumericLocale locale;
    check(locale.value != nullptr, "Cannot initialize JSON numeric locale");
#ifdef _WIN32
    return _strtod_l(token.c_str(), end, locale.value);
#else
    return strtod_l(token.c_str(), end, locale.value);
#endif
}
class JsonParser {
    const std::string &s;
    std::size_t p = 0;
    char take() {
        check(p < s.size(), "Truncated JSON");
        return s[p++];
    }
    void space() {
        while (p < s.size() &&
               (s[p] == ' ' || s[p] == '\n' || s[p] == '\r' || s[p] == '\t'))
            ++p;
    }
    unsigned hex4() {
        unsigned n = 0;
        for (int k = 0; k < 4; ++k) {
            char c = take();
            check((c >= '0' && c <= '9') || (c >= 'a' && c <= 'f') ||
                      (c >= 'A' && c <= 'F'),
                  "Invalid JSON escape");
            n = n * 16 + (c <= '9' ? c - '0' : (c | 32) - 'a' + 10);
        }
        return n;
    }
    std::string string() {
        check(take() == '"', "Expected JSON string");
        std::string out;
        for (;;) {
            char c = take();
            if (c == '"')
                return out;
            if (c == '\\') {
                char e = take();
                switch (e) {
                case '"':
                case '\\':
                case '/':
                    out += e;
                    break;
                case 'b':
                    out += '\b';
                    break;
                case 'f':
                    out += '\f';
                    break;
                case 'n':
                    out += '\n';
                    break;
                case 'r':
                    out += '\r';
                    break;
                case 't':
                    out += '\t';
                    break;
                case 'u': {
                    auto n = hex4();
                    if (n >= 0xd800 && n <= 0xdbff) {
                        check(take() == '\\' && take() == 'u',
                              "Invalid JSON surrogate pair");
                        auto low = hex4();
                        check(low >= 0xdc00 && low <= 0xdfff,
                              "Invalid JSON surrogate pair");
                        n = 0x10000 + ((n - 0xd800) << 10) + (low - 0xdc00);
                    }
                    utf8(out, n);
                    break;
                }
                default:
                    throw std::runtime_error("Invalid JSON escape");
                }
            } else {
                check(static_cast<unsigned char>(c) >= 32,
                      "Control in JSON string");
                if (static_cast<unsigned char>(c) < 128)
                    out += c;
                else {
                    --p;
                    auto n = codepoint(s, p);
                    utf8(out, n);
                }
            }
        }
    }
    Value value(int depth) {
        check(depth <= 128, "JSON nesting too deep");
        space();
        check(p < s.size(), "Truncated JSON");
        char c = s[p];
        if (c == '"')
            return string();
        if (c == '[') {
            ++p;
            space();
            Value out = Value::array();
            if (p < s.size() && s[p] == ']') {
                ++p;
                return out;
            }
            for (;;) {
                out.push(value(depth + 1));
                space();
                char sep = take();
                if (sep == ']')
                    return out;
                check(sep == ',', "Invalid JSON array");
            }
        }
        if (c == '{') {
            ++p;
            space();
            Value out = Value::object();
            if (p < s.size() && s[p] == '}') {
                ++p;
                return out;
            }
            for (;;) {
                space();
                auto key = string();
                check(!out.contains(key), "Duplicate JSON key");
                space();
                check(take() == ':', "Invalid JSON object");
                out[key] = value(depth + 1);
                space();
                char sep = take();
                if (sep == '}')
                    return out;
                check(sep == ',', "Invalid JSON object");
            }
        }
        for (auto entry : {std::make_pair("null", Value()),
                           std::make_pair("true", Value(true)),
                           std::make_pair("false", Value(false))}) {
            std::string word = entry.first;
            if (s.compare(p, word.size(), word) == 0) {
                p += word.size();
                return entry.second;
            }
        }
        std::size_t start = p;
        if (s[p] == '-')
            ++p;
        check(p < s.size(), "Invalid JSON number");
        if (s[p] == '0')
            ++p;
        else {
            check(s[p] >= '1' && s[p] <= '9', "Invalid JSON number");
            while (p < s.size() && s[p] >= '0' && s[p] <= '9')
                ++p;
        }
        bool floating = false;
        if (p < s.size() && s[p] == '.') {
            floating = true;
            ++p;
            auto q = p;
            while (p < s.size() && s[p] >= '0' && s[p] <= '9')
                ++p;
            check(p > q, "Invalid JSON fraction");
        }
        if (p < s.size() && (s[p] == 'e' || s[p] == 'E')) {
            floating = true;
            ++p;
            if (p < s.size() && (s[p] == '+' || s[p] == '-'))
                ++p;
            auto q = p;
            while (p < s.size() && s[p] >= '0' && s[p] <= '9')
                ++p;
            check(p > q, "Invalid JSON exponent");
        }
        std::string token = s.substr(start, p - start);
        if (floating) {
            char *end = nullptr;
            double d = parse_float(token, &end);
            check(end == token.c_str() + token.size() && std::isfinite(d),
                  "Invalid JSON float");
            return d;
        }
        if (token[0] == '-') {
            std::int64_t n = 0;
            auto r =
                std::from_chars(token.data(), token.data() + token.size(), n);
            check(r.ec == std::errc(), "JSON signed integer too large");
            return n;
        }
        std::uint64_t n = 0;
        auto r = std::from_chars(token.data(), token.data() + token.size(), n);
        check(r.ec == std::errc(), "JSON unsigned integer too large");
        return n <= std::uint64_t(INT64_MAX) ? Value(std::int64_t(n))
                                             : Value(n);
    }

  public:
    explicit JsonParser(const std::string &text) : s(text) {}
    Value parse() {
        auto out = value(0);
        space();
        check(p == s.size(), "Trailing JSON data");
        return out;
    }
};
void varint(std::string &out, std::uint64_t n) {
    while (n >= 128) {
        out += char((n & 127) | 128);
        n >>= 7;
    }
    out += char(n);
}
void little(std::string &out, std::uint64_t n, int bytes) {
    for (int i = 0; i < bytes; ++i) {
        out += char(n & 255);
        n >>= 8;
    }
}
std::uint64_t magnitude(const Value &v) {
    if (auto n = std::get_if<std::uint64_t>(&v.data))
        return *n;
    auto n = v.i64();
    return n < 0 ? std::uint64_t(-(n + 1)) + 1 : std::uint64_t(n);
}
bool negative(const Value &v) {
    auto n = std::get_if<std::int64_t>(&v.data);
    return n && *n < 0;
}
std::uint64_t zigzag(const Value &v) {
    auto n = v.i64();
    return n < 0 ? (std::uint64_t(-(n + 1)) << 1) | 1 : std::uint64_t(n) << 1;
}
int bits(std::uint64_t n) {
    int b = 0;
    while (n) {
        ++b;
        n >>= 1;
    }
    return b;
}
std::uint64_t raw_double(double d) {
    std::uint64_t n;
    std::memcpy(&n, &d, 8);
    return n;
}
double double_raw(std::uint64_t n) {
    double d;
    std::memcpy(&d, &n, 8);
    return d;
}
std::uint32_t raw_float(float d) {
    std::uint32_t n;
    std::memcpy(&n, &d, 4);
    return n;
}
float float_raw(std::uint32_t n) {
    float d;
    std::memcpy(&d, &n, 4);
    return d;
}
} // namespace
std::string json(const Value &v, bool sorted) {
    std::string out;
    json_put(out, v, sorted, 0);
    return out;
}
Value parse_json(const std::string &s) { return JsonParser(s).parse(); }
namespace {
std::uint32_t rotate(std::uint32_t x, int n) {
    return (x >> n) | (x << (32 - n));
}
} // namespace
std::string sha256(const std::string &data) {
    static constexpr std::uint32_t constants[] = {
        0x428a2f98, 0x71374491, 0xb5c0fbcf, 0xe9b5dba5, 0x3956c25b, 0x59f111f1,
        0x923f82a4, 0xab1c5ed5, 0xd807aa98, 0x12835b01, 0x243185be, 0x550c7dc3,
        0x72be5d74, 0x80deb1fe, 0x9bdc06a7, 0xc19bf174, 0xe49b69c1, 0xefbe4786,
        0x0fc19dc6, 0x240ca1cc, 0x2de92c6f, 0x4a7484aa, 0x5cb0a9dc, 0x76f988da,
        0x983e5152, 0xa831c66d, 0xb00327c8, 0xbf597fc7, 0xc6e00bf3, 0xd5a79147,
        0x06ca6351, 0x14292967, 0x27b70a85, 0x2e1b2138, 0x4d2c6dfc, 0x53380d13,
        0x650a7354, 0x766a0abb, 0x81c2c92e, 0x92722c85, 0xa2bfe8a1, 0xa81a664b,
        0xc24b8b70, 0xc76c51a3, 0xd192e819, 0xd6990624, 0xf40e3585, 0x106aa070,
        0x19a4c116, 0x1e376c08, 0x2748774c, 0x34b0bcb5, 0x391c0cb3, 0x4ed8aa4a,
        0x5b9cca4f, 0x682e6ff3, 0x748f82ee, 0x78a5636f, 0x84c87814, 0x8cc70208,
        0x90befffa, 0xa4506ceb, 0xbef9a3f7, 0xc67178f2};
    std::array<std::uint32_t, 8> h = {0x6a09e667, 0xbb67ae85, 0x3c6ef372,
                                      0xa54ff53a, 0x510e527f, 0x9b05688c,
                                      0x1f83d9ab, 0x5be0cd19};
    auto block = [&](const unsigned char *p) {
        std::uint32_t w[64];
        for (int i = 0; i < 16; ++i)
            w[i] = (std::uint32_t(p[4 * i]) << 24) |
                   (std::uint32_t(p[4 * i + 1]) << 16) |
                   (std::uint32_t(p[4 * i + 2]) << 8) | p[4 * i + 3];
        for (int i = 16; i < 64; ++i) {
            auto x = w[i - 15], y = w[i - 2];
            w[i] = w[i - 16] + (rotate(x, 7) ^ rotate(x, 18) ^ (x >> 3)) +
                   w[i - 7] + (rotate(y, 17) ^ rotate(y, 19) ^ (y >> 10));
        }
        auto a = h[0], b = h[1], c = h[2], d = h[3], e = h[4], f = h[5],
             g = h[6], hh = h[7];
        for (int i = 0; i < 64; ++i) {
            auto t1 = hh + (rotate(e, 6) ^ rotate(e, 11) ^ rotate(e, 25)) +
                      ((e & f) ^ ((~e) & g)) + constants[i] + w[i];
            auto t2 = (rotate(a, 2) ^ rotate(a, 13) ^ rotate(a, 22)) +
                      ((a & b) ^ (a & c) ^ (b & c));
            hh = g;
            g = f;
            f = e;
            e = d + t1;
            d = c;
            c = b;
            b = a;
            a = t1 + t2;
        }
        h[0] += a;
        h[1] += b;
        h[2] += c;
        h[3] += d;
        h[4] += e;
        h[5] += f;
        h[6] += g;
        h[7] += hh;
    };
    std::size_t p = 0;
    for (; p + 64 <= data.size(); p += 64)
        block(reinterpret_cast<const unsigned char *>(data.data() + p));
    std::array<unsigned char, 128> tail{};
    auto remain = data.size() - p;
    std::memcpy(tail.data(), data.data() + p, remain);
    tail[remain] = 128;
    std::size_t size = remain < 56 ? 64 : 128;
    std::uint64_t n = std::uint64_t(data.size()) * 8;
    for (int i = 0; i < 8; ++i) {
        tail[size - 1 - i] = static_cast<unsigned char>(n & 255);
        n >>= 8;
    }
    block(tail.data());
    if (size == 128)
        block(tail.data() + 64);
    static const char hex[] = "0123456789abcdef";
    std::string out;
    out.reserve(64);
    for (auto x : h)
        for (int i = 28; i >= 0; i -= 4)
            out += hex[(x >> i) & 15];
    return out;
}
namespace {
void replace_file(const Path &from, const Path &to) {
#ifdef _WIN32
    check(MoveFileExW(from.c_str(), to.c_str(),
                      MOVEFILE_REPLACE_EXISTING | MOVEFILE_WRITE_THROUGH),
          "Atomic artifact publication failed");
#else
    std::filesystem::rename(from, to);
#endif
}
std::atomic<std::uint64_t> serial{0};
Path temporary_path(const Path &path) {
    auto n = std::chrono::steady_clock::now().time_since_epoch().count();
    return path.parent_path() /
           ("." + path.filename().string() + ".tmp-" + std::to_string(n) + "-" +
            std::to_string(++serial));
}
} // namespace
struct OutputFile::Impl {
    Path path, temp;
    std::ofstream stream;
    int mode = 0;
    bool closed = false;
    bool initialized = false;
    lzma_stream lz = LZMA_STREAM_INIT;
    z_stream z{};
    std::array<unsigned char, 65536> buffer{};
    Impl(const Path &p, int level, bool small)
        : path(p), temp(temporary_path(p)) {
        check(level >= 0 && level <= 9, "Invalid artifact compression level");
        if (!p.parent_path().empty())
            std::filesystem::create_directories(p.parent_path());
        stream.open(temp, std::ios::binary | std::ios::trunc);
        check(bool(stream), "Cannot create artifact temporary file");
        try {
            if (p.extension() == ".xz") {
                mode = 1;
                lzma_ret status;
                if (small) {
                    lzma_options_lzma options{};
                    check(!lzma_lzma_preset(&options, level),
                          "Invalid LZMA preset");
                    options.dict_size = 1u << 20;
                    lzma_filter filters[] = {{LZMA_FILTER_LZMA2, &options},
                                             {LZMA_VLI_UNKNOWN, nullptr}};
                    status =
                        lzma_stream_encoder(&lz, filters, LZMA_CHECK_CRC64);
                } else
                    status = lzma_easy_encoder(&lz, level, LZMA_CHECK_CRC64);
                check(status == LZMA_OK, "Cannot initialize XZ compressor");
                initialized = true;
            } else if (p.extension() == ".gz") {
                mode = 2;
                check(deflateInit2(&z, level, Z_DEFLATED, 31, 8,
                                   Z_DEFAULT_STRATEGY) == Z_OK,
                      "Cannot initialize gzip compressor");
                initialized = true;
            }
        } catch (...) {
            if (mode == 1)
                lzma_end(&lz);
            else if (initialized)
                deflateEnd(&z);
            stream.close();
            std::error_code error;
            std::filesystem::remove(temp, error);
            throw;
        }
    }
    void output(std::size_t n) {
        stream.write(reinterpret_cast<const char *>(buffer.data()),
                     std::streamsize(n));
        check(bool(stream), "Artifact write failed");
    }
    void write(const std::string &s) {
        check(!closed, "Artifact writer already closed");
        if (!mode) {
            stream.write(s.data(), std::streamsize(s.size()));
            check(bool(stream), "Artifact write failed");
            return;
        }
        if (mode == 1) {
            lz.next_in = reinterpret_cast<const std::uint8_t *>(s.data());
            lz.avail_in = s.size();
            while (lz.avail_in) {
                lz.next_out = buffer.data();
                lz.avail_out = buffer.size();
                check(lzma_code(&lz, LZMA_RUN) == LZMA_OK,
                      "XZ compression failed");
                output(buffer.size() - lz.avail_out);
            }
        } else {
            std::size_t pos = 0;
            while (pos < s.size()) {
                auto n = std::min<std::size_t>(s.size() - pos, UINT_MAX);
                z.next_in = reinterpret_cast<Bytef *>(
                    const_cast<char *>(s.data() + pos));
                z.avail_in = static_cast<uInt>(n);
                while (z.avail_in) {
                    z.next_out = buffer.data();
                    z.avail_out = buffer.size();
                    check(deflate(&z, Z_NO_FLUSH) == Z_OK,
                          "gzip compression failed");
                    output(buffer.size() - z.avail_out);
                }
                pos += n;
            }
        }
    }
    void close() {
        if (closed)
            return;
        if (mode == 1) {
            lz.next_in = nullptr;
            lz.avail_in = 0;
            for (;;) {
                lz.next_out = buffer.data();
                lz.avail_out = buffer.size();
                auto code = lzma_code(&lz, LZMA_FINISH);
                check(code == LZMA_OK || code == LZMA_STREAM_END,
                      "XZ finalization failed");
                output(buffer.size() - lz.avail_out);
                if (code == LZMA_STREAM_END)
                    break;
            }
            lzma_end(&lz);
            initialized = false;
        } else if (mode == 2) {
            z.next_in = nullptr;
            z.avail_in = 0;
            for (;;) {
                z.next_out = buffer.data();
                z.avail_out = buffer.size();
                auto code = deflate(&z, Z_FINISH);
                check(code == Z_OK || code == Z_STREAM_END,
                      "gzip finalization failed");
                output(buffer.size() - z.avail_out);
                if (code == Z_STREAM_END)
                    break;
            }
            deflateEnd(&z);
            initialized = false;
        }
        stream.flush();
        check(bool(stream), "Artifact flush failed");
        stream.close();
        check(!stream.fail(), "Artifact close failed");
        replace_file(temp, path);
        closed = true;
    }
    ~Impl() {
        if (initialized) {
            if (mode == 1)
                lzma_end(&lz);
            else
                deflateEnd(&z);
        }
        if (stream.is_open())
            stream.close();
        if (!closed) {
            std::error_code error;
            std::filesystem::remove(temp, error);
        }
    }
};
OutputFile::OutputFile(const Path &p, int level, bool small)
    : impl_(std::make_unique<Impl>(p, level, small)) {}
OutputFile::~OutputFile() = default;
void OutputFile::write(const std::string &s) { impl_->write(s); }
void OutputFile::close() { impl_->close(); }
void write_data(const Path &p, const std::string &s, int level, bool small) {
    OutputFile out(p, level, small);
    out.write(s);
    out.close();
}
struct InputFile::Impl {
    std::ifstream stream;
    std::array<unsigned char, 65536> input{};
    lzma_stream lz = LZMA_STREAM_INIT;
    z_stream z{};
    int mode = 0;
    bool initialized = false, source_eof = false, finished = false,
         gzip_member_end = false;

    explicit Impl(const Path &path) : stream(path, std::ios::binary) {
        check(bool(stream), "Cannot open artifact file");
        char prefix[6]{};
        stream.read(prefix, sizeof(prefix));
        auto size = stream.gcount();
        check(!stream.bad(), "Artifact read failed");
        stream.clear();
        stream.seekg(0);
        check(bool(stream), "Cannot rewind artifact input");
        if (size == 6 && std::memcmp(prefix,
                                     "\xfd"
                                     "7zXZ\0",
                                     6) == 0) {
            mode = 1;
            auto status =
                lzma_stream_decoder(&lz, UINT64_MAX, LZMA_CONCATENATED);
            if (status != LZMA_OK) {
                lzma_end(&lz);
                throw std::runtime_error("Cannot initialize XZ decoder");
            }
            initialized = true;
        } else if (size >= 2 && static_cast<unsigned char>(prefix[0]) == 31 &&
                   static_cast<unsigned char>(prefix[1]) == 139) {
            mode = 2;
            check(inflateInit2(&z, 31) == Z_OK,
                  "Cannot initialize gzip decoder");
            initialized = true;
        }
    }
    std::size_t refill() {
        stream.read(reinterpret_cast<char *>(input.data()), input.size());
        auto size = static_cast<std::size_t>(stream.gcount());
        check(!stream.bad(), "Artifact read failed");
        source_eof = stream.eof();
        check(size || source_eof, "Artifact input made no progress");
        return size;
    }
    std::string read(std::size_t size) {
        check(size <= max_record,
              "Artifact input request exceeds record limit");
        if (!size || finished)
            return {};
        std::string output(size, '\0');
        if (!mode) {
            stream.read(output.data(), static_cast<std::streamsize>(size));
            auto count = static_cast<std::size_t>(stream.gcount());
            check(!stream.bad(), "Artifact read failed");
            finished = stream.eof();
            output.resize(count);
            return output;
        }
        std::size_t produced = 0;
        while (produced < size && !finished) {
            if (mode == 1) {
                if (!lz.avail_in && !source_eof) {
                    lz.avail_in = refill();
                    lz.next_in = input.data();
                }
                lz.next_out =
                    reinterpret_cast<std::uint8_t *>(output.data() + produced);
                lz.avail_out = size - produced;
                auto before_in = lz.avail_in, before_out = lz.avail_out;
                auto status =
                    lzma_code(&lz, source_eof ? LZMA_FINISH : LZMA_RUN);
                produced += before_out - lz.avail_out;
                check(status == LZMA_OK || status == LZMA_STREAM_END,
                      "Invalid or truncated XZ artifact");
                if (status == LZMA_STREAM_END) {
                    check(source_eof && !lz.avail_in,
                          "Trailing XZ artifact data");
                    finished = true;
                } else {
                    check(before_in != lz.avail_in ||
                              before_out != lz.avail_out ||
                              (!source_eof && !lz.avail_in),
                          "Truncated XZ artifact");
                }
            } else {
                if (!z.avail_in && !source_eof) {
                    z.avail_in = static_cast<uInt>(refill());
                    z.next_in = input.data();
                }
                if (gzip_member_end) {
                    // gzip readers accept zero padding between/after members.
                    while (z.avail_in && *z.next_in == 0) {
                        ++z.next_in;
                        --z.avail_in;
                    }
                    if (!z.avail_in) {
                        if (source_eof)
                            finished = true;
                        continue;
                    }
                    auto next = z.next_in;
                    auto available = z.avail_in;
                    check(inflateReset(&z) == Z_OK,
                          "Invalid concatenated gzip artifact");
                    z.next_in = next;
                    z.avail_in = available;
                    gzip_member_end = false;
                }
                z.next_out =
                    reinterpret_cast<Bytef *>(output.data() + produced);
                z.avail_out = static_cast<uInt>(size - produced);
                auto before_in = z.avail_in, before_out = z.avail_out;
                auto status = inflate(&z, Z_NO_FLUSH);
                produced += before_out - z.avail_out;
                check(status == Z_OK || status == Z_STREAM_END,
                      "Invalid or truncated gzip artifact");
                if (status == Z_STREAM_END) {
                    gzip_member_end = true;
                } else {
                    check(before_in != z.avail_in ||
                              before_out != z.avail_out ||
                              (!source_eof && !z.avail_in),
                          "Truncated gzip artifact");
                }
            }
        }
        output.resize(produced);
        return output;
    }
    ~Impl() {
        if (initialized) {
            if (mode == 1)
                lzma_end(&lz);
            else
                inflateEnd(&z);
        }
    }
};
InputFile::InputFile(const Path &path) : impl_(std::make_unique<Impl>(path)) {}
InputFile::~InputFile() = default;
std::string InputFile::read(std::size_t size) { return impl_->read(size); }
std::string InputFile::read_exact(std::size_t size) {
    auto result = read(size);
    check(result.size() == size, "Truncated artifact input");
    return result;
}

std::string read_data(const Path &path, std::size_t limit) {
    InputFile input(path);
    std::string result;
    for (;;) {
        auto remaining = limit - result.size();
        auto request = remaining < 65536 ? remaining + 1 : std::size_t(65536);
        auto block = input.read(request);
        check(block.size() <= remaining, "Artifact exceeds size limit");
        if (block.empty())
            return result;
        result += block;
    }
}

Value read_json(const Path &p) { return parse_json(read_data(p)); }
void write_json(const Path &p, const Value &v) {
    write_data(p, json(v) + "\n");
}
void BinaryEncoder::put(std::string &out, const Value &v, int depth) {
    check(depth <= 128, "Binary nesting too deep");
    if (v.null()) {
        out += char(0);
        return;
    }
    if (auto p = std::get_if<bool>(&v.data)) {
        out += char(*p ? 2 : 1);
        return;
    }
    if (v.integer()) {
        auto abs = magnitude(v);
        if (abs > safe) {
            int n = (bits(abs) + 8) / 8;
            out += char(14);
            varint(out, n);
            auto raw = negative(v) ? std::uint64_t(v.i64()) : v.u64();
            little(out, raw, std::min(8, n));
            if (n > 8)
                out += char(negative(v) ? 255 : 0);
        } else {
            out += char(3);
            varint(out, zigzag(v));
        }
        return;
    }
    if (auto p = std::get_if<double>(&v.data)) {
        check(std::isfinite(*p), "Nonfinite binary number");
        out += char(4);
        little(out, raw_double(*p), 8);
        return;
    }
    if (auto p = std::get_if<std::string>(&v.data)) {
        auto it = symbols_.find(*p);
        if (it != symbols_.end()) {
            out += char(6);
            varint(out, it->second);
        } else {
            symbols_[*p] = symbols_.size();
            out += char(5);
            varint(out, p->size());
            out += *p;
        }
        return;
    }
    if (std::holds_alternative<Value::ObjectPtr>(v.data)) {
        out += char(8);
        varint(out, v.fields().size());
        for (const auto &entry : v.fields()) {
            put(out, entry.first, depth + 1);
            put(out, entry.second, depth + 1);
        }
        return;
    }
    check(v.is_array(), "Unsupported binary value");
    auto n = v.array_size();
    bool floats = n >= 4, integers = n >= 4, columns = n >= 2;
    bool exact = true;
    std::uint64_t maximum = 0;
    std::int64_t minimum = INT64_MAX;
    std::size_t variable = 0;
    const Value first = n ? v.array_value(0) : Value();
    columns = columns && std::holds_alternative<Value::ObjectPtr>(first.data) &&
              !first.fields().empty();
    for (std::size_t i = 0; i < n; ++i) {
        const auto a = v.array_value(i);
        bool f = std::holds_alternative<double>(a.data);
        floats &= f;
        if (f) {
            double d = a.number();
            check(std::isfinite(d), "Nonfinite binary array");
            if (std::abs(d) > std::numeric_limits<float>::max() ||
                double(static_cast<float>(d)) != d)
                exact = false;
        }
        bool integer = a.integer() && magnitude(a) <= safe;
        integers &= integer;
        if (integer) {
            auto k = a.i64();
            minimum = std::min(minimum, k);
            if (k >= 0)
                maximum = std::max(maximum, std::uint64_t(k));
            variable += std::max(1, (bits(zigzag(a)) + 6) / 7);
        }
        if (columns) {
            if (!std::holds_alternative<Value::ObjectPtr>(a.data) ||
                a.fields().size() != first.fields().size())
                columns = false;
            else
                for (std::size_t j = 0; j < a.fields().size(); ++j)
                    if (a.fields()[j].first != first.fields()[j].first) {
                        columns = false;
                        break;
                    }
        }
    }
    if (floats) {
        out += char(exact ? 15 : 10);
        varint(out, n);
        for (std::size_t i = 0; i < n; ++i) {
            double d = v.array_value(i).number();
            little(out,
                   exact ? raw_float(static_cast<float>(d)) : raw_double(d),
                   exact ? 4 : 8);
        }
        return;
    }
    if (integers) {
        int width = maximum < 256 ? 1 : maximum < 65536 ? 2 : 4;
        bool fixed =
            minimum >= 0 && maximum < (1ULL << 32) && n * width < variable;
        out += char(fixed ? (width == 1 ? 16 : width == 2 ? 17 : 12) : 9);
        varint(out, n);
        for (std::size_t i = 0; i < n; ++i) {
            auto a = v.array_value(i);
            if (fixed)
                little(out, a.u64(), width);
            else
                varint(out, zigzag(a));
        }
        return;
    }
    if (columns) {
        out += char(11);
        varint(out, n);
        Value keys = Value::array();
        for (const auto &entry : first.fields())
            keys.push(entry.first);
        put(out, keys, depth + 1);
        for (const auto &entry : first.fields()) {
            Value column = Value::array();
            column.items().reserve(n);
            for (std::size_t i = 0; i < n; ++i)
                column.push(v.array_value(i).at(entry.first));
            put(out, column, depth + 1);
        }
        return;
    }
    out += char(7);
    varint(out, n);
    for (std::size_t i = 0; i < n; ++i)
        put(out, v.array_value(i), depth + 1);
}
std::string BinaryEncoder::encode(const Value &v) {
    std::string out;
    put(out, v, 0);
    check(out.size() <= max_record, "Binary record too large");
    return out;
}
namespace {
class BinaryInput {
    const std::string &s;
    std::size_t p = 0;
    std::vector<std::string> &symbols;
    unsigned char byte() {
        check(p < s.size(), "Truncated binary value");
        return static_cast<unsigned char>(s[p++]);
    }
    std::uint64_t uint() {
        std::uint64_t n = 0;
        for (int shift = 0; shift < 56; shift += 7) {
            auto b = byte();
            n |= std::uint64_t(b & 127) << shift;
            if (!(b & 128)) {
                check(n <= 2 * safe + 1, "Invalid binary integer");
                return n;
            }
        }
        throw std::runtime_error("Invalid binary varint");
    }
    std::size_t length() {
        auto n = uint();
        check(n <= max_record, "Binary collection too large");
        return std::size_t(n);
    }
    std::uint64_t little(int n) {
        check(n >= 0 && std::size_t(n) <= s.size() - p,
              "Truncated binary numeric value");
        std::uint64_t v = 0;
        for (int i = 0; i < n; ++i)
            v |= std::uint64_t(byte()) << (8 * i);
        return v;
    }
    std::string text(std::size_t n) {
        check(n <= s.size() - p, "Truncated binary string");
        auto out = s.substr(p, n);
        p += n;
        std::size_t i = 0;
        while (i < out.size())
            codepoint(out, i);
        return out;
    }
    Value get(int depth) {
        check(depth <= 128, "Binary nesting too deep");
        auto tag = byte();
        switch (tag) {
        case 0:
            return {};
        case 1:
            return false;
        case 2:
            return true;
        case 3: {
            auto n = uint();
            return n & 1 ? Value(-std::int64_t(n / 2) - 1)
                         : Value(std::int64_t(n / 2));
        }
        case 4: {
            double d = double_raw(little(8));
            check(std::isfinite(d), "Nonfinite binary number");
            return d;
        }
        case 5: {
            auto n = length();
            auto out = text(n);
            symbols.push_back(out);
            return out;
        }
        case 6: {
            auto n = uint();
            check(n < symbols.size(), "Invalid binary symbol");
            return symbols[n];
        }
        case 7: {
            auto n = length();
            check(n <= s.size() - p, "Invalid binary array size");
            Value out = Value::array();
            out.items().reserve(n);
            for (std::size_t i = 0; i < n; ++i)
                out.push(get(depth + 1));
            return out;
        }
        case 8: {
            auto n = length();
            check(n <= s.size() - p, "Invalid binary map size");
            Value out = Value::object();
            out.fields().reserve(n);
            for (std::size_t i = 0; i < n; ++i) {
                auto key = get(depth + 1);
                check(std::holds_alternative<std::string>(key.data) &&
                          !out.contains(key.str()),
                      "Invalid binary map key");
                auto value = get(depth + 1);
                out.fields().emplace_back(key.str(), std::move(value));
            }
            return out;
        }
        case 9: {
            auto n = length();
            check(n <= s.size() - p, "Invalid binary integer array size");
            Value out = Value::array();
            out.items().reserve(n);
            for (std::size_t i = 0; i < n; ++i) {
                auto v = uint();
                out.push(v & 1 ? Value(-std::int64_t(v / 2) - 1)
                               : Value(std::int64_t(v / 2)));
            }
            return out;
        }
        case 10:
        case 15:
        case 12:
        case 16:
        case 17: {
            auto n = length();
            int width = tag == 10 ? 8 : tag == 16 ? 1 : tag == 17 ? 2 : 4;
            check(n <= (s.size() - p) / width,
                  "Truncated binary numeric array");
            Value out = Value::array();
            out.items().reserve(n);
            for (std::size_t i = 0; i < n; ++i) {
                auto v = little(width);
                if (tag == 10 || tag == 15) {
                    double d = tag == 10 ? double_raw(v)
                                         : double(float_raw(std::uint32_t(v)));
                    check(std::isfinite(d), "Nonfinite binary array");
                    out.push(d);
                } else
                    out.push(std::int64_t(v));
            }
            return out;
        }
        case 14: {
            auto n = length();
            check(n > 0 && n <= 128 && n <= s.size() - p,
                  "Invalid binary large integer length");
            auto bytes = s.substr(p, n);
            p += n;
            bool neg = (static_cast<unsigned char>(bytes.back()) & 128) != 0;
            for (std::size_t i = 8; i < n; ++i)
                check(static_cast<unsigned char>(bytes[i]) == (neg ? 255 : 0),
                      "Native binary integer exceeds 64 bits");
            std::uint64_t v = 0;
            for (std::size_t i = 0; i < std::min<std::size_t>(8, n); ++i)
                v |= std::uint64_t(static_cast<unsigned char>(bytes[i]))
                     << (8 * i);
            if (neg) {
                if (n < 8)
                    v |= UINT64_MAX << (8 * n);
                check((v >> 63) != 0, "Native signed integer exceeds 64 bits");
                std::int64_t value;
                std::memcpy(&value, &v, 8);
                return value;
            }
            return v <= std::uint64_t(INT64_MAX) ? Value(std::int64_t(v))
                                                 : Value(v);
        }
        case 11: {
            auto n = length();
            check(n <= s.size(), "Invalid binary row count");
            auto keys = get(depth + 1);
            check(keys.is_array() && keys.array_size() > 0,
                  "Invalid binary column fields");
            std::set<std::string> names;
            for (std::size_t i = 0; i < keys.array_size(); ++i) {
                auto k = keys.array_value(i);
                check(std::holds_alternative<std::string>(k.data) &&
                          names.insert(k.str()).second,
                      "Invalid binary column field");
            }
            Value out = Value::array();
            out.items().resize(n, Value::object());
            for (std::size_t i = 0; i < keys.array_size(); ++i) {
                auto values = get(depth + 1);
                check(values.is_array() && values.array_size() == n,
                      "Invalid binary column length");
                for (std::size_t j = 0; j < n; ++j)
                    out.items()[j][keys.array_value(i).str()] =
                        values.array_value(j);
            }
            return out;
        }
        default:
            throw std::runtime_error("Unknown binary tag");
        }
    }

  public:
    BinaryInput(const std::string &bytes, std::vector<std::string> &table)
        : s(bytes), symbols(table) {}
    Value parse() {
        auto out = get(0);
        check(p == s.size(), "Trailing binary record data");
        return out;
    }
};
} // namespace
Value BinaryDecoder::decode(const std::string &s) {
    check(s.size() <= max_record, "Binary record too large");
    return BinaryInput(s, symbols_).parse();
}
RecordReader::RecordReader(InputFile &file, bool magic_consumed) : file_(file) {
    if (!magic_consumed)
        check(file_.read_exact(sizeof(magic)) ==
                  std::string(magic, sizeof(magic)),
              "Unsupported binary file version");
}
bool RecordReader::next(Value &value) {
    auto size = file_.read(4);
    if (size.empty())
        return false;
    check(size.size() == 4, "Truncated binary record size");
    std::uint32_t length = 0;
    for (int i = 0; i < 4; ++i)
        length |= std::uint32_t(static_cast<unsigned char>(size[i])) << (8 * i);
    check(length > 0 && length <= max_record, "Invalid binary record size");
    // Only the current bounded encoded record exists alongside decoded state.
    value = decoder_.decode(file_.read_exact(length));
    return true;
}
RecordWriter::RecordWriter(OutputFile &file)
    : RecordWriter([&file](const std::string &s) { file.write(s); }) {}
RecordWriter::RecordWriter(std::function<void(const std::string &)> sink)
    : sink_(std::move(sink)) {
    sink_(std::string(magic, sizeof(magic)));
}
void RecordWriter::write(const Value &v) {
    auto data = encoder_.encode(v);
    check(!data.empty(), "Invalid empty binary record");
    std::string length;
    little(length, data.size(), 4);
    sink_(length);
    sink_(data);
}
std::string encode_records(const std::vector<Value> &values) {
    std::string out;
    RecordWriter writer([&out](const std::string &s) { out += s; });
    for (const auto &v : values)
        writer.write(v);
    return out;
}
std::vector<Value> decode_records(const std::string &s) {
    check(s.size() >= sizeof(magic) &&
              s.compare(0, sizeof(magic), std::string(magic, sizeof(magic))) ==
                  0,
          "Unsupported binary file version");
    std::size_t p = sizeof(magic);
    BinaryDecoder decoder;
    std::vector<Value> out;
    while (p < s.size()) {
        check(s.size() - p >= 4, "Truncated binary record size");
        std::uint32_t n = 0;
        for (int i = 0; i < 4; ++i)
            n |= std::uint32_t(static_cast<unsigned char>(s[p++])) << (8 * i);
        check(n > 0 && n <= max_record && n <= s.size() - p,
              "Invalid binary record size");
        out.push_back(decoder.decode(s.substr(p, n)));
        p += n;
    }
    return out;
}
namespace {
const std::set<std::string> checkpoint_tags = {"$ref", "$literal", "$f64",
                                               "$u32", "$meta"};
bool has_tag(const Value &v) {
    for (const auto &key : checkpoint_tags)
        if (v.contains(key))
            return true;
    return false;
}
bool digest_valid(const std::string &s) {
    return s.size() == 64 && std::all_of(s.begin(), s.end(), [](char c) {
               return (c >= '0' && c <= '9') || (c >= 'a' && c <= 'f');
           });
}
std::string base64(const std::string &s) {
    static const char a[] =
        "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
    std::string out;
    out.reserve((s.size() + 2) / 3 * 4);
    for (std::size_t i = 0; i < s.size(); i += 3) {
        unsigned n = static_cast<unsigned char>(s[i]) << 16;
        if (i + 1 < s.size())
            n |= static_cast<unsigned char>(s[i + 1]) << 8;
        if (i + 2 < s.size())
            n |= static_cast<unsigned char>(s[i + 2]);
        out += a[(n >> 18) & 63];
        out += a[(n >> 12) & 63];
        out += i + 1 < s.size() ? a[(n >> 6) & 63] : '=';
        out += i + 2 < s.size() ? a[n & 63] : '=';
    }
    return out;
}
std::string unbase64(const std::string &s) {
    check(s.size() % 4 == 0, "Invalid checkpoint base64");
    auto decode = [](char c) {
        if (c >= 'A' && c <= 'Z')
            return c - 'A';
        if (c >= 'a' && c <= 'z')
            return c - 'a' + 26;
        if (c >= '0' && c <= '9')
            return c - '0' + 52;
        if (c == '+')
            return 62;
        if (c == '/')
            return 63;
        return -1;
    };
    std::string out;
    for (std::size_t i = 0; i < s.size(); i += 4) {
        int a = decode(s[i]), b = decode(s[i + 1]),
            c = s[i + 2] == '=' ? 0 : decode(s[i + 2]),
            d = s[i + 3] == '=' ? 0 : decode(s[i + 3]);
        check(a >= 0 && b >= 0 && c >= 0 && d >= 0,
              "Invalid checkpoint base64");
        check((s[i + 2] != '=' || s[i + 3] == '=') &&
                  ((s[i + 2] != '=' && s[i + 3] != '=') || i + 4 == s.size()),
              "Invalid checkpoint padding");
        unsigned n = (a << 18) | (b << 12) | (c << 6) | d;
        out += char(n >> 16);
        if (s[i + 2] != '=')
            out += char((n >> 8) & 255);
        if (s[i + 3] != '=')
            out += char(n & 255);
    }
    return out;
}
class MetadataPool {
    Path folder;
    std::map<std::string, Value> cache;

  public:
    explicit MetadataPool(Path p) : folder(std::move(p)) {}
    Value load(const std::string &digest) {
        check(digest_valid(digest), "Invalid checkpoint metadata reference");
        auto found = cache.find(digest);
        if (found != cache.end())
            return found->second;
        auto raw =
            read_data(folder / (digest + ".json.xz"), 16u * 1024u * 1024u);
        check(raw.size() <= 16u * 1024u * 1024u && sha256(raw) == digest,
              "Checkpoint metadata checksum mismatch");
        auto value = parse_json(raw);
        cache[digest] = value;
        return value;
    }
    std::string store(const Value &v) {
        auto raw = json(v);
        check(raw.size() <= 16u * 1024u * 1024u,
              "Checkpoint metadata exceeds size limit");
        auto digest = sha256(raw);
        if (cache.count(digest))
            return digest;
        auto p = folder / (digest + ".json.xz");
        if (std::filesystem::exists(p))
            load(digest);
        else
            write_data(p, raw);
        cache[digest] = v;
        return digest;
    }
};
class CheckpointEncoder {
    bool binary;
    MetadataPool *pool;
    std::unordered_map<std::string, std::size_t> indices;
    bool identity_enabled = false;
    std::map<const void *, std::pair<Value, std::size_t>> identity;
    static const void *pointer(const Value &v) {
        if (auto p = std::get_if<Value::ObjectPtr>(&v.data))
            return p->get();
        if (auto p = std::get_if<Value::ArrayPtr>(&v.data))
            return p->get();
        if (auto p = std::get_if<Value::FloatArrayPtr>(&v.data))
            return p->get();
        return nullptr;
    }
    bool shaped(const Value &v) {
        if (!v.contains("signature") || !v.contains("parameters"))
            return false;
        for (const auto &entry : v.fields())
            if (entry.first != "signature" && entry.first != "parameters" &&
                entry.first != "precision" &&
                entry.first != "auxiliary_parameters" &&
                entry.first != "late_parameters")
                return false;
        return true;
    }
    Value contents(const Value &v) {
        if (std::holds_alternative<Value::ObjectPtr>(v.data)) {
            Value out = Value::object();
            if (has_tag(v)) {
                Value rows = Value::array();
                for (const auto &entry : v.fields())
                    rows.push(array(
                        {entry.first, encode(entry.second, entry.first)}));
                out["$literal"] = std::move(rows);
            } else
                for (const auto &entry : v.fields())
                    out[entry.first] = encode(entry.second, entry.first);
            return out;
        }
        if (v.is_array()) {
            auto n = v.array_size();
            bool floats = n >= 16, integers = n >= 16;
            for (std::size_t i = 0; i < n && (floats || integers); ++i) {
                auto x = v.array_value(i);
                floats &= std::holds_alternative<double>(x.data);
                integers &=
                    x.integer() && !negative(x) && x.u64() < (1ULL << 32);
            }
            if (floats || integers) {
                if (binary)
                    return v;
                std::string raw;
                for (std::size_t i = 0; i < n; ++i) {
                    auto x = v.array_value(i);
                    if (floats) {
                        check(std::isfinite(x.number()),
                              "Nonfinite checkpoint array");
                        little(raw, raw_double(x.number()), 8);
                    } else
                        little(raw, x.u64(), 4);
                }
                return object({{floats ? "$f64" : "$u32", base64(raw)}});
            }
            Value out = Value::array();
            out.items().reserve(n);
            for (std::size_t i = 0; i < n; ++i)
                out.push(encode(v.array_value(i)));
            return out;
        }
        return v;
    }

  public:
    Value shared = Value::array();
    CheckpointEncoder(bool b, MetadataPool *p) : binary(b), pool(p) {}
    Value encode_metadata(const Value &v) {
        identity_enabled = true;
        try {
            auto out = encode(v);
            identity_enabled = false;
            identity.clear();
            return out;
        } catch (...) {
            identity_enabled = false;
            identity.clear();
            throw;
        }
    }
    Value encode(const Value &v, const std::string &key = "") {
        bool container =
            v.is_array() || std::holds_alternative<Value::ObjectPtr>(v.data);
        if (pool && container &&
            (key == "config" || key == "actions" || key == "signature"))
            return object({{"$meta", pool->store(v)}});
        if (container && (key == "config" || key == "actions" ||
                          key == "model" || key == "signature" || shaped(v))) {
            auto p = pointer(v);
            auto known = identity.find(p);
            if (identity_enabled && known != identity.end())
                return object({{"$ref", std::int64_t(known->second.second)}});
            auto fingerprint = sha256(json(v, true));
            auto found = indices.find(fingerprint);
            std::size_t index;
            if (found == indices.end()) {
                auto value = contents(v);
                index = shared.array_size();
                indices[fingerprint] = index;
                shared.push(std::move(value));
            } else
                index = found->second;
            if (identity_enabled) {
                if (identity.size() >= 128)
                    identity.erase(identity.begin());
                identity[p] = {v, index};
            }
            return object({{"$ref", std::int64_t(index)}});
        }
        return contents(v);
    }
};
class CheckpointDecoder {
    const Value &shared;
    MetadataPool *pool;
    std::map<std::size_t, Value> decoded;
    std::set<std::size_t> resolving;

  public:
    CheckpointDecoder(const Value &s, MetadataPool *p) : shared(s), pool(p) {
        check(s.is_array(), "Invalid checkpoint shared table");
    }
    Value decode(const Value &v, int depth = 0) {
        check(depth <= 256, "Checkpoint nesting too deep");
        if (v.is_array()) {
            // Untagged scalar vectors are immutable transport storage. Sharing
            // their Value buffer avoids duplicating every parameter on import;
            // any later mutation detaches through Value's copy-on-write API.
            bool scalar = true;
            for (std::size_t i = 0; i < v.array_size(); ++i) {
                auto item = v.array_value(i);
                if (item.is_array() ||
                    std::holds_alternative<Value::ObjectPtr>(item.data)) {
                    scalar = false;
                    break;
                }
            }
            if (scalar)
                return v;
            Value out = Value::array();
            out.items().reserve(v.array_size());
            for (std::size_t i = 0; i < v.array_size(); ++i)
                out.push(decode(v.array_value(i), depth + 1));
            return out;
        }
        if (!std::holds_alternative<Value::ObjectPtr>(v.data))
            return v;
        if (!has_tag(v)) {
            Value out = Value::object();
            for (const auto &entry : v.fields())
                out[entry.first] = decode(entry.second, depth + 1);
            return out;
        }
        check(v.fields().size() == 1, "Invalid checkpoint tag");
        const auto &tag = v.fields()[0].first;
        const auto &data = v.fields()[0].second;
        if (tag == "$meta") {
            check(pool && std::holds_alternative<std::string>(data.data),
                  "Checkpoint requires metadata pool");
            return pool->load(data.str());
        }
        if (tag == "$ref") {
            check(data.integer() && !negative(data) &&
                      data.u64() < shared.array_size(),
                  "Invalid checkpoint reference");
            auto n = std::size_t(data.u64());
            auto found = decoded.find(n);
            if (found != decoded.end())
                return found->second;
            check(resolving.insert(n).second, "Cyclic checkpoint reference");
            auto value = decode(shared.array_value(n), depth + 1);
            resolving.erase(n);
            decoded[n] = value;
            return value;
        }
        if (tag == "$literal") {
            check(data.is_array(), "Invalid checkpoint literal");
            Value out = Value::object();
            for (std::size_t i = 0; i < data.array_size(); ++i) {
                auto pair = data.array_value(i);
                check(pair.is_array() && pair.array_size() == 2 &&
                          std::holds_alternative<std::string>(
                              pair.array_value(0).data),
                      "Invalid checkpoint literal");
                out[pair.array_value(0).str()] =
                    decode(pair.array_value(1), depth + 1);
            }
            return out;
        }
        check(std::holds_alternative<std::string>(data.data),
              "Invalid checkpoint numeric data");
        auto raw = unbase64(data.str());
        int width = tag == "$f64" ? 8 : 4;
        check(raw.size() % width == 0,
              "Invalid checkpoint numeric array length");
        Value out = Value::array();
        for (std::size_t p = 0; p < raw.size(); p += width) {
            std::uint64_t n = 0;
            for (int i = 0; i < width; ++i)
                n |= std::uint64_t(static_cast<unsigned char>(raw[p + i]))
                     << (8 * i);
            if (width == 8) {
                double d = double_raw(n);
                check(std::isfinite(d), "Nonfinite checkpoint number");
                out.push(d);
            } else
                out.push(std::int64_t(n));
        }
        return out;
    }
};
Value decode_checkpoint_payload(const Value &payload, MetadataPool *pool) {
    if (payload.integer("checkpoint_version") == 1)
        return payload;
    check(payload.integer("checkpoint_version") == 2 &&
              payload.text("checkpoint_encoding") == "wtf-checkpoint-v2",
          "Unsupported checkpoint encoding");
    CheckpointDecoder decoder(payload.at("shared"), pool);
    auto out = decoder.decode(payload.at("metadata"));
    out["brains"] = Value::object();
    for (const auto &entry : payload.at("brains").fields())
        out["brains"][entry.first] = decoder.decode(entry.second);
    check(out.integer("checkpoint_version") == 1,
          "Invalid checkpoint metadata");
    return out;
}
} // namespace
void write_checkpoint(const Path &path, const Value &provided_metadata,
                      const BrainSource &brains, bool shared_metadata) {
    Value metadata = provided_metadata;
    if (metadata.contains("brains"))
        metadata.erase("brains");
    bool binary = false;
    for (auto suffix = path; suffix.has_extension(); suffix = suffix.stem())
        if (suffix.extension() == ".bin") {
            binary = true;
            break;
        }
    bool compact = path.extension() == ".gz" || path.extension() == ".xz";
    check(!shared_metadata || binary,
          "Shared checkpoint metadata requires binary output");
    MetadataPool pool(path.parent_path() / "_metadata");
    CheckpointEncoder encoder(binary, shared_metadata ? &pool : nullptr);
    OutputFile out(path, 6, binary);
    if (binary) {
        RecordWriter writer(out);
        writer.write(object({{"kind", "checkpoint"},
                             {"version", shared_metadata ? 4 : 3},
                             {"metadata", encoder.encode_metadata(metadata)}}));
        brains([&](const std::string &id, const Value &state) {
            writer.write(object({{"kind", "brain"},
                                 {"id", id},
                                 {"state", encoder.encode(state)}}));
        });
        writer.write(object({{"kind", "shared"}, {"values", encoder.shared}}));
    } else {
        if (compact) {
            out.write("{\"checkpoint_version\":2,\"checkpoint_encoding\":\"wtf-"
                      "checkpoint-v2\",\"metadata\":" +
                      json(encoder.encode_metadata(metadata)) +
                      ",\"brains\":{");
        } else {
            auto text = json(metadata);
            check(!text.empty() && text.back() == '}',
                  "Invalid checkpoint metadata");
            text.pop_back();
            out.write(text + ",\"brains\":{");
        }
        bool first = true;
        brains([&](const std::string &id, const Value &state) {
            if (!first)
                out.write(",");
            first = false;
            out.write(json(Value(id)) + ":" +
                      json(compact ? encoder.encode(state) : state));
        });
        out.write("}");
        if (compact)
            out.write(",\"shared\":" + json(encoder.shared));
        out.write("}\n");
    }
    out.close();
}
void write_checkpoint(const Path &path, const Value &state,
                      bool shared_metadata) {
    Value metadata = state;
    metadata.erase("brains");
    write_checkpoint(
        path, metadata,
        [&state](const BrainSink &sink) {
            for (const auto &entry : state.at("brains").fields())
                sink(entry.first, entry.second);
        },
        shared_metadata);
}

Value read_checkpoint(const Path &requested) {
    Path path = requested;
    if (!std::filesystem::is_regular_file(path)) {
        std::string stem = path.filename().string();
        for (const auto &suffix :
             {".json.gz", ".json", ".bin.xz", ".bin.gz", ".bin"}) {
            std::string s = suffix;
            if (stem.size() >= s.size() &&
                stem.compare(stem.size() - s.size(), s.size(), s) == 0) {
                stem.resize(stem.size() - s.size());
                break;
            }
        }
        for (const auto &suffix :
             {".bin.xz", ".bin.gz", ".json.gz", ".json", ".bin"}) {
            auto candidate = path.parent_path() / (stem + suffix);
            if (std::filesystem::is_regular_file(candidate)) {
                path = candidate;
                break;
            }
        }
    }
    InputFile input(path);
    auto prefix = input.read(sizeof(magic));
    if (prefix == std::string(magic, sizeof(magic))) {
        RecordReader reader(input, true);
        Value header;
        check(reader.next(header), "Missing binary checkpoint header");
        check(header.text("kind") == "checkpoint" &&
                  (header.integer("version") == 3 ||
                   header.integer("version") == 4),
              "Unsupported binary checkpoint");
        // The format stores its reference table last. Numeric state arrays are
        // decoded record-by-record and retained, not the compressed file or its
        // complete decompressed byte stream. Scalar arrays share COW storage
        // when references are resolved after the footer.
        Value brains = Value::object(), shared, record;
        std::unordered_set<std::string> identifiers;
        while (reader.next(record)) {
            if (record.text("kind") == "brain" && shared.null()) {
                auto id = record.at("id").str();
                check(identifiers.insert(id).second,
                      "Duplicate checkpoint brain");
                brains.fields().emplace_back(std::move(id), record.at("state"));
            } else if (record.text("kind") == "shared" && shared.null()) {
                shared = record.at("values");
            } else {
                throw std::runtime_error("Invalid binary checkpoint record");
            }
            record = Value{};
        }
        check(!shared.null(), "Missing binary checkpoint shared table");
        MetadataPool pool(path.parent_path() / "_metadata");
        CheckpointDecoder decoder(
            shared, header.integer("version") == 4 ? &pool : nullptr);
        auto state = decoder.decode(header.at("metadata"));
        check(state.integer("checkpoint_version") == 1,
              "Invalid checkpoint metadata");
        Value decoded_brains = Value::object();
        decoded_brains.fields().reserve(brains.fields().size());
        for (auto &entry : brains.fields()) {
            decoded_brains.fields().emplace_back(entry.first,
                                                 decoder.decode(entry.second));
            entry.second = Value{};
        }
        state["brains"] = std::move(decoded_brains);
        return state;
    }
    // Legacy JSON/compact checkpoints are whole JSON documents; this explicit
    // compatibility path buffers their decoded text. Current binary recovery
    // above has only a bounded current record in addition to retained state.
    std::string raw = std::move(prefix);
    for (;;) {
        auto block = input.read(65536);
        if (block.empty())
            break;
        raw += block;
    }
    return decode_checkpoint_payload(parse_json(raw), nullptr);
}

std::pair<std::string, std::string> encode_model(const Value &model) {
    auto raw = encode_records(
        {object({{"kind", "champion_model"}, {"model", model}})});
    return {raw, sha256(raw)};
}
Value write_model(const Value &model, const Path &staging, const Path &pool,
                  const std::pair<std::string, std::string> *encoded) {
    auto owned =
        encoded ? std::pair<std::string, std::string>{} : encode_model(model);
    const auto &data = encoded ? *encoded : owned;
    check(digest_valid(data.second), "Invalid model digest");
    auto existing = pool / (data.second + ".bin.xz"),
         target = staging / "models" / existing.filename();
    if (std::filesystem::exists(existing)) {
        check(read_data(existing, data.first.size() + 1) == data.first,
              "Existing champion checksum mismatch");
    } else if (!std::filesystem::exists(target))
        write_data(target, data.first);
    return object(
        {{"signature", model.at("signature")},
         {"precision", model.contains("precision") ? model.at("precision")
                                                   : Value("float64")},
         {"weights_file", "../models/" + data.second + ".bin.xz"},
         {"sha256", data.second}});
}
void publish_models(const Path &staging, const Path &pool) {
    auto source = staging / "models";
    if (std::filesystem::exists(source)) {
        std::filesystem::create_directories(pool);
        for (const auto &entry : std::filesystem::directory_iterator(source))
            replace_file(entry.path(), pool / entry.path().filename());
        std::filesystem::remove(source);
    }
}
Value read_model(const Path &artifact_path, const Value &reference) {
    auto digest = reference.text("sha256");
    check(digest_valid(digest) && reference.text("weights_file") ==
                                      "../models/" + digest + ".bin.xz",
          "Invalid champion weight reference");
    auto root = std::filesystem::weakly_canonical(
        artifact_path.parent_path().parent_path().parent_path().parent_path());
    auto target = std::filesystem::weakly_canonical(root / "models" /
                                                    (digest + ".bin.xz"));
    check(std::mismatch(root.begin(), root.end(), target.begin(), target.end())
                  .first == root.end(),
          "Champion weights outside archive");
    auto raw = read_data(target, max_record + sizeof(magic) + 4);
    check(raw.size() <= max_record + sizeof(magic) + 4 && sha256(raw) == digest,
          "Champion weight checksum mismatch");
    auto values = decode_records(raw);
    check(values.size() == 1 && values[0].text("kind") == "champion_model",
          "Invalid champion model payload");
    auto model = values[0].at("model");
    check(equivalent(model.at("signature"), reference.at("signature")) &&
              model.text("precision", "float64") == reference.text("precision"),
          "Champion model metadata mismatch");
    return model;
}
} // namespace wtfcore::artifact
