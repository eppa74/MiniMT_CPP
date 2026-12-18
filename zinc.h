#ifndef ZINC_H
#define ZINC_H

#if defined(_WIN32)
    #define ZINC_PLATFORM_WINDOWS
#elif defined(__ANDROID__)
    #define ZINC_PLATFORM_ANDROID
#elif defined(__APPLE__)
    #include <TargetConditionals.h>
    #if TARGET_OS_IPHONE
        #define ZINC_PLATFORM_IOS
    #else
        #define ZINC_PLATFORM_MACOS
    #endif
#elif defined(__linux__)
    #define ZINC_PLATFORM_LINUX
#endif

#include <iostream>
#include <iomanip>
#include <string>
#include <vector>
#include <list>
#include <map>
#include <unordered_map>
#include <unordered_set>
#include <set>
#include <queue>
#include <stack>
#include <deque>
#include <array>
#include <tuple>
#include <memory>
#include <chrono>
#include <ctime>
#include <thread>
#include <random>
#include <cstdint>
#include <cstddef>
#include <cstring>
#include <cstdio>
#include <cstdlib>
#include <cctype>
#include <limits>
#include <fstream>
#include <sstream>
#include <functional>
#include <algorithm>
#include <numeric>
#include <cmath>
#include <new>
#include <stdexcept>
#include <filesystem>

#ifdef ZINC_PLATFORM_WINDOWS
    #ifndef NOMINMAX
        #define NOMINMAX
    #endif
    #ifndef WIN32_LEAN_AND_MEAN
        #define WIN32_LEAN_AND_MEAN
    #endif
    #include <windows.h>
#else
    #include <unistd.h>
    #include <sys/stat.h>
    #include <time.h>
#endif

namespace fs = std::filesystem;

using i8  = std::int8_t;
using u8  = std::uint8_t;
using i16 = std::int16_t;
using u16 = std::uint16_t;
using i32 = std::int32_t;
using u32 = std::uint32_t;
using i64 = std::int64_t;
using u64 = std::uint64_t;
using f32 = float;
using f64 = double;
using str = std::string;
using cstr = const char*;

template<class T> using Vec = std::vector<T>;
template<class T> using List = std::list<T>;
template<class T> using Set = std::set<T>;
template<class T> using USet = std::unordered_set<T>;
template<class K, class V> using Map = std::map<K, V>;
template<class K, class V> using UMap = std::unordered_map<K, V>;
template<class T> using Queue = std::queue<T>;
template<class T> using Stack = std::stack<T>;
template<class T> using Deque = std::deque<T>;
template<class T, size_t N> using Arr = std::array<T, N>;
template<class... Ts> using Tup = std::tuple<Ts...>;

template<class T> using UP = std::unique_ptr<T>;
template<class T> using SP = std::shared_ptr<T>;
template<class T> using WP = std::weak_ptr<T>;

template<class T, class... Args>
inline auto mkup(Args&&... args) {
    return std::make_unique<T>(std::forward<Args>(args)...);
}

template<class T, class... Args>
inline auto mksp(Args&&... args) {
    return std::make_shared<T>(std::forward<Args>(args)...);
}

template<typename... Args>
inline void print(Args&&... args) {
    (std::cout << ... << args);
}

template<typename... Args>
inline void println(Args&&... args) {
    (std::cout << ... << args) << '\n';
}

template<typename T>
inline str fmt_one(const T& v, const str& spec) {
    if (spec.empty()) {
        std::ostringstream oss;
        oss << v;
        return oss.str();
    }
    if (!spec.empty() && spec[0] == ':') {
        if (spec.back() == 'f') {
            int prec = 4;
            auto dot = spec.find('.');
            if (dot != str::npos) {
                try {
                    prec = std::stoi(spec.substr(dot + 1, spec.size() - dot - 2));
                } catch (...) {}
            }
            std::ostringstream oss;
            oss << std::fixed << std::setprecision(prec) << v;
            return oss.str();
        }
    }
    std::ostringstream oss;
    oss << v;
    return oss.str();
}

template<typename... Args>
inline str format(const str& fmt_str, Args&&... args) {
    std::ostringstream oss;
    size_t pos = 0;

    auto append_arg = [&](const auto& arg) {
        auto brace = fmt_str.find('{', pos);
        if (brace == str::npos) return;
        auto end = fmt_str.find('}', brace);
        if (end == str::npos) return;

        str spec = fmt_str.substr(brace + 1, end - brace - 1);
        oss << fmt_str.substr(pos, brace - pos);
        oss << fmt_one(arg, spec);
        pos = end + 1;
    };

    (append_arg(args), ...);
    oss << fmt_str.substr(pos);
    return oss.str();
}

namespace console {
    inline constexpr cstr RESET  = "\033[0m";
    inline constexpr cstr RED    = "\033[31m";
    inline constexpr cstr GREEN  = "\033[32m";
    inline constexpr cstr YELLOW = "\033[33m";
    inline constexpr cstr BLUE   = "\033[34m";
}

template<typename... Args>
inline void print_info(Args&&... args) {
    print(console::BLUE, "[INFO] ", console::RESET);
    println(std::forward<Args>(args)...);
}

template<typename... Args>
inline void print_warn(Args&&... args) {
    print(console::YELLOW, "[WARN] ", console::RESET);
    println(std::forward<Args>(args)...);
}

template<typename... Args>
inline void print_error(Args&&... args) {
    print(console::RED, "[ERROR] ", console::RESET);
    println(std::forward<Args>(args)...);
}

template<typename... Args>
inline void print_ok(Args&&... args) {
    print(console::GREEN, "[OK] ", console::RESET);
    println(std::forward<Args>(args)...);
}

template<typename... Args>
inline void print_success(Args&&... args) {
    print_ok(std::forward<Args>(args)...);
}

class Path {
    fs::path p_;
public:
    Path() = default;
    Path(const str& s) : p_(s) {}
    Path(const char* s) : p_(s ? s : "") {}
    Path(const fs::path& p) : p_(p) {}

    static Path join(const Path& a, const Path& b) {
        return Path(a.p_ / b.p_);
    }

    static Path join(const str& a, const str& b) {
        return Path(fs::path(a) / fs::path(b));
    }

    str string() const { return p_.string(); }

    bool exists() const {
        std::error_code ec;
        return fs::exists(p_, ec) && !ec;
    }

    bool is_file() const {
        std::error_code ec;
        return fs::is_regular_file(p_, ec) && !ec;
    }

    bool is_dir() const {
        std::error_code ec;
        return fs::is_directory(p_, ec) && !ec;
    }

    size_t size() const {
        std::error_code ec;
        auto s = fs::file_size(p_, ec);
        return ec ? 0 : (size_t)s;
    }

    Path parent() const { return Path(p_.parent_path()); }
    Path filename() const { return Path(p_.filename()); }
    Path stem() const { return Path(p_.stem()); }
    Path ext() const { return Path(p_.extension()); }

    bool mkdir() const {
        std::error_code ec;
        fs::create_directories(p_, ec);
        return !ec;
    }

    bool remove() const {
        std::error_code ec;
        return fs::remove(p_, ec);
    }

    bool rename(const Path& to) const {
        std::error_code ec;
        fs::rename(p_, to.p_, ec);
        if (ec) {
            fs::remove(to.p_, ec);
            ec.clear();
            fs::rename(p_, to.p_, ec);
            return !ec;
        }
        return true;
    }

    Vec<Path> list() const {
        Vec<Path> out;
        std::error_code ec;
        if (!fs::is_directory(p_, ec)) return out;
        for (const auto& e : fs::directory_iterator(p_, ec)) {
            if (ec) break;
            out.push_back(Path(e.path()));
        }
        return out;
    }

    Path operator/(const Path& other) const {
        return Path(p_ / other.p_);
    }

    Path& operator/=(const Path& other) {
        p_ /= other.p_;
        return *this;
    }

    bool operator==(const Path& o) const { return p_ == o.p_; }
    bool operator!=(const Path& o) const { return p_ != o.p_; }

    friend std::ostream& operator<<(std::ostream& os, const Path& p) {
        return os << p.string();
    }
};

inline Path cwd() {
    std::error_code ec;
    auto p = fs::current_path(ec);
    return ec ? Path(".") : Path(p);
}

inline str read_file(const Path& path) {
    std::ifstream f(path.string(), std::ios::binary);
    if (!f) return {};
    return str((std::istreambuf_iterator<char>(f)),
               std::istreambuf_iterator<char>());
}

inline Vec<u8> read_file_bytes(const Path& path) {
    std::ifstream f(path.string(), std::ios::binary);
    if (!f) return {};
    f.seekg(0, std::ios::end);
    auto n = f.tellg();
    f.seekg(0, std::ios::beg);
    if (n <= 0) return {};
    Vec<u8> out((size_t)n);
    f.read(reinterpret_cast<char*>(out.data()), n);
    return out;
}

inline bool write_file(const Path& path, const str& content) {
    std::ofstream f(path.string(), std::ios::binary);
    if (!f) return false;
    f.write(content.data(), (std::streamsize)content.size());
    return f.good();
}

inline bool write_file_bytes(const Path& path, const Vec<u8>& bytes) {
    std::ofstream f(path.string(), std::ios::binary);
    if (!f) return false;
    f.write(reinterpret_cast<const char*>(bytes.data()),
            (std::streamsize)bytes.size());
    return f.good();
}

inline Vec<str> read_lines(const Path& path) {
    Vec<str> out;
    std::ifstream f(path.string());
    if (!f) return out;
    str line;
    while (std::getline(f, line)) out.push_back(line);
    return out;
}

inline bool write_file_atomic(const Path& path, const str& content) {
    Path tmp = path.parent() / Path(path.filename().string() + ".tmp");
    if (!write_file(tmp, content)) return false;
    if (!tmp.rename(path)) {
        tmp.remove();
        return false;
    }
    return true;
}

inline void sleep_ms(i32 ms) {
    std::this_thread::sleep_for(std::chrono::milliseconds(ms));
}

inline i64 timestamp_ms() {
    return std::chrono::duration_cast<std::chrono::milliseconds>(
        std::chrono::system_clock::now().time_since_epoch()).count();
}

inline str format_time(const str& fmt = "%Y-%m-%d %H:%M:%S") {
    std::time_t t = std::time(nullptr);
    std::tm tm{};
#ifdef ZINC_PLATFORM_WINDOWS
    localtime_s(&tm, &t);
#else
    localtime_r(&t, &tm);
#endif
    char buf[128];
    std::strftime(buf, sizeof(buf), fmt.c_str(), &tm);
    return str(buf);
}

class Timer {
    std::chrono::steady_clock::time_point start_;
    str name_;
    bool print_on_destroy_;
public:
    explicit Timer(str name = "", bool print_on_destroy = true)
        : start_(std::chrono::steady_clock::now()),
          name_(std::move(name)),
          print_on_destroy_(print_on_destroy) {}

    ~Timer() {
        if (print_on_destroy_ && !name_.empty()) {
            print_info(format("{} took {:.2f} ms", name_, elapsed_ms()));
        }
    }

    void restart() { start_ = std::chrono::steady_clock::now(); }

    f64 elapsed_ms() const {
        return std::chrono::duration<f64, std::milli>(
            std::chrono::steady_clock::now() - start_).count();
    }

    f64 elapsed_s() const {
        return std::chrono::duration<f64>(
            std::chrono::steady_clock::now() - start_).count();
    }
};

class Random {
    std::mt19937_64 gen_;
public:
    Random() {
        std::random_device rd;
        if (rd.entropy() > 0) gen_.seed(rd());
        else gen_.seed((u64)timestamp_ms());
    }

    explicit Random(u64 seed) : gen_(seed) {}

    i64 next_i64(i64 min, i64 max) {
        return std::uniform_int_distribution<i64>(min, max)(gen_);
    }

    i64 next_i64(i64 max) { return next_i64(0, max); }

    f64 next_f64(f64 min = 0.0, f64 max = 1.0) {
        return std::uniform_real_distribution<f64>(min, max)(gen_);
    }

    bool next_bool() { return next_i64(0, 1) == 1; }

    template<class C>
    void shuffle(C& c) {
        std::shuffle(c.begin(), c.end(), gen_);
    }

    template<class C>
    auto& choice(C& c) {
        return c[(size_t)next_i64(0, (i64)c.size() - 1)];
    }
};

inline Random& global_random() {
    static Random rnd;
    return rnd;
}

inline Vec<str> split(const str& s, char delim) {
    Vec<str> out;
    std::stringstream ss(s);
    str item;
    while (std::getline(ss, item, delim)) {
        if (!item.empty()) out.push_back(item);
    }
    return out;
}

inline str trim(const str& s) {
    auto start = s.find_first_not_of(" \t\n\r\f\v");
    if (start == str::npos) return "";
    auto end = s.find_last_not_of(" \t\n\r\f\v");
    return s.substr(start, end - start + 1);
}

inline str replace_all(str s, const str& from, const str& to) {
    if (from.empty()) return s;
    size_t pos = 0;
    while ((pos = s.find(from, pos)) != str::npos) {
        s.replace(pos, from.size(), to);
        pos += to.size();
    }
    return s;
}

inline bool starts_with(const str& s, const str& prefix) {
    return s.size() >= prefix.size() &&
           s.compare(0, prefix.size(), prefix) == 0;
}

inline bool ends_with(const str& s, const str& suffix) {
    return s.size() >= suffix.size() &&
           s.compare(s.size() - suffix.size(), suffix.size(), suffix) == 0;
}

inline constexpr f64 PI = 3.14159265358979323846;
inline constexpr f64 EPSILON = 1e-9;

template<typename T>
inline T clamp(T v, T lo, T hi) {
    return std::max(lo, std::min(v, hi));
}

template<typename T>
inline T lerp(T a, T b, f64 t) {
    return a + static_cast<T>((b - a) * t);
}

template<typename T>
inline bool approx_eq(T a, T b, T eps = static_cast<T>(EPSILON)) {
    return std::abs(a - b) <= eps * std::max({T(1), std::abs(a), std::abs(b)});
}

template<class F>
class ScopeGuard {
    F f_;
    bool active_ = true;
public:
    explicit ScopeGuard(F f) : f_(std::move(f)) {}
    ~ScopeGuard() { if (active_) { try { f_(); } catch (...) {} } }
    void dismiss() { active_ = false; }
    ScopeGuard(const ScopeGuard&) = delete;
    ScopeGuard& operator=(const ScopeGuard&) = delete;
    ScopeGuard(ScopeGuard&& o) noexcept
        : f_(std::move(o.f_)), active_(o.active_) {
        o.active_ = false;
    }
};

template<class F>
inline auto scope_guard(F&& f) {
    return ScopeGuard<std::decay_t<F>>(std::forward<F>(f));
}

#define ZINC_CONCAT_IMPL(a, b) a##b
#define ZINC_CONCAT(a, b) ZINC_CONCAT_IMPL(a, b)
#define ZINC_DEFER(...) \
    auto ZINC_CONCAT(_zinc_defer_, __LINE__) = \
        scope_guard([&]() { __VA_ARGS__; })

class Args {
    Vec<str> args_;
    UMap<str, str> opts_;
public:
    Args(int argc, char** argv) {
        for (int i = 0; i < argc; ++i) {
            args_.push_back(argv[i] ? argv[i] : "");
        }
        for (size_t i = 1; i < args_.size(); ++i) {
            const str& a = args_[i];
            if (starts_with(a, "--")) {
                size_t eq = a.find('=');
                if (eq != str::npos) {
                    opts_[a.substr(2, eq - 2)] = a.substr(eq + 1);
                } else if (i + 1 < args_.size() && !starts_with(args_[i + 1], "-")) {
                    opts_[a.substr(2)] = args_[i + 1];
                    ++i;
                } else {
                    opts_[a.substr(2)] = "true";
                }
            } else if (starts_with(a, "-") && a.size() > 1) {
                for (size_t j = 1; j < a.size(); ++j) {
                    str key(1, a[j]);
                    if (i + 1 < args_.size() && !starts_with(args_[i + 1], "-")) {
                        opts_[key] = args_[i + 1];
                        if (j + 1 == a.size()) ++i;
                    } else {
                        opts_[key] = "true";
                    }
                }
            }
        }
    }

    bool has(const str& name) const {
        str key = starts_with(name, "--") ? name.substr(2)
                : starts_with(name, "-") ? name.substr(1)
                : name;
        return opts_.find(key) != opts_.end();
    }

    str value(const str& name, const str& def = "") const {
        str key = starts_with(name, "--") ? name.substr(2)
                : starts_with(name, "-") ? name.substr(1)
                : name;
        auto it = opts_.find(key);
        return it == opts_.end() ? def : it->second;
    }
};

#define ZINC_MAIN int main(int argc, char** argv)

#ifndef NDEBUG
    #define ZINC_ASSERT(...) \
        do { \
            if (!(__VA_ARGS__)) { \
                print_error(format("ASSERT failed: {} at {}:{}", \
                                   #__VA_ARGS__, __FILE__, __LINE__)); \
                std::abort(); \
            } \
        } while(0)
    #define ZINC_DEBUG_PRINT(...) println(__VA_ARGS__)
#else
    #define ZINC_ASSERT(...) ((void)0)
    #define ZINC_DEBUG_PRINT(...) ((void)0)
#endif

#ifdef ZINC_PLATFORM_WINDOWS
inline void enable_utf8_console() {
    SetConsoleOutputCP(CP_UTF8);
    SetConsoleCP(CP_UTF8);
}
#else
inline void enable_utf8_console() {}
#endif

#endif // ZINC_H