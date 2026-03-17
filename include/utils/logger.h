#pragma once
#include <string>
#include <sstream>
#include <iostream>
#include <chrono>
#include <iomanip>

namespace xgb {

// ─────────────────────────────────────────────
//  LogLevel
// ─────────────────────────────────────────────
enum class LogLevel { DEBUG = 0, INFO, WARNING, ERROR };

// ─────────────────────────────────────────────
//  Logger  (singleton-ish, thread-safe for output)
// ─────────────────────────────────────────────
class Logger {
public:
    static Logger& instance();

    void set_level(LogLevel level) { min_level_ = level; }
    void set_silent(bool s)        { silent_ = s; }

    void log(LogLevel level, const std::string& msg,
             const char* file = nullptr, int line = 0);

    // Convenience wrappers ────────────────────
    void debug  (const std::string& msg) { log(LogLevel::DEBUG,   msg); }
    void info   (const std::string& msg) { log(LogLevel::INFO,    msg); }
    void warning(const std::string& msg) { log(LogLevel::WARNING, msg); }
    void error  (const std::string& msg) { log(LogLevel::ERROR,   msg); }

private:
    Logger() = default;
    LogLevel min_level_{LogLevel::INFO};
    bool silent_{false};

    static const char* level_str(LogLevel l);
    static std::string timestamp();
};

// ─────────────────────────────────────────────
//  Convenience macros
// ─────────────────────────────────────────────
#define XGB_LOG_DEBUG(msg)                                   \
    ::xgb::Logger::instance().log(                           \
        ::xgb::LogLevel::DEBUG, (msg), __FILE__, __LINE__)

#define XGB_LOG_INFO(msg)                                    \
    ::xgb::Logger::instance().log(                           \
        ::xgb::LogLevel::INFO, (msg), __FILE__, __LINE__)

#define XGB_LOG_WARN(msg)                                    \
    ::xgb::Logger::instance().log(                           \
        ::xgb::LogLevel::WARNING, (msg), __FILE__, __LINE__)

#define XGB_LOG_ERROR(msg)                                   \
    ::xgb::Logger::instance().log(                           \
        ::xgb::LogLevel::ERROR, (msg), __FILE__, __LINE__)

// Stream-style helper ─────────────────────────
struct LogStream {
    std::ostringstream oss;
    LogLevel level;
    explicit LogStream(LogLevel l) : level(l) {}
    ~LogStream() { Logger::instance().log(level, oss.str()); }
    template<typename T>
    LogStream& operator<<(const T& v) { oss << v; return *this; }
};

#define XGB_INFO  ::xgb::LogStream(::xgb::LogLevel::INFO)
#define XGB_DEBUG ::xgb::LogStream(::xgb::LogLevel::DEBUG)

} // namespace xgb
