#pragma once
// ─────────────────────────────────────────────────────────────────────────────
//  SimpleJson — minimal recursive-descent JSON parser
//
//  No external dependencies. Supports the exact JSON format produced by
//  GradientBooster::dump_model_json() / DecisionTree::dump_json().
//
//  Supported types: object, array, string, number (double), bool, null.
//
//  Usage:
//    auto root = SimpleJson::parse(json_text);
//    double v = root["base_score"].as_double();
//    for (auto& tree : root["trees"].as_array()) { ... }
// ─────────────────────────────────────────────────────────────────────────────
#include <string>
#include <vector>
#include <unordered_map>
#include <stdexcept>
#include <cctype>
#include <cstdlib>
#include <memory>

namespace xgb {

struct JsonValue {
    enum class Type { Null, Bool, Number, String, Array, Object };

    Type type{Type::Null};
    double number{0.0};
    bool   boolean{false};
    std::string str;
    std::vector<JsonValue> array;
    std::unordered_map<std::string, JsonValue> object;

    // ── Constructors ──────────────────────────────────────────────────────
    JsonValue() = default;
    explicit JsonValue(double d)      : type(Type::Number), number(d)   {}
    explicit JsonValue(bool   b)      : type(Type::Bool),   boolean(b)  {}
    explicit JsonValue(std::string s) : type(Type::String), str(std::move(s)) {}

    // ── Type tests ────────────────────────────────────────────────────────
    bool is_null()   const { return type == Type::Null; }
    bool is_number() const { return type == Type::Number; }
    bool is_bool()   const { return type == Type::Bool; }
    bool is_string() const { return type == Type::String; }
    bool is_array()  const { return type == Type::Array; }
    bool is_object() const { return type == Type::Object; }

    // ── Value accessors ───────────────────────────────────────────────────
    double      as_double() const { return number; }
    float       as_float()  const { return static_cast<float>(number); }
    int         as_int()    const { return static_cast<int>(number); }
    bool        as_bool()   const { return boolean; }
    const std::string& as_string()  const { return str; }

    const std::vector<JsonValue>& as_array() const { return array; }
          std::vector<JsonValue>& as_array()       { return array; }

    // ── Object key access ─────────────────────────────────────────────────
    bool has(const std::string& key) const {
        return type == Type::Object && object.count(key) > 0;
    }
    const JsonValue& operator[](const std::string& key) const {
        auto it = object.find(key);
        if (it == object.end())
            throw std::runtime_error("JSON key not found: " + key);
        return it->second;
    }
    JsonValue& operator[](const std::string& key) {
        return object[key];
    }
};

// ─────────────────────────────────────────────────────────────────────────────
//  Parser — recursive descent over a string_view-like cursor
// ─────────────────────────────────────────────────────────────────────────────
class SimpleJson {
public:
    static JsonValue parse(const std::string& text) {
        SimpleJson p(text);
        p.skip_ws();
        JsonValue v = p.parse_value();
        return v;
    }

private:
    const std::string& text_;
    size_t pos_{0};

    explicit SimpleJson(const std::string& t) : text_(t) {}

    // ── Whitespace ────────────────────────────────────────────────────────
    void skip_ws() {
        while (pos_ < text_.size() && std::isspace((unsigned char)text_[pos_]))
            ++pos_;
    }

    char peek() const {
        if (pos_ >= text_.size()) return '\0';
        return text_[pos_];
    }

    char consume() {
        if (pos_ >= text_.size())
            throw std::runtime_error("Unexpected end of JSON");
        return text_[pos_++];
    }

    void expect(char c) {
        skip_ws();
        char got = consume();
        if (got != c)
            throw std::runtime_error(std::string("Expected '") + c + "' got '" + got + "'");
    }

    // ── Dispatch ──────────────────────────────────────────────────────────
    JsonValue parse_value() {
        skip_ws();
        char c = peek();
        if (c == '{')  return parse_object();
        if (c == '[')  return parse_array();
        if (c == '"')  return parse_string_value();
        if (c == 't' || c == 'f') return parse_bool();
        if (c == 'n')  return parse_null();
        return parse_number();
    }

    // ── Object ────────────────────────────────────────────────────────────
    JsonValue parse_object() {
        expect('{');
        JsonValue v;
        v.type = JsonValue::Type::Object;
        skip_ws();
        if (peek() == '}') { consume(); return v; }
        while (true) {
            skip_ws();
            expect('"');
            std::string key = parse_raw_string();
            expect(':');
            skip_ws();
            v.object[key] = parse_value();
            skip_ws();
            char sep = peek();
            if (sep == ',') { consume(); continue; }
            if (sep == '}') { consume(); break; }
            throw std::runtime_error("Expected ',' or '}' in object");
        }
        return v;
    }

    // ── Array ─────────────────────────────────────────────────────────────
    JsonValue parse_array() {
        expect('[');
        JsonValue v;
        v.type = JsonValue::Type::Array;
        skip_ws();
        if (peek() == ']') { consume(); return v; }
        while (true) {
            skip_ws();
            v.array.push_back(parse_value());
            skip_ws();
            char sep = peek();
            if (sep == ',') { consume(); continue; }
            if (sep == ']') { consume(); break; }
            throw std::runtime_error("Expected ',' or ']' in array");
        }
        return v;
    }

    // ── String ────────────────────────────────────────────────────────────
    JsonValue parse_string_value() {
        expect('"');
        return JsonValue(parse_raw_string());
    }

    // Parse string content after opening quote, leaving pos after closing quote
    std::string parse_raw_string() {
        std::string result;
        while (pos_ < text_.size()) {
            char c = consume();
            if (c == '"') return result;
            if (c == '\\') {
                char esc = consume();
                switch (esc) {
                    case '"':  result += '"';  break;
                    case '\\': result += '\\'; break;
                    case '/':  result += '/';  break;
                    case 'n':  result += '\n'; break;
                    case 'r':  result += '\r'; break;
                    case 't':  result += '\t'; break;
                    default:   result += esc;  break;
                }
            } else {
                result += c;
            }
        }
        throw std::runtime_error("Unterminated string in JSON");
    }

    // ── Number ────────────────────────────────────────────────────────────
    JsonValue parse_number() {
        size_t start = pos_;
        if (peek() == '-') ++pos_;
        while (pos_ < text_.size() && std::isdigit((unsigned char)text_[pos_])) ++pos_;
        if (pos_ < text_.size() && text_[pos_] == '.') {
            ++pos_;
            while (pos_ < text_.size() && std::isdigit((unsigned char)text_[pos_])) ++pos_;
        }
        if (pos_ < text_.size() && (text_[pos_] == 'e' || text_[pos_] == 'E')) {
            ++pos_;
            if (pos_ < text_.size() && (text_[pos_] == '+' || text_[pos_] == '-')) ++pos_;
            while (pos_ < text_.size() && std::isdigit((unsigned char)text_[pos_])) ++pos_;
        }
        std::string num_str = text_.substr(start, pos_ - start);
        if (num_str.empty())
            throw std::runtime_error("Expected number at pos " + std::to_string(start));
        double val = std::stod(num_str);
        return JsonValue(val);
    }

    // ── Bool ──────────────────────────────────────────────────────────────
    JsonValue parse_bool() {
        if (text_.substr(pos_, 4) == "true") {
            pos_ += 4;
            return JsonValue(true);
        }
        if (text_.substr(pos_, 5) == "false") {
            pos_ += 5;
            return JsonValue(false);
        }
        throw std::runtime_error("Expected 'true' or 'false'");
    }

    // ── Null ──────────────────────────────────────────────────────────────
    JsonValue parse_null() {
        if (text_.substr(pos_, 4) == "null") {
            pos_ += 4;
            JsonValue v;
            v.type = JsonValue::Type::Null;
            return v;
        }
        throw std::runtime_error("Expected 'null'");
    }
};

} // namespace xgb
