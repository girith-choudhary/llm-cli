#include "json.h"

#include <cmath>
#include <cstdlib>
#include <cstring>

namespace uocr {
namespace {

class Parser {
public:
  Parser(const char* begin, const char* end)
      : begin_(begin), p_(begin), end_(end) {}

  bool parse(JsonValue* out, std::string* error) {
    skip_space();
    if (!parse_value(out)) {
      if (error) *error = error_ + " at offset " + std::to_string(p_ - begin_);
      return false;
    }
    skip_space();
    return true;
  }

private:
  const char* begin_ = p_;
  const char* p_;
  const char* end_;
  std::string error_;

  void skip_space() {
    while (p_ < end_ && (*p_ == ' ' || *p_ == '\n' || *p_ == '\r' || *p_ == '\t'))
      ++p_;
  }

  bool fail(const char* msg) {
    error_ = msg;
    return false;
  }

  bool parse_value(JsonValue* out) {
    skip_space();
    if (p_ >= end_) return fail("unexpected end of input");
    switch (*p_) {
      case '{': return parse_object(out);
      case '[': return parse_array(out);
      case '"': out->type = JsonValue::Type::String; return parse_string(&out->string);
      case 't':
        if (end_ - p_ >= 4 && std::strncmp(p_, "true", 4) == 0) {
          p_ += 4; out->type = JsonValue::Type::Bool; out->boolean = true; return true;
        }
        return fail("invalid literal");
      case 'f':
        if (end_ - p_ >= 5 && std::strncmp(p_, "false", 5) == 0) {
          p_ += 5; out->type = JsonValue::Type::Bool; out->boolean = false; return true;
        }
        return fail("invalid literal");
      case 'n':
        if (end_ - p_ >= 4 && std::strncmp(p_, "null", 4) == 0) {
          p_ += 4; out->type = JsonValue::Type::Null; return true;
        }
        return fail("invalid literal");
      default: return parse_number(out);
    }
  }

  bool parse_object(JsonValue* out) {
    out->type = JsonValue::Type::Object;
    ++p_; // {
    skip_space();
    if (p_ < end_ && *p_ == '}') { ++p_; return true; }
    while (p_ < end_) {
      skip_space();
      std::string key;
      if (p_ >= end_ || *p_ != '"') return fail("expected object key");
      if (!parse_string(&key)) return false;
      skip_space();
      if (p_ >= end_ || *p_ != ':') return fail("expected ':'");
      ++p_;
      JsonValue value;
      if (!parse_value(&value)) return false;
      out->object.emplace(std::move(key), std::move(value));
      skip_space();
      if (p_ < end_ && *p_ == ',') { ++p_; continue; }
      if (p_ < end_ && *p_ == '}') { ++p_; return true; }
      return fail("expected ',' or '}'");
    }
    return fail("unterminated object");
  }

  bool parse_array(JsonValue* out) {
    out->type = JsonValue::Type::Array;
    ++p_; // [
    skip_space();
    if (p_ < end_ && *p_ == ']') { ++p_; return true; }
    while (p_ < end_) {
      JsonValue value;
      if (!parse_value(&value)) return false;
      out->array.push_back(std::move(value));
      skip_space();
      if (p_ < end_ && *p_ == ',') { ++p_; continue; }
      if (p_ < end_ && *p_ == ']') { ++p_; return true; }
      return fail("expected ',' or ']'");
    }
    return fail("unterminated array");
  }

  static void append_utf8(std::string* out, uint32_t cp) {
    if (cp < 0x80) {
      out->push_back(static_cast<char>(cp));
    } else if (cp < 0x800) {
      out->push_back(static_cast<char>(0xC0 | (cp >> 6)));
      out->push_back(static_cast<char>(0x80 | (cp & 0x3F)));
    } else if (cp < 0x10000) {
      out->push_back(static_cast<char>(0xE0 | (cp >> 12)));
      out->push_back(static_cast<char>(0x80 | ((cp >> 6) & 0x3F)));
      out->push_back(static_cast<char>(0x80 | (cp & 0x3F)));
    } else {
      out->push_back(static_cast<char>(0xF0 | (cp >> 18)));
      out->push_back(static_cast<char>(0x80 | ((cp >> 12) & 0x3F)));
      out->push_back(static_cast<char>(0x80 | ((cp >> 6) & 0x3F)));
      out->push_back(static_cast<char>(0x80 | (cp & 0x3F)));
    }
  }

  bool parse_string(std::string* out) {
    ++p_; // opening quote
    out->clear();
    while (p_ < end_) {
      char c = *p_++;
      if (c == '"') return true;
      if (c != '\\') { out->push_back(c); continue; }
      if (p_ >= end_) return fail("unterminated escape");
      char e = *p_++;
      switch (e) {
        case '"': out->push_back('"'); break;
        case '\\': out->push_back('\\'); break;
        case '/': out->push_back('/'); break;
        case 'b': out->push_back('\b'); break;
        case 'f': out->push_back('\f'); break;
        case 'n': out->push_back('\n'); break;
        case 'r': out->push_back('\r'); break;
        case 't': out->push_back('\t'); break;
        case 'u': {
          uint32_t cp = 0;
          for (int i = 0; i < 4; ++i) {
            if (p_ >= end_) return fail("bad \\u escape");
            char h = *p_++;
            cp <<= 4;
            if (h >= '0' && h <= '9') cp |= static_cast<uint32_t>(h - '0');
            else if (h >= 'a' && h <= 'f') cp |= static_cast<uint32_t>(h - 'a' + 10);
            else if (h >= 'A' && h <= 'F') cp |= static_cast<uint32_t>(h - 'A' + 10);
            else return fail("bad \\u escape");
          }
          append_utf8(out, cp);
          break;
        }
        default: return fail("unknown escape");
      }
    }
    return fail("unterminated string");
  }

  bool parse_number(JsonValue* out) {
    const char* start = p_;
    if (p_ < end_ && (*p_ == '-' || *p_ == '+')) ++p_;
    while (p_ < end_ && ((*p_ >= '0' && *p_ <= '9') || *p_ == '.' || *p_ == 'e' ||
                        *p_ == 'E' || *p_ == '-' || *p_ == '+'))
      ++p_;
    if (start == p_) return fail("invalid value");
    std::string text(start, p_);
    char* end = nullptr;
    double value = std::strtod(text.c_str(), &end);
    if (end == text.c_str() || *end != '\0') return fail("invalid number");
    out->type = JsonValue::Type::Number;
    out->number = value;
    return true;
  }
};

} // namespace

const JsonValue* JsonValue::get(const std::string& key) const {
  if (type != Type::Object) return nullptr;
  auto it = object.find(key);
  return it == object.end() ? nullptr : &it->second;
}

bool parse_json(const char* begin, const char* end, JsonValue* out,
                std::string* error) {
  Parser parser(begin, end);
  return parser.parse(out, error);
}

bool parse_json(const std::string& text, JsonValue* out, std::string* error) {
  return parse_json(text.data(), text.data() + text.size(), out, error);
}

} // namespace uocr
