#pragma once

#include <map>
#include <string>
#include <vector>

namespace uocr {

// Minimal JSON value used to read safetensors headers and the model index.
struct JsonValue {
  enum class Type { Null, Bool, Number, String, Array, Object };

  Type type = Type::Null;
  bool boolean = false;
  double number = 0.0;
  std::string string;
  std::vector<JsonValue> array;
  std::map<std::string, JsonValue> object;

  bool is_object() const { return type == Type::Object; }
  bool is_array() const { return type == Type::Array; }
  bool is_string() const { return type == Type::String; }
  bool is_number() const { return type == Type::Number; }

  const JsonValue* get(const std::string& key) const;
};

bool parse_json(const char* begin, const char* end, JsonValue* out,
                std::string* error);
bool parse_json(const std::string& text, JsonValue* out, std::string* error);

} // namespace uocr
