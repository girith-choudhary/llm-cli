#include "bpe.h"

#include <algorithm>
#include <climits>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <sstream>
#include <stdexcept>
#include <string>
#include <string_view>
#include <unordered_map>
#include <utility>
#include <vector>

namespace llm {
namespace {

std::string utf8_encode(uint32_t cp) {
  std::string out;
  if (cp < 0x80) {
    out += static_cast<char>(cp);
  } else if (cp < 0x800) {
    out += static_cast<char>(0xC0 | (cp >> 6));
    out += static_cast<char>(0x80 | (cp & 0x3F));
  } else if (cp < 0x10000) {
    out += static_cast<char>(0xE0 | (cp >> 12));
    out += static_cast<char>(0x80 | ((cp >> 6) & 0x3F));
    out += static_cast<char>(0x80 | (cp & 0x3F));
  } else {
    out += static_cast<char>(0xF0 | (cp >> 18));
    out += static_cast<char>(0x80 | ((cp >> 12) & 0x3F));
    out += static_cast<char>(0x80 | ((cp >> 6) & 0x3F));
    out += static_cast<char>(0x80 | (cp & 0x3F));
  }
  return out;
}

bool printable_byte(int b) {
  return (b >= 33 && b <= 126) || (b >= 161 && b <= 172) || (b >= 174 && b <= 255);
}

const std::vector<std::string> &byte_to_char() {
  static const std::vector<std::string> table = [] {
    std::vector<std::string> out(256);
    int extra = 0;
    for (int b = 0; b < 256; ++b) {
      out[static_cast<size_t>(b)] =
          printable_byte(b) ? std::string(1, static_cast<char>(b))
                            : utf8_encode(static_cast<uint32_t>(256 + extra++));
    }
    return out;
  }();
  return table;
}

const std::unordered_map<std::string, unsigned char> &char_to_byte() {
  static const std::unordered_map<std::string, unsigned char> table = [] {
    std::unordered_map<std::string, unsigned char> out;
    const std::vector<std::string> &forward = byte_to_char();
    for (size_t b = 0; b < forward.size(); ++b) {
      out.emplace(forward[b], static_cast<unsigned char>(b));
    }
    return out;
  }();
  return table;
}

size_t utf8_length(unsigned char c) {
  if (c < 0x80) return 1;
  if ((c >> 5) == 0x6) return 2;
  if ((c >> 4) == 0xE) return 3;
  return 4;
}

bool read_file(const std::string &path, std::string *out, std::string *error) {
  std::ifstream in(path, std::ios::binary);
  if (!in) {
    *error = path + ": cannot open";
    return false;
  }
  std::ostringstream buffer;
  buffer << in.rdbuf();
  *out = buffer.str();
  return true;
}

// Minimal JSON reader: enough for tokenizer.json and vocab.json.
class JsonReader {
 public:
  explicit JsonReader(std::string_view text) : text_(text) {}

  void skip_ws() {
    while (pos_ < text_.size() &&
           std::isspace(static_cast<unsigned char>(text_[pos_]))) {
      ++pos_;
    }
  }

  bool peek(char c) const { return pos_ < text_.size() && text_[pos_] == c; }

  bool consume(char c) {
    skip_ws();
    if (peek(c)) {
      ++pos_;
      return true;
    }
    return false;
  }

  bool parse_string(std::string *out) {
    skip_ws();
    if (!peek('"')) return false;
    ++pos_;
    out->clear();
    while (pos_ < text_.size()) {
      const char c = text_[pos_++];
      if (c == '"') return true;
      if (c != '\\') {
        *out += c;
        continue;
      }
      if (pos_ >= text_.size()) return false;
      const char escape = text_[pos_++];
      switch (escape) {
        case '"': *out += '"'; break;
        case '\\': *out += '\\'; break;
        case '/': *out += '/'; break;
        case 'b': *out += '\b'; break;
        case 'f': *out += '\f'; break;
        case 'n': *out += '\n'; break;
        case 'r': *out += '\r'; break;
        case 't': *out += '\t'; break;
        case 'u': {
          uint32_t cp = 0;
          if (!parse_hex4(&cp)) return false;
          if (cp >= 0xD800 && cp <= 0xDBFF && pos_ + 1 < text_.size() &&
              text_[pos_] == '\\' && text_[pos_ + 1] == 'u') {
            pos_ += 2;
            uint32_t low = 0;
            if (!parse_hex4(&low)) return false;
            if (low >= 0xDC00 && low <= 0xDFFF) {
              cp = 0x10000 + ((cp - 0xD800) << 10) + (low - 0xDC00);
            }
          }
          *out += utf8_encode(cp);
          break;
        }
        default: return false;
      }
    }
    return false;
  }

  bool parse_int(int64_t *out) {
    skip_ws();
    bool negative = false;
    if (pos_ < text_.size() && text_[pos_] == '-') {
      negative = true;
      ++pos_;
    }
    if (pos_ >= text_.size() ||
        !std::isdigit(static_cast<unsigned char>(text_[pos_]))) {
      return false;
    }
    int64_t value = 0;
    while (pos_ < text_.size() &&
           std::isdigit(static_cast<unsigned char>(text_[pos_]))) {
      value = value * 10 + (text_[pos_++] - '0');
    }
    *out = negative ? -value : value;
    return true;
  }

  bool skip_value() {
    skip_ws();
    if (pos_ >= text_.size()) return false;
    const char c = text_[pos_];
    if (c == '"') {
      std::string ignored;
      return parse_string(&ignored);
    }
    if (c == '{') {
      ++pos_;
      if (consume('}')) return true;
      while (true) {
        std::string key;
        if (!parse_string(&key) || !consume(':') || !skip_value()) return false;
        if (consume('}')) return true;
        if (!consume(',')) return false;
      }
    }
    if (c == '[') {
      ++pos_;
      if (consume(']')) return true;
      while (true) {
        if (!skip_value()) return false;
        if (consume(']')) return true;
        if (!consume(',')) return false;
      }
    }
    const size_t start = pos_;
    while (pos_ < text_.size() && text_[pos_] != ',' && text_[pos_] != '}' &&
           text_[pos_] != ']' &&
           !std::isspace(static_cast<unsigned char>(text_[pos_]))) {
      ++pos_;
    }
    return pos_ > start;
  }

 private:
  bool parse_hex4(uint32_t *out) {
    if (pos_ + 4 > text_.size()) return false;
    uint32_t value = 0;
    for (int i = 0; i < 4; ++i) {
      const char c = text_[pos_++];
      value <<= 4;
      if (c >= '0' && c <= '9') {
        value |= static_cast<uint32_t>(c - '0');
      } else if (c >= 'a' && c <= 'f') {
        value |= static_cast<uint32_t>(c - 'a' + 10);
      } else if (c >= 'A' && c <= 'F') {
        value |= static_cast<uint32_t>(c - 'A' + 10);
      } else {
        return false;
      }
    }
    *out = value;
    return true;
  }

  std::string_view text_;
  size_t pos_ = 0;
};

struct ParsedTokenizer {
  std::unordered_map<std::string, int32_t> vocab;
  std::vector<std::pair<std::string, std::string>> merges;
  std::vector<std::pair<std::string, int32_t>> added;
};

bool parse_vocab(JsonReader *reader,
                 std::unordered_map<std::string, int32_t> *vocab,
                 std::string *error) {
  if (!reader->consume('{')) {
    *error = "expected vocab object";
    return false;
  }
  while (true) {
    if (reader->consume('}')) return true;
    std::string token;
    int64_t id = 0;
    if (!reader->parse_string(&token) || !reader->consume(':') ||
        !reader->parse_int(&id)) {
      *error = "malformed vocab entry";
      return false;
    }
    (*vocab)[token] = static_cast<int32_t>(id);
    if (reader->consume(',')) continue;
    if (reader->consume('}')) return true;
    *error = "malformed vocab object";
    return false;
  }
}

bool parse_merges(JsonReader *reader,
                  std::vector<std::pair<std::string, std::string>> *merges,
                  std::string *error) {
  if (!reader->consume('[')) {
    *error = "expected merges array";
    return false;
  }
  while (true) {
    if (reader->consume(']')) return true;
    if (reader->peek('"')) {
      std::string entry;
      if (!reader->parse_string(&entry)) return false;
      const size_t space = entry.find(' ');
      if (space == std::string::npos) {
        *error = "malformed merge '" + entry + "'";
        return false;
      }
      merges->emplace_back(entry.substr(0, space), entry.substr(space + 1));
    } else if (reader->consume('[')) {
      std::string left;
      std::string right;
      if (!reader->parse_string(&left) || !reader->consume(',') ||
          !reader->parse_string(&right) || !reader->consume(']')) {
        *error = "malformed merge pair";
        return false;
      }
      merges->emplace_back(std::move(left), std::move(right));
    } else {
      *error = "malformed merges array";
      return false;
    }
    if (reader->consume(',')) continue;
    if (reader->consume(']')) return true;
    *error = "malformed merges array";
    return false;
  }
}

bool parse_added_tokens(JsonReader *reader,
                        std::vector<std::pair<std::string, int32_t>> *added,
                        std::string *error) {
  if (!reader->consume('[')) {
    *error = "expected added_tokens array";
    return false;
  }
  while (true) {
    if (reader->consume(']')) return true;
    if (!reader->consume('{')) {
      *error = "malformed added token";
      return false;
    }
    std::string content;
    int64_t id = -1;
    while (true) {
      if (reader->consume('}')) break;
      std::string key;
      if (!reader->parse_string(&key) || !reader->consume(':')) {
        *error = "malformed added token";
        return false;
      }
      if (key == "content") {
        if (!reader->parse_string(&content)) return false;
      } else if (key == "id") {
        if (!reader->parse_int(&id)) return false;
      } else if (!reader->skip_value()) {
        return false;
      }
      if (reader->consume(',')) continue;
      if (reader->consume('}')) break;
      *error = "malformed added token";
      return false;
    }
    if (id >= 0 && !content.empty()) {
      added->emplace_back(std::move(content), static_cast<int32_t>(id));
    }
    if (reader->consume(',')) continue;
    if (reader->consume(']')) return true;
    *error = "malformed added_tokens array";
    return false;
  }
}

bool parse_tokenizer_json(const std::string &text, ParsedTokenizer *out,
                          std::string *error) {
  JsonReader reader(text);
  if (!reader.consume('{')) {
    *error = "expected JSON object";
    return false;
  }
  while (true) {
    if (reader.consume('}')) return true;
    std::string key;
    if (!reader.parse_string(&key) || !reader.consume(':')) {
      *error = "malformed JSON object";
      return false;
    }
    if (key == "model") {
      if (!reader.consume('{')) {
        *error = "malformed model object";
        return false;
      }
      while (true) {
        if (reader.consume('}')) break;
        std::string inner;
        if (!reader.parse_string(&inner) || !reader.consume(':')) {
          *error = "malformed model object";
          return false;
        }
        if (inner == "vocab") {
          if (!parse_vocab(&reader, &out->vocab, error)) return false;
        } else if (inner == "merges") {
          if (!parse_merges(&reader, &out->merges, error)) return false;
        } else if (!reader.skip_value()) {
          return false;
        }
        if (reader.consume(',')) continue;
        if (reader.consume('}')) break;
        *error = "malformed model object";
        return false;
      }
    } else if (key == "added_tokens") {
      if (!parse_added_tokens(&reader, &out->added, error)) return false;
    } else if (!reader.skip_value()) {
      return false;
    }
    if (reader.consume(',')) continue;
    if (reader.consume('}')) return true;
    *error = "malformed JSON object";
    return false;
  }
}

}  // namespace

bool Bpe::load(const std::string &path, std::string *error) {
  namespace fs = std::filesystem;
  std::error_code ec;
  const fs::file_status status = fs::status(path, ec);
  if (ec) {
    *error = path + ": " + ec.message();
    return false;
  }
  if (fs::is_directory(status)) {
    const fs::path dir(path);
    if (fs::exists(dir / "tokenizer.json")) {
      return load_json_file((dir / "tokenizer.json").string(), error);
    }
    if (fs::exists(dir / "vocab.json") && fs::exists(dir / "merges.txt")) {
      return load_vocab_and_merges((dir / "vocab.json").string(),
                                   (dir / "merges.txt").string(), error);
    }
    *error = path + ": expected tokenizer.json or vocab.json + merges.txt";
    return false;
  }
  if (fs::is_regular_file(status)) return load_json_file(path, error);
  *error = path + ": not a file or directory";
  return false;
}

bool Bpe::load_json_file(const std::string &path, std::string *error) {
  std::string text;
  if (!read_file(path, &text, error)) return false;
  ParsedTokenizer parsed;
  if (!parse_tokenizer_json(text, &parsed, error)) {
    *error = path + ": " + *error;
    return false;
  }
  install(std::move(parsed.vocab), std::move(parsed.merges),
          std::move(parsed.added));
  return true;
}

bool Bpe::load_vocab_and_merges(const std::string &vocab_path,
                                      const std::string &merges_path,
                                      std::string *error) {
  std::string text;
  if (!read_file(vocab_path, &text, error)) return false;
  JsonReader reader(text);
  std::unordered_map<std::string, int32_t> vocab;
  if (!parse_vocab(&reader, &vocab, error)) {
    *error = vocab_path + ": " + *error;
    return false;
  }

  std::string merges_text;
  if (!read_file(merges_path, &merges_text, error)) return false;
  std::vector<std::pair<std::string, std::string>> merges;
  std::istringstream lines(merges_text);
  std::string line;
  while (std::getline(lines, line)) {
    if (!line.empty() && line.back() == '\r') line.pop_back();
    if (line.empty() || line[0] == '#') continue;
    const size_t space = line.find(' ');
    if (space == std::string::npos) {
      *error = merges_path + ": malformed merge line '" + line + "'";
      return false;
    }
    merges.emplace_back(line.substr(0, space), line.substr(space + 1));
  }
  install(std::move(vocab), std::move(merges), {});
  return true;
}

void Bpe::install(
    std::unordered_map<std::string, int32_t> vocab,
    std::vector<std::pair<std::string, std::string>> merges,
    std::vector<std::pair<std::string, int32_t>> added) {
  token_to_id_ = std::move(vocab);
  int32_t max_id = -1;
  for (const auto &entry : token_to_id_) max_id = std::max(max_id, entry.second);
  for (const auto &entry : added) {
    token_to_id_[entry.first] = entry.second;
    max_id = std::max(max_id, entry.second);
  }

  id_to_token_.assign(static_cast<size_t>(max_id + 1), std::string());
  for (const auto &entry : token_to_id_) {
    id_to_token_[static_cast<size_t>(entry.second)] = entry.first;
  }

  merge_ranks_.clear();
  for (size_t i = 0; i < merges.size(); ++i) {
    merge_ranks_[merges[i].first + '\x1f' + merges[i].second] =
        static_cast<int32_t>(i);
  }

  added_tokens_ = std::move(added);
  std::sort(added_tokens_.begin(), added_tokens_.end(),
            [](const auto &a, const auto &b) {
              return a.first.size() > b.first.size();
            });
}

std::vector<std::string> Bpe::split(std::string_view text) const {
  std::vector<std::string> chunks;
  size_t i = 0;
  const size_t n = text.size();
  auto is_space = [](unsigned char c) {
    return c == ' ' || c == '\t' || c == '\n' || c == '\r' || c == '\f' ||
           c == '\v';
  };
  auto is_letter = [](unsigned char c) {
    return (c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z') || c >= 0x80;
  };
  auto is_digit = [](unsigned char c) { return c >= '0' && c <= '9'; };

  while (i < n) {
    const size_t start = i;
    if (text[i] == ' ' && i + 1 < n &&
        !is_space(static_cast<unsigned char>(text[i + 1]))) {
      ++i;
    }
    if (i < n && is_letter(static_cast<unsigned char>(text[i]))) {
      while (i < n && is_letter(static_cast<unsigned char>(text[i]))) ++i;
    } else if (i < n && is_digit(static_cast<unsigned char>(text[i]))) {
      while (i < n && is_digit(static_cast<unsigned char>(text[i]))) ++i;
    } else if (i < n && !is_space(static_cast<unsigned char>(text[i]))) {
      while (i < n && !is_space(static_cast<unsigned char>(text[i])) &&
             !is_letter(static_cast<unsigned char>(text[i])) &&
             !is_digit(static_cast<unsigned char>(text[i]))) {
        ++i;
      }
    } else {
      while (i < n && is_space(static_cast<unsigned char>(text[i]))) ++i;
    }
    chunks.emplace_back(text.substr(start, i - start));
  }
  return chunks;
}

std::vector<int32_t> Bpe::encode_chunk(std::string_view chunk) const {
  std::vector<std::string> symbols;
  symbols.reserve(chunk.size());
  for (const char c : chunk) {
    symbols.push_back(byte_to_char()[static_cast<unsigned char>(c)]);
  }

  while (symbols.size() > 1) {
    int best_rank = INT_MAX;
    size_t best_index = 0;
    for (size_t i = 0; i + 1 < symbols.size(); ++i) {
      const auto it = merge_ranks_.find(symbols[i] + '\x1f' + symbols[i + 1]);
      if (it != merge_ranks_.end() && it->second < best_rank) {
        best_rank = it->second;
        best_index = i;
      }
    }
    if (best_rank == INT_MAX) break;

    const std::string left = symbols[best_index];
    const std::string right = symbols[best_index + 1];
    std::vector<std::string> merged;
    merged.reserve(symbols.size());
    for (size_t i = 0; i < symbols.size();) {
      if (i + 1 < symbols.size() && symbols[i] == left &&
          symbols[i + 1] == right) {
        merged.push_back(left + right);
        i += 2;
      } else {
        merged.push_back(symbols[i]);
        ++i;
      }
    }
    symbols.swap(merged);
  }

  std::vector<int32_t> ids;
  ids.reserve(symbols.size());
  for (const std::string &symbol : symbols) ids.push_back(id_of(symbol));
  return ids;
}

int32_t Bpe::id_of(const std::string &token) const {
  const auto it = token_to_id_.find(token);
  if (it == token_to_id_.end()) {
    throw std::runtime_error("tokenizer: unknown token '" + token + "'");
  }
  return it->second;
}

std::vector<int32_t> Bpe::encode_bpe(std::string_view text) const {
  std::vector<int32_t> ids;
  size_t pos = 0;
  while (pos < text.size()) {
    size_t best_pos = std::string_view::npos;
    const std::pair<std::string, int32_t> *best = nullptr;
    for (const auto &entry : added_tokens_) {
      const size_t found = text.find(entry.first, pos);
      if (found == std::string_view::npos) continue;
      if (best == nullptr || found < best_pos ||
          (found == best_pos && entry.first.size() > best->first.size())) {
        best_pos = found;
        best = &entry;
      }
    }

    const size_t end = best == nullptr ? text.size() : best_pos;
    for (const std::string &chunk : split(text.substr(pos, end - pos))) {
      const std::vector<int32_t> part = encode_chunk(chunk);
      ids.insert(ids.end(), part.begin(), part.end());
    }
    if (best == nullptr) break;
    ids.push_back(best->second);
    pos = best_pos + best->first.size();
  }
  return ids;
}

std::string Bpe::decode(const std::vector<int32_t> &ids) const {
  std::string out;
  for (const int32_t id : ids) {
    if (id < 0 || static_cast<size_t>(id) >= id_to_token_.size()) continue;
    const std::string &token = id_to_token_[static_cast<size_t>(id)];
    for (size_t i = 0; i < token.size();) {
      const size_t length = utf8_length(static_cast<unsigned char>(token[i]));
      const std::string ch = token.substr(i, length);
      const auto it = char_to_byte().find(ch);
      if (it != char_to_byte().end()) {
        out += static_cast<char>(it->second);
      } else {
        out += ch;
      }
      i += length;
    }
  }
  return out;
}

}  // namespace llm
