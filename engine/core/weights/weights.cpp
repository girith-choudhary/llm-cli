#include "weights.h"

#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

#include <algorithm>
#include <cerrno>
#include <cstring>
#include <filesystem>
#include <limits>
#include <utility>

namespace llm {
namespace {

void append_utf8(uint32_t code_point, std::string* out) {
  if (code_point <= 0x7f) {
    out->push_back(static_cast<char>(code_point));
  } else if (code_point <= 0x7ff) {
    out->push_back(static_cast<char>(0xc0 | (code_point >> 6)));
    out->push_back(static_cast<char>(0x80 | (code_point & 0x3f)));
  } else if (code_point <= 0xffff) {
    out->push_back(static_cast<char>(0xe0 | (code_point >> 12)));
    out->push_back(static_cast<char>(0x80 | ((code_point >> 6) & 0x3f)));
    out->push_back(static_cast<char>(0x80 | (code_point & 0x3f)));
  } else {
    out->push_back(static_cast<char>(0xf0 | (code_point >> 18)));
    out->push_back(static_cast<char>(0x80 | ((code_point >> 12) & 0x3f)));
    out->push_back(static_cast<char>(0x80 | ((code_point >> 6) & 0x3f)));
    out->push_back(static_cast<char>(0x80 | (code_point & 0x3f)));
  }
}

int hex_digit(char c) {
  if (c >= '0' && c <= '9') return c - '0';
  if (c >= 'a' && c <= 'f') return c - 'a' + 10;
  if (c >= 'A' && c <= 'F') return c - 'A' + 10;
  return -1;
}

struct HeaderTensor {
  std::string name;
  std::string dtype;
  std::vector<int64_t> shape;
  int64_t begin = 0;
  int64_t end = 0;
};

// Minimal JSON reader for the safetensors header: an object of tensor entries
// plus an optional __metadata__ object. Everything else is skipped.
class JsonReader {
 public:
  explicit JsonReader(std::string_view text) : text_(text) {}

  bool parse_header(std::vector<HeaderTensor>* tensors, std::string* error) {
    if (!consume('{')) return fail("expected '{'", error);
    if (consume('}')) return true;
    while (true) {
      std::string key;
      if (!parse_string(&key, error)) return false;
      if (!consume(':')) return fail("expected ':' after object key", error);
      if (key == "__metadata__") {
        if (!skip_value(error)) return false;
      } else {
        HeaderTensor tensor;
        tensor.name = key;
        if (!parse_tensor(&tensor, error)) return false;
        tensors->push_back(std::move(tensor));
      }
      if (consume(',')) continue;
      if (consume('}')) return true;
      return fail("expected ',' or '}'", error);
    }
  }

 private:
  bool parse_tensor(HeaderTensor* tensor, std::string* error) {
    if (!consume('{')) return fail("expected '{' for tensor entry", error);
    bool have_dtype = false;
    bool have_shape = false;
    bool have_offsets = false;
    if (!consume('}')) {
      while (true) {
        std::string key;
        if (!parse_string(&key, error)) return false;
        if (!consume(':')) return fail("expected ':' after tensor field", error);
        if (key == "dtype") {
          if (!parse_string(&tensor->dtype, error)) return false;
          have_dtype = true;
        } else if (key == "shape") {
          if (!parse_int_array(&tensor->shape, error)) return false;
          have_shape = true;
        } else if (key == "data_offsets") {
          std::vector<int64_t> offsets;
          if (!parse_int_array(&offsets, error)) return false;
          if (offsets.size() != 2) {
            return fail("data_offsets must have two entries", error);
          }
          tensor->begin = offsets[0];
          tensor->end = offsets[1];
          have_offsets = true;
        } else if (!skip_value(error)) {
          return false;
        }
        if (consume(',')) continue;
        if (consume('}')) break;
        return fail("expected ',' or '}' in tensor entry", error);
      }
    }
    if (!have_dtype || !have_shape || !have_offsets) {
      return fail("tensor entry needs dtype, shape and data_offsets", error);
    }
    return true;
  }

  bool parse_int_array(std::vector<int64_t>* out, std::string* error) {
    if (!consume('[')) return fail("expected '['", error);
    if (consume(']')) return true;
    while (true) {
      int64_t value = 0;
      if (!parse_int(&value, error)) return false;
      out->push_back(value);
      if (consume(',')) continue;
      if (consume(']')) return true;
      return fail("expected ',' or ']'", error);
    }
  }

  bool parse_int(int64_t* out, std::string* error) {
    skip_ws();
    bool negative = false;
    if (pos_ < text_.size() && text_[pos_] == '-') {
      negative = true;
      ++pos_;
    }
    if (pos_ >= text_.size() || text_[pos_] < '0' || text_[pos_] > '9') {
      return fail("expected an integer", error);
    }
    int64_t value = 0;
    while (pos_ < text_.size() && text_[pos_] >= '0' && text_[pos_] <= '9') {
      const int digit = text_[pos_] - '0';
      if (value > (std::numeric_limits<int64_t>::max() - digit) / 10) {
        return fail("integer overflow", error);
      }
      value = value * 10 + digit;
      ++pos_;
    }
    *out = negative ? -value : value;
    return true;
  }

  bool parse_string(std::string* out, std::string* error) {
    if (!consume('"')) return fail("expected a string", error);
    out->clear();
    while (pos_ < text_.size()) {
      const char c = text_[pos_++];
      if (c == '"') return true;
      if (c != '\\') {
        out->push_back(c);
        continue;
      }
      if (pos_ >= text_.size()) break;
      const char escape = text_[pos_++];
      switch (escape) {
        case '"': out->push_back('"'); break;
        case '\\': out->push_back('\\'); break;
        case '/': out->push_back('/'); break;
        case 'b': out->push_back('\b'); break;
        case 'f': out->push_back('\f'); break;
        case 'n': out->push_back('\n'); break;
        case 'r': out->push_back('\r'); break;
        case 't': out->push_back('\t'); break;
        case 'u': {
          uint32_t code_point = 0;
          if (!parse_hex4(&code_point, error)) return false;
          if (code_point >= 0xd800 && code_point <= 0xdbff &&
              pos_ + 1 < text_.size() && text_[pos_] == '\\' &&
              text_[pos_ + 1] == 'u') {
            pos_ += 2;
            uint32_t low = 0;
            if (!parse_hex4(&low, error)) return false;
            if (low >= 0xdc00 && low <= 0xdfff) {
              code_point =
                  0x10000 + ((code_point - 0xd800) << 10) + (low - 0xdc00);
            } else {
              append_utf8(code_point, out);
              code_point = low;
            }
          }
          append_utf8(code_point, out);
          break;
        }
        default:
          return fail("invalid escape in string", error);
      }
    }
    return fail("unterminated string", error);
  }

  bool parse_hex4(uint32_t* out, std::string* error) {
    if (pos_ + 4 > text_.size()) return fail("truncated \\u escape", error);
    uint32_t value = 0;
    for (int i = 0; i < 4; ++i) {
      const int digit = hex_digit(text_[pos_++]);
      if (digit < 0) return fail("invalid hex digit in \\u escape", error);
      value = (value << 4) | static_cast<uint32_t>(digit);
    }
    *out = value;
    return true;
  }

  bool skip_value(std::string* error) {
    skip_ws();
    if (pos_ >= text_.size()) return fail("unexpected end of header", error);
    const char c = text_[pos_];
    if (c == '"') {
      std::string ignored;
      return parse_string(&ignored, error);
    }
    if (c == '{') {
      ++pos_;
      if (consume('}')) return true;
      while (true) {
        std::string key;
        if (!parse_string(&key, error)) return false;
        if (!consume(':')) return fail("expected ':' in object", error);
        if (!skip_value(error)) return false;
        if (consume(',')) continue;
        if (consume('}')) return true;
        return fail("expected ',' or '}' in object", error);
      }
    }
    if (c == '[') {
      ++pos_;
      if (consume(']')) return true;
      while (true) {
        if (!skip_value(error)) return false;
        if (consume(',')) continue;
        if (consume(']')) return true;
        return fail("expected ',' or ']' in array", error);
      }
    }
    const size_t start = pos_;
    while (pos_ < text_.size()) {
      const char ch = text_[pos_];
      if (ch == ',' || ch == '}' || ch == ']' || ch == ' ' || ch == '\t' ||
          ch == '\n' || ch == '\r') {
        break;
      }
      ++pos_;
    }
    if (pos_ == start) return fail("invalid value in header", error);
    return true;
  }

  bool consume(char expected) {
    skip_ws();
    if (pos_ < text_.size() && text_[pos_] == expected) {
      ++pos_;
      return true;
    }
    return false;
  }

  void skip_ws() {
    while (pos_ < text_.size()) {
      const char c = text_[pos_];
      if (c != ' ' && c != '\t' && c != '\n' && c != '\r') break;
      ++pos_;
    }
  }

  bool fail(const char* message, std::string* error) {
    if (error != nullptr) {
      *error = std::string("safetensors header: ") + message;
    }
    return false;
  }

  std::string_view text_;
  size_t pos_ = 0;
};

DType dtype_from_string(std::string_view name) {
  if (name == "BOOL") return DType::kBool;
  if (name == "U8") return DType::kU8;
  if (name == "I8") return DType::kI8;
  if (name == "I16") return DType::kI16;
  if (name == "U16") return DType::kU16;
  if (name == "I32") return DType::kI32;
  if (name == "U32") return DType::kU32;
  if (name == "I64") return DType::kI64;
  if (name == "U64") return DType::kU64;
  if (name == "F16") return DType::kF16;
  if (name == "BF16") return DType::kBF16;
  if (name == "F32") return DType::kF32;
  if (name == "F64") return DType::kF64;
  return DType::kUnknown;
}

}  // namespace

const char* dtype_name(DType dtype) {
  switch (dtype) {
    case DType::kBool: return "BOOL";
    case DType::kU8: return "U8";
    case DType::kI8: return "I8";
    case DType::kI16: return "I16";
    case DType::kU16: return "U16";
    case DType::kI32: return "I32";
    case DType::kU32: return "U32";
    case DType::kI64: return "I64";
    case DType::kU64: return "U64";
    case DType::kF16: return "F16";
    case DType::kBF16: return "BF16";
    case DType::kF32: return "F32";
    case DType::kF64: return "F64";
    case DType::kUnknown: return "UNKNOWN";
  }
  return "UNKNOWN";
}

size_t dtype_size(DType dtype) {
  switch (dtype) {
    case DType::kBool:
    case DType::kU8:
    case DType::kI8:
      return 1;
    case DType::kI16:
    case DType::kU16:
    case DType::kF16:
    case DType::kBF16:
      return 2;
    case DType::kI32:
    case DType::kU32:
    case DType::kF32:
      return 4;
    case DType::kI64:
    case DType::kU64:
    case DType::kF64:
      return 8;
    case DType::kUnknown:
      return 0;
  }
  return 0;
}

int64_t TensorView::numel() const {
  int64_t elements = 1;
  for (int64_t dim : shape) elements *= dim;
  return elements;
}

MappedFile::~MappedFile() { close(); }

MappedFile::MappedFile(MappedFile&& other) noexcept
    : path_(std::move(other.path_)), data_(other.data_), size_(other.size_) {
  other.data_ = nullptr;
  other.size_ = 0;
}

MappedFile& MappedFile::operator=(MappedFile&& other) noexcept {
  if (this != &other) {
    close();
    path_ = std::move(other.path_);
    data_ = other.data_;
    size_ = other.size_;
    other.data_ = nullptr;
    other.size_ = 0;
  }
  return *this;
}

void MappedFile::close() {
  if (data_ != nullptr) {
    ::munmap(const_cast<uint8_t*>(data_), size_);
    data_ = nullptr;
    size_ = 0;
  }
  path_.clear();
}

bool MappedFile::open(const std::string& path, std::string* error) {
  const int fd = ::open(path.c_str(), O_RDONLY);
  if (fd < 0) {
    *error = "open " + path + ": " + std::strerror(errno);
    return false;
  }
  struct stat st {};
  if (::fstat(fd, &st) != 0) {
    *error = "fstat " + path + ": " + std::strerror(errno);
    ::close(fd);
    return false;
  }
  if (st.st_size <= 0) {
    *error = path + ": empty file";
    ::close(fd);
    return false;
  }
  void* addr = ::mmap(nullptr, static_cast<size_t>(st.st_size), PROT_READ,
                      MAP_PRIVATE, fd, 0);
  ::close(fd);
  if (addr == MAP_FAILED) {
    *error = "mmap " + path + ": " + std::strerror(errno);
    return false;
  }
  path_ = path;
  data_ = static_cast<const uint8_t*>(addr);
  size_ = static_cast<size_t>(st.st_size);
  return true;
}

bool WeightMap::load_file(const std::string& path, std::string* error) {
  MappedFile file;
  if (!file.open(path, error)) return false;
  if (file.size() < 8) {
    *error = path + ": too small for a safetensors header";
    return false;
  }

  const uint8_t* const base = file.data();
  uint64_t header_len = 0;
  for (int i = 7; i >= 0; --i) header_len = (header_len << 8) | base[i];
  if (header_len > static_cast<uint64_t>(file.size() - 8)) {
    *error = path + ": header length exceeds file size";
    return false;
  }

  const auto header_size = static_cast<size_t>(header_len);
  const std::string_view header(reinterpret_cast<const char*>(base + 8),
                                header_size);
  std::vector<HeaderTensor> entries;
  JsonReader reader(header);
  if (!reader.parse_header(&entries, error)) return false;

  const uint8_t* const tensor_data = base + 8 + header_size;
  const size_t tensor_bytes = file.size() - 8 - header_size;

  for (const HeaderTensor& entry : entries) {
    const DType dtype = dtype_from_string(entry.dtype);
    if (dtype == DType::kUnknown) {
      *error = path + ": unsupported dtype '" + entry.dtype +
               "' for tensor '" + entry.name + "'";
      return false;
    }
    if (entry.begin < 0 || entry.end < entry.begin ||
        static_cast<uint64_t>(entry.end) >
            static_cast<uint64_t>(tensor_bytes)) {
      *error = path + ": invalid data_offsets for tensor '" + entry.name + "'";
      return false;
    }

    TensorView view;
    view.name = entry.name;
    view.dtype = dtype;
    view.shape = entry.shape;
    view.data = tensor_data + static_cast<size_t>(entry.begin);
    view.bytes = static_cast<size_t>(entry.end - entry.begin);

    int64_t elements = 1;
    for (int64_t dim : entry.shape) {
      if (dim < 0 ||
          (dim != 0 && elements > std::numeric_limits<int64_t>::max() / dim)) {
        *error = path + ": invalid shape for tensor '" + entry.name + "'";
        return false;
      }
      elements *= dim;
    }
    const uint64_t expected = static_cast<uint64_t>(elements) *
                              static_cast<uint64_t>(dtype_size(dtype));
    if (expected != view.bytes) {
      *error = path + ": tensor '" + entry.name + "' has " +
               std::to_string(view.bytes) + " bytes but shape implies " +
               std::to_string(expected);
      return false;
    }

    if (!tensors_.emplace(view.name, std::move(view)).second) {
      *error = path + ": duplicate tensor '" + entry.name + "'";
      return false;
    }
  }

  files_.push_back(std::move(file));
  return true;
}

bool WeightMap::load_weights(const std::string& path, std::string* error) {
  namespace fs = std::filesystem;
  std::error_code ec;
  const fs::file_status status = fs::status(path, ec);
  if (ec) {
    *error = path + ": " + ec.message();
    return false;
  }
  if (fs::is_regular_file(status)) return load_file(path, error);
  if (!fs::is_directory(status)) {
    *error = path + ": not a file or directory";
    return false;
  }

  std::vector<std::string> shards;
  fs::directory_iterator it(path, ec);
  const fs::directory_iterator end;
  if (ec) {
    *error = path + ": " + ec.message();
    return false;
  }
  for (; it != end; it.increment(ec)) {
    if (ec) break;
    if (!it->is_regular_file()) continue;
    if (it->path().extension() == ".safetensors") {
      shards.push_back(it->path().string());
    }
  }
  if (ec) {
    *error = path + ": " + ec.message();
    return false;
  }
  if (shards.empty()) {
    *error = path + ": no .safetensors files";
    return false;
  }
  std::sort(shards.begin(), shards.end());
  for (const std::string& shard : shards) {
    if (!load_file(shard, error)) return false;
  }
  return true;
}

const TensorView* WeightMap::find(std::string_view name) const {
  const auto it = tensors_.find(std::string(name));
  return it == tensors_.end() ? nullptr : &it->second;
}

std::vector<std::string> WeightMap::names() const {
  std::vector<std::string> out;
  out.reserve(tensors_.size());
  for (const auto& entry : tensors_) out.push_back(entry.first);
  std::sort(out.begin(), out.end());
  return out;
}

void WeightMap::clear() {
  tensors_.clear();
  files_.clear();
}

}  // namespace llm
