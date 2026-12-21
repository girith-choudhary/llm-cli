#pragma once

#include <cstddef>
#include <cstdint>
#include <string>
#include <string_view>
#include <unordered_map>
#include <vector>

namespace llm {

enum class DType {
  kBool,
  kU8,
  kI8,
  kI16,
  kU16,
  kI32,
  kU32,
  kI64,
  kU64,
  kF16,
  kBF16,
  kF32,
  kF64,
  kUnknown,
};

const char* dtype_name(DType dtype);
size_t dtype_size(DType dtype);

// A non-owning view of one tensor inside a memory-mapped weights file.
struct TensorView {
  std::string name;
  DType dtype = DType::kUnknown;
  std::vector<int64_t> shape;
  const void* data = nullptr;
  size_t bytes = 0;

  int64_t numel() const;
};

// RAII wrapper around a read-only mmap. Movable, not copyable.
class MappedFile {
 public:
  MappedFile() = default;
  ~MappedFile();
  MappedFile(const MappedFile&) = delete;
  MappedFile& operator=(const MappedFile&) = delete;
  MappedFile(MappedFile&& other) noexcept;
  MappedFile& operator=(MappedFile&& other) noexcept;

  bool open(const std::string& path, std::string* error);

  const uint8_t* data() const { return data_; }
  size_t size() const { return size_; }
  const std::string& path() const { return path_; }

 private:
  void close();

  std::string path_;
  const uint8_t* data_ = nullptr;
  size_t size_ = 0;
};

// Named tensors loaded from one or more safetensors shards. The views stay
// valid for the lifetime of the map.
class WeightMap {
 public:
  bool load_file(const std::string& path, std::string* error);
  bool load_weights(const std::string& path, std::string* error);  // file or dir

  const TensorView* find(std::string_view name) const;
  bool contains(std::string_view name) const { return find(name) != nullptr; }
  std::vector<std::string> names() const;

  size_t size() const { return tensors_.size(); }
  size_t file_count() const { return files_.size(); }
  void clear();

 private:
  std::vector<MappedFile> files_;
  std::unordered_map<std::string, TensorView> tensors_;
};

}  // namespace llm
