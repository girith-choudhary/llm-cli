#pragma once

#include <cstddef>
#include <cstdint>
#include <map>
#include <memory>
#include <string>
#include <utility>
#include <vector>

namespace uocr {

enum class DType { F32, F16, BF16, I64, I32, I16, U8, BOOL, UNKNOWN };

const char* dtype_name(DType dtype);
std::size_t dtype_size(DType dtype);

struct TensorInfo {
  std::string name;
  DType dtype = DType::UNKNOWN;
  std::vector<int64_t> shape;
  uint64_t offset = 0; // absolute byte offset in the file
  uint64_t nbytes = 0;

  int64_t elements() const;
  std::string shape_string() const;
};

// Read-only mmap of one .safetensors shard.
class SafeTensors {
public:
  static std::unique_ptr<SafeTensors> open(const std::string& path,
                                          std::string* error);
  ~SafeTensors();

  SafeTensors(const SafeTensors&) = delete;
  SafeTensors& operator=(const SafeTensors&) = delete;

  const std::string& path() const { return path_; }
  const std::map<std::string, TensorInfo>& tensors() const { return tensors_; }
  const TensorInfo* find(const std::string& name) const;
  const uint8_t* data(const TensorInfo& info) const;

  float at_f32(const TensorInfo& info, int64_t index) const;
  void to_f32(const TensorInfo& info, float* out) const;

private:
  SafeTensors() = default;

  std::string path_;
  int fd_ = -1;
  const uint8_t* map_ = nullptr;
  std::size_t size_ = 0;
  std::map<std::string, TensorInfo> tensors_;
};

// All shards in a model directory, indexed by tensor name.
class WeightStore {
public:
  static std::unique_ptr<WeightStore> open(const std::string& directory,
                                          std::string* error);

  const TensorInfo* find(const std::string& name) const;
  const uint8_t* data(const std::string& name) const;
  float at_f32(const std::string& name, int64_t index) const;

  std::vector<std::string> names() const;
  std::size_t tensor_count() const { return index_.size(); }
  uint64_t total_bytes() const { return total_bytes_; }
  const std::vector<std::unique_ptr<SafeTensors>>& shards() const {
    return shards_;
  }

private:
  WeightStore() = default;

  std::vector<std::unique_ptr<SafeTensors>> shards_;
  std::map<std::string, std::pair<std::size_t, TensorInfo>> index_;
  uint64_t total_bytes_ = 0;
};

} // namespace uocr
