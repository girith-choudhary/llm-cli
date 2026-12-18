#include "safetensors.h"

#include "json.h"

#include <algorithm>
#include <cstring>
#include <filesystem>
#include <fcntl.h>
#include <stdexcept>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

namespace uocr {
namespace {

float half_to_float(uint16_t h) {
  uint32_t sign = static_cast<uint32_t>(h & 0x8000u) << 16;
  uint32_t exp = (h >> 10) & 0x1f;
  uint32_t mant = h & 0x3ff;
  uint32_t bits;
  if (exp == 0) {
    if (mant == 0) {
      bits = sign;
    } else {
      exp = 127 - 15 + 1;
      while ((mant & 0x400) == 0) {
        mant <<= 1;
        --exp;
      }
      mant &= 0x3ff;
      bits = sign | (exp << 23) | (mant << 13);
    }
  } else if (exp == 31) {
    bits = sign | 0x7f800000u | (mant << 13);
  } else {
    bits = sign | ((exp - 15 + 127) << 23) | (mant << 13);
  }
  float f;
  std::memcpy(&f, &bits, sizeof(f));
  return f;
}

float bf16_to_float(uint16_t h) {
  uint32_t bits = static_cast<uint32_t>(h) << 16;
  float f;
  std::memcpy(&f, &bits, sizeof(f));
  return f;
}

DType dtype_from_string(const std::string& s) {
  if (s == "F32") return DType::F32;
  if (s == "F16") return DType::F16;
  if (s == "BF16") return DType::BF16;
  if (s == "I64") return DType::I64;
  if (s == "I32") return DType::I32;
  if (s == "I16") return DType::I16;
  if (s == "U8") return DType::U8;
  if (s == "BOOL") return DType::BOOL;
  return DType::UNKNOWN;
}

uint64_t read_u64_le(const uint8_t* p) {
  uint64_t v = 0;
  for (int i = 0; i < 8; ++i) v |= static_cast<uint64_t>(p[i]) << (8 * i);
  return v;
}

} // namespace

const char* dtype_name(DType dtype) {
  switch (dtype) {
    case DType::F32: return "F32";
    case DType::F16: return "F16";
    case DType::BF16: return "BF16";
    case DType::I64: return "I64";
    case DType::I32: return "I32";
    case DType::I16: return "I16";
    case DType::U8: return "U8";
    case DType::BOOL: return "BOOL";
    default: return "UNKNOWN";
  }
}

std::size_t dtype_size(DType dtype) {
  switch (dtype) {
    case DType::F32: case DType::I32: return 4;
    case DType::F16: case DType::BF16: case DType::I16: return 2;
    case DType::I64: return 8;
    case DType::U8: case DType::BOOL: return 1;
    default: return 0;
  }
}

int64_t TensorInfo::elements() const {
  int64_t n = 1;
  for (int64_t d : shape) n *= d;
  return n;
}

std::string TensorInfo::shape_string() const {
  std::string out;
  for (std::size_t i = 0; i < shape.size(); ++i) {
    if (i) out += ",";
    out += std::to_string(shape[i]);
  }
  return out;
}

std::unique_ptr<SafeTensors> SafeTensors::open(const std::string& path,
                                               std::string* error) {
  auto fail = [error](const std::string& msg) -> std::unique_ptr<SafeTensors> {
    if (error) *error = msg;
    return nullptr;
  };

  int fd = ::open(path.c_str(), O_RDONLY);
  if (fd < 0) return fail("cannot open " + path);

  struct stat st {};
  if (::fstat(fd, &st) != 0 || st.st_size < 8) {
    ::close(fd);
    return fail("cannot stat " + path);
  }
  std::size_t size = static_cast<std::size_t>(st.st_size);
  void* map = ::mmap(nullptr, size, PROT_READ, MAP_PRIVATE, fd, 0);
  if (map == MAP_FAILED) {
    ::close(fd);
    return fail("mmap failed for " + path);
  }

  const uint8_t* bytes = static_cast<const uint8_t*>(map);
  uint64_t header_size = read_u64_le(bytes);
  if (header_size == 0 || header_size > size - 8) {
    ::munmap(map, size);
    ::close(fd);
    return fail("invalid safetensors header size in " + path);
  }

  JsonValue header;
  std::string json_error;
  if (!parse_json(reinterpret_cast<const char*>(bytes + 8),
                  reinterpret_cast<const char*>(bytes + 8 + header_size),
                  &header, &json_error)) {
    ::munmap(map, size);
    ::close(fd);
    return fail("bad safetensors header in " + path + ": " + json_error);
  }
  if (!header.is_object()) {
    ::munmap(map, size);
    ::close(fd);
    return fail("safetensors header is not an object in " + path);
  }

  std::unique_ptr<SafeTensors> out(new SafeTensors());
  out->path_ = path;
  out->fd_ = fd;
  out->map_ = bytes;
  out->size_ = size;

  const uint64_t data_start = 8 + header_size;
  for (const auto& [name, entry] : header.object) {
    if (name == "__metadata__") continue;
    if (!entry.is_object()) continue;
    const JsonValue* dtype = entry.get("dtype");
    const JsonValue* shape = entry.get("shape");
    const JsonValue* offsets = entry.get("data_offsets");
    if (!dtype || !dtype->is_string() || !shape || !shape->is_array() ||
        !offsets || !offsets->is_array() || offsets->array.size() != 2) {
      ::munmap(map, size);
      ::close(fd);
      return fail("malformed tensor entry '" + name + "' in " + path);
    }
    TensorInfo info;
    info.name = name;
    info.dtype = dtype_from_string(dtype->string);
    if (info.dtype == DType::UNKNOWN) {
      ::munmap(map, size);
      ::close(fd);
      return fail("unsupported dtype for tensor '" + name + "' in " + path);
    }
    for (const JsonValue& dim : shape->array) {
      if (!dim.is_number()) {
        ::munmap(map, size);
        ::close(fd);
        return fail("bad shape for tensor '" + name + "' in " + path);
      }
      info.shape.push_back(static_cast<int64_t>(dim.number));
    }
    uint64_t begin = static_cast<uint64_t>(offsets->array[0].number);
    uint64_t end = static_cast<uint64_t>(offsets->array[1].number);
    if (end < begin || data_start + end > size) {
      ::munmap(map, size);
      ::close(fd);
      return fail("data offsets out of range for tensor '" + name + "' in " + path);
    }
    info.offset = data_start + begin;
    info.nbytes = end - begin;
    out->tensors_.emplace(name, std::move(info));
  }
  return out;
}

SafeTensors::~SafeTensors() {
  if (map_) ::munmap(const_cast<uint8_t*>(map_), size_);
  if (fd_ >= 0) ::close(fd_);
}

const TensorInfo* SafeTensors::find(const std::string& name) const {
  auto it = tensors_.find(name);
  return it == tensors_.end() ? nullptr : &it->second;
}

const uint8_t* SafeTensors::data(const TensorInfo& info) const {
  return map_ + info.offset;
}

float SafeTensors::at_f32(const TensorInfo& info, int64_t index) const {
  if (index < 0 || index >= info.elements()) {
    throw std::out_of_range("tensor index out of range: " + info.name);
  }
  const uint8_t* p = data(info);
  switch (info.dtype) {
    case DType::F32: {
      float v;
      std::memcpy(&v, p + index * 4, sizeof(v));
      return v;
    }
    case DType::F16: {
      uint16_t v;
      std::memcpy(&v, p + index * 2, sizeof(v));
      return half_to_float(v);
    }
    case DType::BF16: {
      uint16_t v;
      std::memcpy(&v, p + index * 2, sizeof(v));
      return bf16_to_float(v);
    }
    case DType::I64: {
      int64_t v;
      std::memcpy(&v, p + index * 8, sizeof(v));
      return static_cast<float>(v);
    }
    case DType::I32: {
      int32_t v;
      std::memcpy(&v, p + index * 4, sizeof(v));
      return static_cast<float>(v);
    }
    case DType::I16: {
      int16_t v;
      std::memcpy(&v, p + index * 2, sizeof(v));
      return static_cast<float>(v);
    }
    case DType::U8: return static_cast<float>(p[index]);
    case DType::BOOL: return p[index] ? 1.0f : 0.0f;
    default: throw std::runtime_error("unsupported dtype");
  }
}

void SafeTensors::to_f32(const TensorInfo& info, float* out) const {
  const int64_t n = info.elements();
  if (info.dtype == DType::F32) {
    std::memcpy(out, data(info), static_cast<std::size_t>(n) * sizeof(float));
    return;
  }
  for (int64_t i = 0; i < n; ++i) out[i] = at_f32(info, i);
}

std::unique_ptr<WeightStore> WeightStore::open(const std::string& directory,
                                              std::string* error) {
  namespace fs = std::filesystem;
  std::error_code ec;
  if (!fs::is_directory(directory, ec)) {
    if (error) *error = "model directory not found: " + directory;
    return nullptr;
  }
  std::vector<std::string> shard_paths;
  for (const auto& entry : fs::directory_iterator(directory, ec)) {
    if (!entry.is_regular_file()) continue;
    const std::string path = entry.path().string();
    if (path.size() >= 12 &&
        path.compare(path.size() - 12, 12, ".safetensors") == 0) {
      shard_paths.push_back(path);
    }
  }
  if (ec) {
    if (error) *error = "cannot read model directory: " + ec.message();
    return nullptr;
  }
  std::sort(shard_paths.begin(), shard_paths.end());
  if (shard_paths.empty()) {
    if (error) *error = "no .safetensors shards in " + directory;
    return nullptr;
  }

  std::unique_ptr<WeightStore> out(new WeightStore());
  for (const std::string& path : shard_paths) {
    std::string shard_error;
    auto shard = SafeTensors::open(path, &shard_error);
    if (!shard) {
      if (error) *error = shard_error;
      return nullptr;
    }
    const std::size_t shard_index = out->shards_.size();
    for (const auto& [name, info] : shard->tensors()) {
      if (out->index_.count(name)) {
        if (error) *error = "duplicate tensor across shards: " + name;
        return nullptr;
      }
      out->index_.emplace(name, std::make_pair(shard_index, info));
      out->total_bytes_ += info.nbytes;
    }
    out->shards_.push_back(std::move(shard));
  }
  return out;
}

const TensorInfo* WeightStore::find(const std::string& name) const {
  auto it = index_.find(name);
  return it == index_.end() ? nullptr : &it->second.second;
}

const uint8_t* WeightStore::data(const std::string& name) const {
  auto it = index_.find(name);
  if (it == index_.end()) return nullptr;
  return shards_[it->second.first]->data(it->second.second);
}

float WeightStore::at_f32(const std::string& name, int64_t index) const {
  auto it = index_.find(name);
  if (it == index_.end()) throw std::out_of_range("unknown tensor: " + name);
  return shards_[it->second.first]->at_f32(it->second.second, index);
}

std::vector<std::string> WeightStore::names() const {
  std::vector<std::string> out;
  out.reserve(index_.size());
  for (const auto& [name, _] : index_) out.push_back(name);
  return out;
}

} // namespace uocr
