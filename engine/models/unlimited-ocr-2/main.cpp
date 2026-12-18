// Unlimited OCR 2 - self-contained engine implementation.
//
// Stage 1 (weights) is implemented here: the safetensors shards are mmapped
// and exposed over the engine stdio protocol. Later stages (tokenizer,
// vision tower, MoE decoder, sampler, generation loop) live in this folder
// too, by design: every model rewrites its own pipeline.

#include "safetensors.h"

#include <cstdint>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <map>
#include <string>
#include <vector>

namespace {

constexpr const char* kVersion = "0.1.0";

std::string base64_encode(const std::string& input) {
  static const char* table =
      "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
  std::string out;
  out.reserve((input.size() + 2) / 3 * 4);
  std::size_t i = 0;
  while (i + 2 < input.size()) {
    const uint32_t v = (static_cast<uint8_t>(input[i]) << 16) |
                       (static_cast<uint8_t>(input[i + 1]) << 8) |
                       static_cast<uint8_t>(input[i + 2]);
    out += table[(v >> 18) & 63];
    out += table[(v >> 12) & 63];
    out += table[(v >> 6) & 63];
    out += table[v & 63];
    i += 3;
  }
  const std::size_t rest = input.size() - i;
  if (rest == 1) {
    const uint32_t v = static_cast<uint8_t>(input[i]) << 16;
    out += table[(v >> 18) & 63];
    out += table[(v >> 12) & 63];
    out += "==";
  } else if (rest == 2) {
    const uint32_t v = (static_cast<uint8_t>(input[i]) << 16) |
                       (static_cast<uint8_t>(input[i + 1]) << 8);
    out += table[(v >> 18) & 63];
    out += table[(v >> 12) & 63];
    out += table[(v >> 6) & 63];
    out += '=';
  }
  return out;
}

struct Manifest {
  std::string name;
  std::string architecture;
  int64_t max_sequence = 0;
  int64_t parameter_count = 0;
  std::map<std::string, std::string> values;
};

bool load_manifest(const std::string& directory, Manifest* out,
                   std::string* error) {
  namespace fs = std::filesystem;
  out->name = fs::path(directory).filename().string();
  out->architecture = out->name;

  std::ifstream file(fs::path(directory) / "manifest");
  if (!file) return true;
  std::string line;
  while (std::getline(file, line)) {
    if (!line.empty() && line.back() == '\r') line.pop_back();
    if (line.empty() || line[0] == '#') continue;
    const std::size_t space = line.find(' ');
    if (space == std::string::npos) continue;
    const std::string key = line.substr(0, space);
    const std::string value = line.substr(space + 1);
    out->values[key] = value;
    try {
      if (key == "name") out->name = value;
      else if (key == "architecture") out->architecture = value;
      else if (key == "max_sequence") out->max_sequence = std::stoll(value);
      else if (key == "parameter_count") out->parameter_count = std::stoll(value);
    } catch (const std::exception&) {
      if (error) *error = "invalid manifest value for key: " + key;
      return false;
    }
  }
  return true;
}

void print_usage() {
  std::cout
      << "llm-engine (unlimited-ocr-2) " << kVersion << "\n\n"
      << "Usage:\n"
      << "  llm-engine --model <dir> serve      speak the engine stdio protocol\n"
      << "  llm-engine --model <dir> --info     print model and weight summary\n"
      << "  llm-engine --model <dir> --tensors  list every loaded tensor\n\n"
      << "Protocol requests: INFO, TENSORS, GENERATE, RESET, QUIT\n";
}

void write_info(const Manifest& manifest, const uocr::WeightStore& weights) {
  std::cout << "INFO architecture " << manifest.architecture << "\n";
  std::cout << "INFO name " << base64_encode(manifest.name) << "\n";
  std::cout << "INFO max_sequence " << manifest.max_sequence << "\n";
  std::cout << "INFO parameters " << manifest.parameter_count << "\n";
  std::cout << "INFO tensors " << weights.tensor_count() << "\n";
  std::cout << "INFO weight_bytes " << weights.total_bytes() << "\n";
  std::cout << "INFO END\n" << std::flush;
}

void write_tensors(const uocr::WeightStore& weights) {
  for (const std::string& name : weights.names()) {
    const uocr::TensorInfo* info = weights.find(name);
    if (!info) continue;
    std::cout << "TENSOR " << info->name << " " << uocr::dtype_name(info->dtype)
              << " " << (info->shape.empty() ? "scalar" : info->shape_string())
              << " " << info->nbytes << "\n";
  }
  std::cout << "TENSORS END\n" << std::flush;
}

void write_error(const std::string& message) {
  std::cout << "ERROR " << base64_encode(message) << "\n" << std::flush;
}

int serve(const Manifest& manifest, const uocr::WeightStore& weights) {
  std::string line;
  while (std::getline(std::cin, line)) {
    if (!line.empty() && line.back() == '\r') line.pop_back();
    if (line == "INFO") {
      write_info(manifest, weights);
    } else if (line == "TENSORS") {
      write_tensors(weights);
    } else if (line == "RESET") {
      std::cout << "OK\n" << std::flush;
    } else if (line == "QUIT") {
      break;
    } else if (line.rfind("GENERATE", 0) == 0) {
      write_error("generation is not implemented yet: the C++ engine has "
                  "stage 1 (weights) only; stages 2-6 are next");
    } else if (!line.empty()) {
      write_error("unknown request: " + line);
    }
  }
  return 0;
}

} // namespace

int main(int argc, char** argv) {
  std::string model_directory;
  bool info_only = false;
  bool tensors_only = false;

  for (int i = 1; i < argc; ++i) {
    const std::string arg = argv[i];
    if (arg == "--model" && i + 1 < argc) {
      model_directory = argv[++i];
    } else if (arg == "--info") {
      info_only = true;
    } else if (arg == "--tensors") {
      tensors_only = true;
    } else if (arg == "--version") {
      std::cout << kVersion << "\n";
      return 0;
    } else if (arg == "--help" || arg == "-h") {
      print_usage();
      return 0;
    } else if (arg == "serve") {
      // default mode
    } else {
      std::cerr << "unknown argument: " << arg << "\n";
      print_usage();
      return 2;
    }
  }

  if (model_directory.empty()) {
    print_usage();
    return 2;
  }

  Manifest manifest;
  std::string error;
  if (!load_manifest(model_directory, &manifest, &error)) {
    std::cerr << error << "\n";
    return 1;
  }
  auto weights = uocr::WeightStore::open(model_directory, &error);
  if (!weights) {
    std::cerr << "failed to load weights: " << error << "\n";
    return 1;
  }

  if (info_only) {
    std::cout << "name: " << manifest.name << "\n"
              << "architecture: " << manifest.architecture << "\n"
              << "max_sequence: " << manifest.max_sequence << "\n"
              << "parameters: " << manifest.parameter_count << "\n"
              << "shards: " << weights->shards().size() << "\n"
              << "tensors: " << weights->tensor_count() << "\n"
              << "weight bytes: " << weights->total_bytes() << "\n";
    return 0;
  }
  if (tensors_only) {
    for (const std::string& name : weights->names()) {
      const uocr::TensorInfo* info = weights->find(name);
      if (!info) continue;
      std::cout << info->name << " " << uocr::dtype_name(info->dtype) << " "
                << (info->shape.empty() ? "scalar" : info->shape_string())
                << " " << info->nbytes << "\n";
    }
    return 0;
  }

  return serve(manifest, *weights);
}
