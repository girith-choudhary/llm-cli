#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <string>
#include <vector>

#include "bpe.h"

namespace {

void check(bool condition, const std::string &what) {
  if (!condition) {
    std::fprintf(stderr, "tokenizer_test: %s\n", what.c_str());
    std::exit(1);
  }
}

void write_file(const std::filesystem::path &path, const std::string &text) {
  std::ofstream out(path, std::ios::binary);
  out << text;
}

}  // namespace

int main() {
  namespace fs = std::filesystem;
  const fs::path dir = fs::temp_directory_path() / "llm_tokenizer_test";
  fs::create_directories(dir);

  // Space maps to U+0120 in the byte-level alphabet.
  const std::string space = "\xC4\xA0";
  const std::string vocab = "{\"h\":0,\"i\":1,\"" + space +
                            "\":2,\"t\":3,\"e\":4,\"r\":5,\"hi\":6}";
  write_file(dir / "vocab.json", vocab);
  write_file(dir / "merges.txt", "#version: 0.2\nh i\n");

  llm::Bpe tokenizer;
  std::string error;
  check(tokenizer.load(dir.string(), &error), error);

  const std::vector<int32_t> expected = {6, 2, 3, 0, 4, 5, 4};  // hi there
  check(tokenizer.encode_bpe("hi there") == expected, "encode");
  check(tokenizer.decode(expected) == "hi there", "decode");

  write_file(dir / "tokenizer.json",
             "{\"model\":{\"type\":\"BPE\",\"vocab\":" + vocab +
                 ",\"merges\":[\"h i\"]},\"added_tokens\":[{\"id\":7,"
                 "\"content\":\"<|image|>\"}]}");
  llm::Bpe json;
  check(json.load((dir / "tokenizer.json").string(), &error), error);
  check(json.encode_bpe("<|image|>hi") == std::vector<int32_t>({7, 6}),
        "added token");
  return 0;
}
