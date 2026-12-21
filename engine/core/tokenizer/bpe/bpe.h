#pragma once

#include <cstdint>
#include <string>
#include <string_view>
#include <unordered_map>
#include <utility>
#include <vector>

namespace llm {

// Byte-level BPE tokenizer. Loads a Hugging Face tokenizer.json, or a
// directory holding vocab.json and merges.txt.
//
// The vocabulary and merges are exact. The pre-tokenizer is a byte-oriented
// approximation of the GPT-2 split pattern.
class Bpe {
 public:
  bool load(const std::string &path, std::string *error);  // file or dir

  std::vector<int32_t> encode_bpe(std::string_view text) const;
  std::string decode(const std::vector<int32_t> &ids) const;

  size_t size() const { return id_to_token_.size(); }

 private:
  bool load_json_file(const std::string &path, std::string *error);
  bool load_vocab_and_merges(const std::string &vocab_path,
                             const std::string &merges_path,
                             std::string *error);
  void install(std::unordered_map<std::string, int32_t> vocab,
               std::vector<std::pair<std::string, std::string>> merges,
               std::vector<std::pair<std::string, int32_t>> added);

  std::vector<std::string> split(std::string_view text) const;
  std::vector<int32_t> encode_chunk(std::string_view chunk) const;
  int32_t id_of(const std::string &token) const;

  std::unordered_map<std::string, int32_t> token_to_id_;
  std::vector<std::string> id_to_token_;
  std::unordered_map<std::string, int32_t> merge_ranks_;
  std::vector<std::pair<std::string, int32_t>> added_tokens_;
};

}  // namespace llm
