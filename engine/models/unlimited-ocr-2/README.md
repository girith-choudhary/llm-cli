# Unlimited OCR 2 (Baidu)

Self-contained implementation. Everything this model needs lives in this
folder; there is no shared engine code.

## Status

- **Reference inference: working locally on this Mac** (M1 Max, 32 GB).
  - CPU: 32 tokens in ~30 s.
  - MPS: 32 tokens in ~18 s (GPU access needs an escalated process in the
    Codex sandbox).
  - Verified output on a generated test page: `<PAGE><BLOCK>title...<FORK>Hello from Unlimited OCR 2`.
- **C++ engine: stage 1 (weights) implemented.**
  - `safetensors.{h,cpp}`: mmap loader for BF16/F16/F32/I64/... shards.
  - `json.{h,cpp}`: minimal JSON parser for safetensors headers.
  - `main.cpp`: engine stdio protocol (`INFO`, `TENSORS`, `RESET`, `QUIT`;
    `GENERATE` returns an explicit not-implemented error).
  - Stages 2-6 are next: tokenizer, vision tower, MoE decoder, sampler, loop.

## Verified architecture

Vision tower (`model.sam_model` + `model.vision_model` + `model.projector`):

- Input: one global view, RGB 1024x1024, normalized with mean/std 0.5.
- SAM ViT-B: patch 16 -> 64x64 tokens, width 768, 12 blocks, windowed
  attention (window 14) with global attention at blocks 2, 5, 8, 11,
  decomposed relative position bias.
- Neck: 1x1 conv 768->256, LayerNorm2d, 3x3 conv 256->256, LayerNorm2d.
- `net_2`: 3x3 stride-2 conv 256->512 (32x32); `net_3`: 3x3 stride-2 conv
  512->1024 (16x16). So SAM emits 256 tokens of width 1024.
- CLIP-L branch is fed those SAM tokens (not raw pixels): 24 transformer
  layers, width 1024, 16 heads, MLP 4096, pre-LN, quick-GELU, plus a cls token
  (257 tokens total).
- Concat CLIP tokens (drop cls) with the flattened SAM tokens -> 256 tokens of
  width 2048; linear projector 2048->1280.
- Reshape 16x16, append one newline per row (16x17=272), then a view
  separator -> 273 image tokens per page (`per_page_image_tokens`).

Decoder (`model.layers.*`):

- 12 layers, hidden 1280, 10 query heads / 10 KV heads, head dim 128,
  v-head dim 128, vocab 129280, RoPE theta 500000 (YaRN factor 4).
- MoE: 64 routed experts, top-6 per token, 2 shared experts,
  `moe_intermediate_size` 896; first layer dense.
- SR-SWA / DASH sparse attention: block 32, local window 128,
  index dim 128, 1 index head, page-aware image buckets, 2D page/token RoPE
  (`page2d`, page theta 256, token theta 10000).

Weights: 2 safetensors shards, 2819 tensors, 3.34B params, 6.69 GB (BF16).

## Reference run

The reference (PyTorch) setup used for verification is reproducible:

```sh
# Python 3.10 + torch + transformers 4.52.1 + the HF repo code and weights
# (patched: .cuda() -> .to(inputs_embeds.device) in modeling_unlimitedocr.py)
HF_HOME=<dir> PYTORCH_ENABLE_MPS_FALLBACK=1 python run_ocr.py
```

Model directory layout expected by the C++ engine:

```
<model-dir>/
├── manifest                        key value metadata (architecture, ...)
├── config.json                     HF config
├── tokenizer.json                  BPE tokenizer
└── model-0000*-of-00002.safetensors weights
```
