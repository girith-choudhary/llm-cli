<div align="center">

# llm-cli

**Local models, implemented from scratch.**

A Go CLI and C++ inference engine for macOS.  
No llama.cpp. No ggml. No MLX.

[![Go 1.23+](https://img.shields.io/badge/Go-1.23+-00ADD8?style=flat-square&logo=go&logoColor=white)](#quick-start)
[![C++17](https://img.shields.io/badge/C++-17-00599C?style=flat-square&logo=cplusplus&logoColor=white)](#how-it-works)
[![Apple Accelerate](https://img.shields.io/badge/macOS-Apple%20Accelerate-000000?style=flat-square&logo=apple&logoColor=white)](#how-it-works)
[![Status](https://img.shields.io/badge/status-GLM--OCR%20in%20progress-d29922?style=flat-square)](#status)

</div>

## Models

| Model | Size | Task | Status |
| :--- | ---: | :--- | :--- |
| **[GLM-OCR](https://huggingface.co/zai-org/GLM-OCR)** | 0.9B | Image → text | **In progress** |
| **Gemma 4 4B** | 4B | General LLM | Next |
| **[Whisper](https://github.com/openai/whisper)** | — | Speech → text | Planned |
| **[Qwen3-TTS](https://github.com/QwenLM/Qwen3-TTS)** | 0.6B / 1.7B | Text → speech | Planned |

Roadmap: `GLM-OCR → Gemma 4 4B → Whisper → Qwen3-TTS`.

## Quick start

Requires macOS, Xcode Command Line Tools, and Go 1.23+.

```sh
make            # build engine and CLI
make test       # run C++ and Go tests
./bin/llm-cli run glm-ocr
```

Weights download from Hugging Face on first run. Set `HF_TOKEN` for gated repos.

## How it works

```
bin/llm-cli  →  Go runner  →  engine/models/<arch>/llm-engine
```

- `cli/` handles model downloads, local storage, and process management.
- `engine/` implements safetensors loading, byte-level BPE, image preprocessing, CogViT vision encoding, and model execution in C++17.
- Each model lives in `engine/models/<arch>/`, keeping model-specific config and graph code isolated.
- The engine runs as a subprocess, so crashes stay contained and C++ rebuilds never touch the Go layer.

Uses Apple Accelerate for BLAS. No third-party inference runtime underneath.

## Status

Early build. GLM-OCR is the current focus; Gemma 4 4B is next, followed by Whisper and Qwen3-TTS.
