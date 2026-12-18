# llm-cli

A local LLM runtime for macOS: a Go CLI/backend and a custom C++ inference engine.
No third-party inference runtime (llama.cpp, ggml, MLX) is used.

The project is split into exactly two top-level parts:

```
llm-cli/
├── cli/      Go: command-line client, HTTP backend, model store, engine runner
└── engine/   C++: one fully independent implementation per LLM
```

## Architecture

The Go binary has three roles:

- **CLI client** (`cli/cmd`) - `run`, `list`, `show`, `create`, `rm`, `serve`.
- **HTTP backend** (`cli/server`) - serves `/api/*` on `127.0.0.1:11434` and owns
  the model store under `~/.llm/models`.
- **Runner manager** (`cli/runner`) - starts the engine binary for a model's
  architecture and exchanges a small line protocol over stdin/stdout.

The C++ engine has **no common inference core**. Every model lives in its own
folder under `engine/models/<architecture>/` and implements all six stages:
weight loading, tokenizer, transformer runtime, forward pass, sampler, and the
generation/streaming loop. Only the process protocol is shared.

```
engine/
├── models/<architecture>/   self-contained implementation
└── build/models/<arch>/llm-engine
```

A model directory is described by a `manifest` file of `key value` lines
(`name`, `architecture`, `max_sequence`, ...).

## Why a subprocess instead of cgo?

Keeping the engine in a separate process:

- isolates crashes and leaks from the backend,
- lets a single model implementation be rebuilt without touching Go,
- keeps a clean language boundary.

The protocol is documented in `engine/README.md`.

## Build

Requirements: Go 1.23+, Apple clang (Xcode command line tools), make.

```sh
make            # builds each engine model binary and bin/llm
make test       # per-model engine tests + go test
```

## Use

```sh
./bin/llm serve                       # start the backend
./bin/llm create my-model --from path/to/model
./bin/llm list
./bin/llm run my-model "hello"
```
