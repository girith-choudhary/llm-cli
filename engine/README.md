# Engine

The C++ side of the runtime. There is deliberately **no common inference
engine**: every model under `models/` is a complete standalone program that
implements all six stages itself.

```
engine/
├── Makefile              builds every models/<arch>/ into its own binary
├── models/
│   └── <architecture>/   self-contained implementation (see models/README.md)
└── build/                generated: build/models/<arch>/llm-engine
```

## The six stages (owned by each model)

1. Model artifact / weight loading
2. Tokenizer
3. Transformer runtime (tensors, KV cache, backend kernels)
4. Forward pass
5. Sampler
6. Generation loop + token streaming

Duplication between model folders is intentional: it lets each inference path
be customized and studied independently.

## Process contract

The Go runner starts one binary per architecture:

```
build/models/<architecture>/llm-engine --model <model-directory> serve
```

`stdout` carries the line protocol; `stderr` is free-form logging.

Requests, one per line:

```
INFO
GENERATE <max_tokens> <temperature> <top_k> <top_p> <seed> <prompt_base64>
RESET
QUIT
```

Responses:

```
INFO <key> <value>          repeated, terminated by: INFO END
TOKEN <id> <text_base64>
DONE <reason> <prompt_tokens> <completion_tokens>
ERROR <message_base64>
OK
```

`INFO` should report at least `architecture`, `name`, `max_sequence` and
`parameters`. `ERROR` is used for malformed requests and runtime failures.
After `DONE` or `ERROR` the process must be ready for the next request.

## Model directory

Each model directory contains a `manifest` file of `key value` lines. The Go
store reads `architecture` to pick the binary; the model's own C++ code reads
whatever else it needs (`name`, `max_sequence`, file names, hyperparameters).

## Adding a model

Create `models/<architecture>/`, add a `main.cpp` implementing the contract,
and any other files you want. `make` picks it up automatically.
