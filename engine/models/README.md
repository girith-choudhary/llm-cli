# Model folders

One folder per LLM, fully self-contained:

```
models/<architecture>/
├── main.cpp          required: CLI parsing + the serve protocol loop
├── tensor.h/.cpp     your own tensor math
├── tokenizer...      your own tokenizer
├── model...          your own transformer + KV cache
├── sampler...        your own sampling
└── (anything else)   kernels, tests, notes, a model-specific Makefile
```

There is no shared engine library and no shared inference header. Each folder
implements all six stages itself:

1. artifact / weight loading
2. tokenizer
3. transformer runtime
4. forward pass
5. sampler
6. generation loop + streaming

The engine Makefile compiles every `.cpp` in the folder into
`build/models/<architecture>/llm-engine`. If the folder has its own `Makefile`,
`make test` at the engine root delegates to it.

The only cross-language contract is the stdio protocol documented in
`../README.md`.
