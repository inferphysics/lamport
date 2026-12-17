# Engine profiles

One file per engine version: the tensor-parallel legality rules of that version, as data
(`engine-profile-v1`; design in [`docs/design/engine-profiles.md`](../docs/design/engine-profiles.md)).
They are embedded in the binary (`crates/lamport-core/src/profile`), so legality needs no file I/O.

Each rule is a constraint on a sharding primitive (QKV, column, row, fused MoE, linear attention,
Mamba-2, vocabulary, vision), written in a closed expression language and checked when the profile
loads. Each rule cites the file, the enclosing symbol and the condition in the engine's source.

| File | Engine | Commit | Verified |
|---|---|---|---|
| `vllm/0.34.0.yaml` | vLLM 0.34.0 | `62d4bc3c` | source read; matches `tests/fixtures/legality/vllm-0.34.0.json` exactly (1–64 devices, every shipped model) |
| `sglang/1.0.0.yaml` | SGLang 1.0.0 | `168f85b3` | source read for every shipped architecture; matches `tests/fixtures/legality/sglang-1.0.0.json` exactly (1–64 devices, every shipped model) |

`architectures` holds sourced exceptions per Hugging Face architecture: rules skipped (`skip`),
extra rules (`extra`), group sizes that differ from the profile's (`groups`, e.g. Gemma 4's
attention on SGLang's full TP group), and flags the engine needs to serve the architecture as
planned (`launch`, e.g. SGLang's `--enable-multimodal` for Gemma 3). A rule can be limited to
attention or feed-forward tensors with `part_of`, since SGLang shards them over different groups
under attention data parallelism.

Adding a version: copy the previous file, update `version`, `applies_to` and `commit`, and change
only the rules whose source changed.
