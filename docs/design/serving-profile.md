# Serving profiles (`serving-v1`)

A machine file (`machine-v1`) describes hardware, and every plan depends on it alone. A serving profile describes the software stack that runs a plan on that hardware (#565, part of the vendor serving pipeline #564). It lives in its own file under `serving/` for two reasons:
- One machine can be served by several stacks (vLLM and SGLang on the same GPUs, or a vendor engine beside a vLLM plugin).
- Adding a profile changes no plan and no machine hash (`machine_sha256` in plans and deployment records is the hash of the machine file's bytes).

The format is checked in the Rust core (`crates/lamport-core/src/serving.rs`, `schemas/serving-v1.json`), with unknown fields refused:

| Field | Meaning |
|---|---|
| `name` | The file name, in lower case letters, digits and `-` |
| `machines` | Machine file names (`machines/<name>.yaml`) this profile serves |
| `family` | One of four values: `upstream` (vLLM or SGLang as `lamport plan --engine` launches them), `vllm-plugin` (vLLM with the out-of-tree platform plugin named in `plugin`), `own-engine` (a vendor engine in Kubernetes with its own knobs), `managed` (an API where only capacity and routes are set; no image, device resource or connector) |
| `engine`, `plugin`, `checked` | The engine, the plugin, and the versions the profile was checked against |
| `image` | The worker image, when the stack ships one |
| `device_resource` | The Kubernetes extended resource a worker requests per device, e.g. `nvidia.com/gpu` |
| `kv_connector` | How KV moves from prefill to decode: the engine's connector name, where it stages KV (`buffer_device`) and its transport backends |
| `source` | Where the facts come from |

`lamport export` looks up each role's machine in the shipped vLLM profiles (`lamport.serving.for_machine`). Two profiles for one machine and engine are an error.
- **A vLLM role** takes its device resource and KV connector from the profile.
- **A machine without a profile** keeps the values the exporters assumed before profiles existed (`nvidia.com/gpu`, NIXL over UCX from CUDA memory), and the export says so in a note.
- **A plan-only role** keeps the placeholder: no vLLM runs it, so the vLLM profile says nothing about its device plugin.
- **`--gpu-resource ROLE=NAME`** still overrides the profile.

`serving/nvidia-vllm.yaml` covers the NVIDIA machine files with exactly those values, so NVIDIA exports are unchanged. Profiles for other vendors come with #566 and #567.
