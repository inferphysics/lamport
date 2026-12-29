"""Print static assertions for clang against the pinned llama.cpp and ggml headers."""

import ctypes as ct

from capture import Batch, ContextParams, ModelParams

print('#include "llama.h"')
print("#define CHECK(expr) _Static_assert((expr), #expr)")
for name, cls in [
    ("llama_batch", Batch),
    ("llama_model_params", ModelParams),
    ("llama_context_params", ContextParams),
]:
    record = "struct " + name
    print(f"CHECK(sizeof({record}) == {ct.sizeof(cls)});")
    print(f"CHECK(_Alignof({record}) == {ct.alignment(cls)});")
    for key, kind in cls._fields_:
        print(f"CHECK(offsetof({record}, {key}) == {getattr(cls, key).offset});")
        print(f"CHECK(sizeof((({record} *)0)->{key}) == {ct.sizeof(kind)});")
for expr in [
    "LLAMA_SPLIT_MODE_NONE == 0",
    "GGML_BACKEND_DEVICE_TYPE_GPU == 1",
    "LLAMA_FLASH_ATTN_TYPE_ENABLED == 1",
    "GGML_TYPE_BF16 == 30",
    "GGML_TYPE_F16 == 1",
    "LLAMA_FTYPE_MOSTLY_BF16 == 32",
    "LLAMA_TOKEN_ATTR_NORMAL == 4",
    "sizeof(llama_seq_id) == 4",
    "sizeof(llama_token) == 4",
    "sizeof(llama_pos) == 4",
]:
    print(f"CHECK({expr});")
