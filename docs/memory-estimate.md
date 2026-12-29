# Offline GPU memory estimates
`backend/app/memory_estimate.py` is a pure advisory estimator for **one standard dense GGUF model with full GPU offload**. Callers pass every number explicitly. The module does not call `nvidia-smi`, read `/proc/meminfo`, open model files, or load weights.

`backend/app/gguf_geometry.py` reads architecture geometry from parsed GGUF metadata or a bounded header and can feed the estimator through `estimate_from_gguf_metadata`. Discovery still uses `backend/app/discovery.py` for model indexing.

It is separate from the existing file-size `classify_fit` hint in `backend/app/hub.py`. That hint compares GGUF size to free VRAM or RAM. This estimator never treats file size as full GPU memory.

## What it returns
`estimate_gpu_memory(inputs)` returns a dict with:

| Field | Meaning |
| --- | --- |
| `status` | `unknown`, `insufficient_memory`, or `advisory_within_reported_budget` |
| `reasons` | Why the result is unknown |
| `assumptions` | Modeling assumptions used for this call |
| `components` | Separate byte counts (see below) |
| `free_vram_bytes` | Caller-supplied free VRAM |
| `advisory_headroom_bytes` | `free_vram_bytes - estimated_total_bytes` when both exist |
| `allocated_kv_tokens` | Token count used for the KV formula |
| `disclaimer` | States that the result is not a fit guarantee |

Statuses never use `fits`, `tight`, or `too-large`. A within-budget result is still advisory.

### Components
These stay separate so a caller can see what drove the total:

1. **Weight proxy** (`weight_proxy_bytes`) — GGUF file size. This includes headers and metadata, so it is a proxy for resident weights, not a measured GPU allocation.
2. **KV cache** (`kv_cache_bytes`) — derived from layers, allocated tokens, KV heads, key/value dimensions, and storage types.
3. **Adapter bytes** — caller-specified adapter footprint, often another file-size proxy.
4. **Runtime overhead** — caller-specified CUDA/context/compute workspace allowance.
5. **Reserve** — caller-specified spare capacity that should remain free.
6. **Free VRAM** — caller-specified, not queried.

`estimated_total_bytes` is the sum of weight proxy, KV cache, adapter bytes, runtime overhead, and reserve. Free VRAM is the budget those bytes are compared against.

If any required input is missing or unsupported, `status` is `unknown` and `estimated_total_bytes` is `null`. A lone file size is never promoted to a total GPU estimate.

## KV formula
For a dense transformer with grouped-query attention:

```text
kv_bytes = n_layers
         * allocated_kv_tokens
         * n_kv_heads
         * (bytes(key_length, cache_type_k) + bytes(value_length, cache_type_v))
```
Plain types:

| Type | Bytes per element |
| --- | --- |
| `f32` / `fp32` | 4 |
| `f16` / `fp16` / `bf16` | 2 |

Block-quantized KV types use llama.cpp 32-value blocks, including scale metadata. Key and value lengths must be multiples of 32:

| Type | Bytes per 32-value block |
| --- | --- |
| `q4_0` | 18 |
| `q4_1` | 20 |
| `q5_0` | 22 |
| `q5_1` | 24 |
| `q8_0` | 34 |

Hand-calculated GQA example (Llama-style 8 KV heads, f16 K and V):

```text
32 layers * 4096 tokens * 8 KV heads * (128 + 128) * 2 bytes = 536870912 bytes (512 MiB)
```
The same shape with 32 KV heads (MHA) is four times larger: 2 GiB.

## Context across slots
Provider settings in this repo expose `n_ctx` and `n_gpu_layers`. They do not currently expose `n_parallel`. The estimator still takes slot policy explicitly:

- Default `context_allocation="shared"`: `allocated_context` is the **total** KV token capacity, matching llama.cpp `-c` / `n_ctx`. Parallel slots share that pool. KV bytes are **not** multiplied by `n_parallel`.
- `context_allocation="per_slot"`: KV is sized for `allocated_context * n_parallel`. `n_parallel` is required; omitting it returns `unknown`.

Callers must pass the policy that matches the runtime they intend to launch. Guessing the wrong policy under- or over-states KV memory.

## GGUF geometry
`parse_gguf_metadata` reads the GGUF header only. Header reads are bounded: at most 4096 KV pairs and 64 MiB of header bytes. Unknown value types, truncated reads, and over-cap files return `{}` so discovery can skip them and continue.

`extract_gguf_geometry(metadata)` / `read_gguf_geometry(path)` pull architecture-prefixed keys:

| Field | GGUF key |
| --- | --- |
| `architecture` | `general.architecture` |
| `n_layers` | `{arch}.block_count` |
| `embedding_length` | `{arch}.embedding_length` |
| `n_heads` | `{arch}.attention.head_count` |
| `n_kv_heads` | `{arch}.attention.head_count_kv` |
| `key_length` | `{arch}.attention.key_length` |
| `value_length` | `{arch}.attention.value_length` |
| `expert_count` | `{arch}.expert_count` |
| `expert_used_count` | `{arch}.expert_used_count` |

llama.cpp will default a missing `key_length` to `embedding_length / head_count` and a missing `head_count_kv` to `head_count`. This extractor does **not** copy those defaults. Missing scalars, per-layer arrays, MoE (`expert_count > 1`), hybrid/SSM layouts, and sliding-window keys return `status: unknown`. `gemma2` is rejected even without an SWA key because llama.cpp defaults that architecture to a 4096-token sliding window. `head_count` must be divisible by `head_count_kv`.

If `embedding_length`, `head_count`, `key_length`, and `value_length` are all present, the extractor also requires `embedding_length` to be divisible by `head_count` and both K/V lengths to equal that quotient.

## `n_gpu_layers` and the output layer
llama.cpp counts the output layer as an extra offload unit. In the local tree at `llama.cpp/src/llama-model.cpp`:

```text
n_gpu_layers() = n_gpu_layers >= 0 ? n_gpu_layers : n_layer_weights() + 1
full offload when n_gpu_layers() > n_layer_weights()
```

For a dense model, `n_layer_weights` is the repeating block count. Therefore:

| `n_gpu_layers` | Classification |
| --- | --- |
| `-1` or `>= n_layers + 1` | full offload |
| `== n_layers` | repeating-layer coverage only; output layer is not fully counted |
| `0 <= n_gpu_layers < n_layers` | partial offload |

The estimator scores only full offload. `n_gpu_layers == n_layers` is `unknown`, even though every repeating block index is named by that value.

## Helper
`estimate_from_gguf_metadata(metadata, runtime)` extracts geometry, then calls the pure estimator. `runtime` must supply cache types, `n_gpu_layers`, adapter bytes, runtime overhead, reserve, and free VRAM. Those fields are never filled in when missing.

```py
from app.discovery import parse_gguf_metadata
from app.gguf_geometry import estimate_from_gguf_metadata

metadata = parse_gguf_metadata(path)
metadata["file_size_bytes"] = path.stat().st_size
result = estimate_from_gguf_metadata(
    metadata,
    {
        "allocated_context": 4096,
        "cache_type_k": "f16",
        "cache_type_v": "f16",
        "n_gpu_layers": -1,
        "adapter_bytes": 0,
        "runtime_overhead_bytes": 256 * 1024 * 1024,
        "reserve_bytes": 512 * 1024 * 1024,
        "free_vram_bytes": 16 * 1024 * 1024 * 1024,
    },
)
```

## Inputs
All values are explicit. Missing required fields produce `unknown`.

| Input | Source a caller might already have | Notes |
| --- | --- | --- |
| `architecture` | Discovery metadata `architecture` / `general.architecture` | Allowlisted dense families only |
| `file_size_bytes` or `file_size` | Discovery `size_bytes` | Weight proxy only |
| `n_layers` | GGUF `{arch}.block_count` | Required |
| `allocated_context` | Profile / provider `n_ctx` | Not the model's trained `context_length` unless the caller chooses that |
| `n_kv_heads` | `{arch}.attention.head_count_kv` | Per-layer arrays are unsupported |
| `key_length`, `value_length` | `{arch}.attention.key_length` / `value_length` | Required; not inferred here |
| `cache_type_k`, `cache_type_v` | Launch flags, if any | Required; no silent f16 default |
| `n_gpu_layers` | Profile / provider `n_gpu_layers` | `-1` or `>= n_layers + 1` means full offload |
| `adapter_bytes` | Adapter file sizes | Pass `0` when unused |
| `runtime_overhead_bytes` | Caller policy | Required |
| `reserve_bytes` | Caller policy | Required |
| `free_vram_bytes` or `free_vram` | For example `resources.vram_status()["free_bytes"]` after the **caller** queried hardware | This module does not call `resources.py` |
| `n_parallel` | Runtime slot count | Default `1` |
| `context_allocation` | `shared` or `per_slot` | Default `shared` |
| `expert_count` | GGUF expert count, if present | Values `> 1` are unknown |

Quantities may be integer bytes or `{"value": n, "unit": "GiB"}`. Supported units: `bytes`, `KiB`, `MiB`, `GiB` (1024-based) and `KB`, `MB`, `GB` (1000-based). `resources.parse_nvidia_smi_memory` converts nvidia-smi MiB with `1024 * 1024`; pass those byte counts or use `MiB`/`GiB`.

## Unknown results
The estimator returns `unknown` with reasons when:

- required inputs are missing or invalid
- the architecture is not in the dense allowlist
- `expert_count > 1` (MoE)
- a cache type is unsupported (`iq4_nl`, K-quants, and similar)
- quantized KV dimensions are not block-aligned
- `n_gpu_layers` is partial (`0 <= n_gpu_layers < n_layers`)
- `n_gpu_layers == n_layers` (repeating layers named, output layer not counted)
- `n_kv_heads` is a per-layer array
- units are unknown
- per-slot context is requested without `n_parallel`

## Example
```py
from app.memory_estimate import estimate_gpu_memory

result = estimate_gpu_memory(
    {
        "architecture": "llama",
        "file_size": {"value": 4, "unit": "GiB"},
        "n_layers": 32,
        "allocated_context": 4096,
        "n_kv_heads": 8,
        "key_length": 128,
        "value_length": 128,
        "cache_type_k": "f16",
        "cache_type_v": "f16",
        "n_gpu_layers": -1,
        "adapter_bytes": 0,
        "runtime_overhead_bytes": 256 * 1024 * 1024,
        "reserve_bytes": 512 * 1024 * 1024,
        "free_vram": {"value": 16, "unit": "GiB"},
        "n_parallel": 1,
    }
)
```
For that input, KV cache is 512 MiB and the advisory total is weight proxy + KV + overhead + reserve. The status is still not a fit claim.

## Limitations
- Advisory only. Real usage depends on allocator fragmentation, CUDA graphs, flash-attention workspace, driver reserve, display outputs, and other processes.
- File size is not resident weight memory. Quantized GGUF files can expand or stay compressed depending on the backend.
- Full GPU offload only. Partial offload, CPU KV, and unified memory are out of scope.
- Dense decoder models only. MoE expert weights, multimodal projectors (`mmproj`), speculative draft models, and hybrid recurrent layers are out of scope.
- Sliding-window / SWA caches are not modeled and are rejected by the geometry extractor.
- Compute buffers, logits, batch (`n_batch`), and prompt-processing scratch are not derived. Put them in `runtime_overhead_bytes` if needed.
- Adapter memory is a caller-supplied byte count, not a parsed LoRA rank/shape estimate.
- Discovery still stores raw GGUF keys. Callers that want estimator inputs should run `extract_gguf_geometry` or `estimate_from_gguf_metadata`.
- The model picker requests estimates from `POST /api/models/memory-estimate`. Settings supplies optional cache, runtime overhead and reserve assumptions. Missing inputs or a resident model can prevent a headroom verdict.
- Output-layer counting was verified against the local llama.cpp sources named above, not against every installed `llama-server` binary.
- MTP / `n_layer_nextn` extra blocks are not modeled; geometry uses `{arch}.block_count` only.

## Saving memory assumptions

The K and V selectors accept `f16`, `fp16`, `f32`, `fp32`, `bf16`, `q8_0`, `q4_0`, `q4_1`, `q5_0` and `q5_1`. These choices affect estimates only. They do not change model launch flags.

Each Settings save commits all submitted changes together. If storage fails, the previous values remain in place and the panel keeps the draft for retry. Blank overhead or reserve inputs clear the assumption. Zero is an explicit value.

The panel omits untouched switches so a memory-only save preserves changes made elsewhere. A switch changed and then switched back still counts as edited. If two clients edit the same field, the last successful save wins. Each estimate reads its four assumptions together.

When sending all three panel switches (`hf_opt_in`, `file_tools_enabled`, `vllm_opt_in`) together with memory assumptions to `POST /api/settings`, include `X-Settings-Fields` with the comma-separated names of the fields in the request body. Older panels included all switches automatically. The server rejects these mixed forms without the header with HTTP 409 before writing. Reload an old tab and reapply your edits. Switch-only and partial requests still work without the header.

## Reading context cost in the picker

For supported estimates the picker divides KV cache bytes by allocated KV tokens
and scales the result to 1,024 tokens. This includes all allocated slots. Reducing
context lowers projected cache use while leaving the weight proxy unchanged.
If the shortage equals or exceeds the whole KV cache, reducing context alone
cannot produce positive headroom. Free GPU memory or choose a smaller model.

The device monitor samples current usage independently. The picker uses a
snapshot from the estimate request. Use **Refresh estimate** after other applications release memory. The picker
clears its snapshot after 60 seconds. Refreshing or reopening requests a fresh
estimate. Device polling does not reread model headers.

When the allocated token pool equals the requested context and the estimate
has consistent totals, the picker compares half and quarter contexts. It skips
fractional sizes and sizes below 128 tokens. For each row, the new KV cache
scales with token count. All other costs, including reserve, stay fixed.
A positive balance is projected headroom, with no guarantee of a successful
load. The comparison does not change settings or launch a model.
