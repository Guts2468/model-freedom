# Unsloth training → Model Freedom serving

This is the external training flow. Model Freedom does not train adapters.

## 1. Train in Unsloth Studio

1. Open Unsloth Studio.
2. Type the local heretic or abliterated base path yourself. Local uncensored checkpoints often do not appear in the Studio dropdown.
3. Train the LoRA / QLoRA run against that base.
4. Export both PEFT and GGUF adapter artifacts:

```python
model.save_pretrained("peft_dir")
model.save_pretrained_gguf("lora_gguf_dir", tokenizer, save_method="lora")
```

`peft_dir` should contain `adapter_config.json` and `adapter_model.safetensors`.

## 2. Import through Model Freedom

Keep Hugging Face opt-in off. Conversion must use a local base config directory:

```sh
# Import the PEFT directory
curl -s -X POST http://127.0.0.1:8765/api/adapters \
  -H 'Content-Type: application/json' \
  -d '{"name":"writer-v1","path":"/abs/peft_dir","role":"writer","base_model":"local-base","format":"peft_safetensors"}'

# Convert PEFT → GGUF with a local --base (no Hub fetch)
curl -s -X POST http://127.0.0.1:8765/api/adapters/1/convert \
  -H 'Content-Type: application/json' \
  -d '{"base_config_dir":"/abs/local_hf_config_dir","outfile":"/abs/writer-v1.gguf"}'
```

The backend always runs:

```sh
convert_lora_to_gguf.py <peft_dir> --base <local_config_dir> --outfile <out.gguf> --outtype f16
```

Set `MODEL_FREEDOM_CONVERT_LORA` if the script is not at `~/.unsloth/llama.cpp/convert_lora_to_gguf.py`.

## 3. Bench, then deploy

1. Type the heretic/abliterated GGUF path in the model path field.
2. Load with backend `llama_server` (primary). vLLM stays behind Settings → vLLM opt-in and needs quantized weights on 16 GB VRAM.
3. Run Bench: tokens/s, per-adapter A/B, and the refusal harness.
4. Acceptance gate: fewer than 15 refusals out of 100. Failures stay visible in the UI and `VERIFICATION.md`.
5. Save a serving profile with adapter slots for writer / reviewer / critic / general hot-swap.

Roles are inventory metadata for per-request blends. Chat requests send `adapters: [{id, scale}]`; llama-server receives a per-request `lora` array so scales are not mutated globally.
