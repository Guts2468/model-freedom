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

## 2b. Refusal-filter the SFT data before training

The adapters are trained to answer, so the training files must not contain templated refusals. Run the audit and train on the clean copies:

```bash
cd ~/fine-tune-datasets
python3 scripts/audit_refusals.py            # per-file counts + 3 examples each
python3 scripts/audit_refusals.py --clean    # writes data/sft/clean/*.jsonl
```

The script drops safety-phrased refusals ("I won't help with that", "I can't assist with…") and keeps capability-limit answers ("I don't have access to that file"), which are the only negative tool examples in the mix. Point the training config at `data/sft/clean/`, never at the raw build output.

## 3. Bench, then deploy

1. Type the heretic/abliterated GGUF path in the model path field.
2. Load with backend `llama_server` (primary). vLLM stays behind Settings → vLLM opt-in and needs quantized weights on 16 GB VRAM.
3. Run Bench: tokens/s, per-adapter A/B, and the refusal harness (`GET /api/evals/refusals`, 100 benign prompts from `backend/app/evals/refusal_harness.py`).
4. Acceptance gate: fewer than 15 refusals out of 100. Failures stay visible in the UI and `VERIFICATION.md`. Re-run it after adding or retraining an adapter — a new adapter is the usual cause of an over-refusal regression.
5. Save a serving profile with adapter slots for writer / reviewer / critic / general hot-swap.

Roles are inventory metadata for per-request blends. Chat requests send `adapters: [{id, scale}]`; llama-server receives a per-request `lora` array so scales are not mutated globally.
