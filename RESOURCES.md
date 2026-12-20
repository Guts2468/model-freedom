# Resources

All resources below are open-source packages or official documentation. No proprietary asset, telemetry service, or cloud-only dependency is used.

| Resource | URL | Version observed | License | Use |
| --- | --- | --- | --- | --- |
| FastAPI | https://pypi.org/project/fastapi/ | 0.168.2 | MIT (PyPI classifier) | Local HTTP API |
| Uvicorn | https://pypi.org/project/uvicorn/ | 0.58.0 | BSD-3-Clause (PyPI classifier) | ASGI server |
| Pydantic | https://pypi.org/project/pydantic/ | 2.14.4 | MIT (PyPI classifier) | API data validation |
| HTTPX | https://pypi.org/project/httpx/ | 0.29.0 | BSD-3-Clause (PyPI classifier) | Tests and optional Hub client |
| pytest | https://pypi.org/project/pytest/ | 9.2.0 | MIT (PyPI classifier) | Test runner |
| PySide6 | https://pypi.org/project/PySide6/ | 6.12.1 | LGPLv3/GPLv3 (PyPI classifiers, Qt licensing) | Optional desktop shell |
| llama-cpp-python | https://pypi.org/project/llama-cpp-python/ | 0.3.38 | MIT | Optional GGUF inference and native LoRA support |
| Hugging Face Hub | https://github.com/huggingface/huggingface_hub | 2.8.0 | Apache-2.0 | Optional opt-in Hub integration |
| Vite | https://vite.dev/ | npm latest at install | MIT | Frontend build tool |
| React | https://react.dev/ | npm latest at install | MIT | Frontend UI library |
| TypeScript | https://www.typescriptlang.org/ | npm latest at install | Apache-2.0 | Frontend type checking |

## Reference documentation consulted

- Qt Linux requirements: https://doc.qt.io/qt-6/linux-requirements.html
- Tauri Linux prerequisites: https://tauri.app/start/prerequisites/
- llama-cpp-python project: https://github.com/abetlen/llama-cpp-python
- GGUF specification: https://github.com/ggml-org/ggml/blob/master/docs/gguf.md
- Safetensors format: https://github.com/huggingface/safetensors

## Notes

- Python packages already present in `/opt/venv` were reused when possible.
- `llama-cpp-python` is optional because compilation may require platform-specific toolchains; the app reports availability instead of hiding it.
- Only loopback network services are started by default. Hugging Face calls require explicit opt-in in the UI.
