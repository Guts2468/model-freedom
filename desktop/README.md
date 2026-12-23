# Model Freedom desktop packaging

## Development launcher

```sh
python -m pip install -r requirements.txt
npm --prefix frontend install
npm --prefix frontend run build
python desktop/model_freedom_desktop.py
```

The launcher waits on `GET http://127.0.0.1:<port>/api/health`, stores app data in the platform user-data directory (`platformdirs.user_data_dir("model-freedom")`), and accepts:

- `MODEL_FREEDOM_DATA_DIR` — override the user-data directory
- `MODEL_FREEDOM_DB` — override the SQLite path
- `--port` — preferred backend port (default 8765; a free port is chosen if it is busy)
- `--smoke` — load the SPA, print `/api/health`, then exit

## One-command packaged build

```sh
bash scripts/build_desktop.sh
```

This builds the frontend, then runs PyInstaller with `desktop/model_freedom.spec`. The standalone artifact is:

```
dist/model-freedom/model-freedom
```

Smoke-test the packaged binary:

```sh
MODEL_FREEDOM_DATA_DIR=/tmp/model-freedom-smoke \
QT_QPA_PLATFORM=offscreen \
./dist/model-freedom/model-freedom --smoke
```

Installable console entry point after `pip install -e .`:

```sh
model-freedom
```

A Linux desktop entry template lives at `desktop/model-freedom.desktop`.
