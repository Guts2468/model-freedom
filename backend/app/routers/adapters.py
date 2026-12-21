from pathlib import Path
from typing import Any

from fastapi import APIRouter, HTTPException, Response
from pydantic import BaseModel, Field

from app import adapters as adapter_lib
from app import file_tools
from app.providers.base import AdapterFormat
from app.store import Store


class AdapterImportRequest(BaseModel):
    name: str = Field(min_length=1, max_length=200)
    path: str = Field(min_length=1)
    role: str = "general"
    base_model: str = ""
    format: str | None = None
    scale: float = Field(default=1.0, ge=0.0, le=100.0)


class AdapterConvertRequest(BaseModel):
    base_config_dir: str | None = None
    outfile: str | None = None


class AdapterValidateRequest(BaseModel):
    adapter_id: int
    backend: str
    base_model: str | None = None


def create_adapters_router(store: Store) -> APIRouter:
    router = APIRouter(prefix="/api/adapters", tags=["adapters"])

    def confined(path: Path) -> Path:
        try:
            return file_tools.ensure_within_roots(path, store.list_scan_roots())
        except ValueError as error:
            raise HTTPException(status_code=400, detail=str(error)) from error

    @router.get("", response_model=list[dict[str, Any]])
    def list_adapters() -> list[dict[str, Any]]:
        return store.list_adapters()

    @router.post("", status_code=201, response_model=dict[str, Any])
    def import_adapter(payload: AdapterImportRequest) -> dict[str, Any]:
        target = confined(Path(payload.path))
        if not target.exists():
            raise HTTPException(status_code=404, detail="Adapter path not found")
        try:
            detected = adapter_lib.detect_format(target)
            if payload.format and AdapterFormat(payload.format) != detected:
                raise ValueError("Declared adapter format does not match the path")
            record = adapter_lib.inventory_record(
                name=payload.name,
                path=target,
                role=payload.role,
                base_model=payload.base_model,
                adapter_format=detected,
                scale=payload.scale,
            )
        except ValueError as error:
            raise HTTPException(status_code=400, detail=str(error)) from error
        return store.save_adapter(record)

    @router.post("/validate", response_model=dict[str, Any])
    def validate_adapter(payload: AdapterValidateRequest) -> dict[str, Any]:
        record = store.get_adapter(payload.adapter_id)
        if record is None:
            raise HTTPException(status_code=404, detail="Adapter not found")
        try:
            adapter_lib.validate_adapter_for_backend(record, payload.backend, payload.base_model)
        except ValueError as error:
            raise HTTPException(status_code=400, detail=str(error)) from error
        return {"ok": True, "adapter_id": payload.adapter_id, "backend": payload.backend}

    @router.post("/{adapter_id}/convert", response_model=dict[str, Any])
    def convert_adapter(adapter_id: int, payload: AdapterConvertRequest) -> dict[str, Any]:
        record = store.get_adapter(adapter_id)
        if record is None:
            raise HTTPException(status_code=404, detail="Adapter not found")
        if record.get("format") != AdapterFormat.peft_safetensors.value:
            raise HTTPException(status_code=400, detail="Only PEFT adapters can be converted to GGUF")
        if not payload.base_config_dir:
            raise HTTPException(
                status_code=400,
                detail="A local base config directory is required so conversion does not fetch from Hugging Face",
            )
        peft_dir = confined(Path(record["path"]))
        base_dir = confined(Path(payload.base_config_dir))
        outfile = Path(payload.outfile) if payload.outfile else peft_dir.parent / f"{record['name']}.gguf"
        outfile = confined(outfile if outfile.is_absolute() else outfile.resolve())
        try:
            command = adapter_lib.build_convert_command(peft_dir, base_dir, outfile)
            adapter_lib.run_convert(command)
        except (ValueError, FileNotFoundError) as error:
            raise HTTPException(status_code=400, detail=str(error)) from error
        except RuntimeError as error:
            raise HTTPException(status_code=500, detail=str(error)) from error
        converted = adapter_lib.inventory_record(
            name=record["name"],
            path=outfile,
            role=record.get("role") or "general",
            base_model=record.get("base_model") or "",
            adapter_format=AdapterFormat.gguf,
            scale=float(record.get("scale", 1.0)),
        )
        converted["source_adapter_id"] = adapter_id
        return store.save_adapter(converted)

    @router.delete("/{adapter_id}", status_code=204)
    def delete_adapter(adapter_id: int, response: Response) -> None:
        if not store.delete_adapter(adapter_id):
            raise HTTPException(status_code=404, detail="Adapter not found")
        response.status_code = 204

    return router
