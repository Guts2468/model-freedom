"""Inspection and cancellation endpoints for persisted agent runs."""

from typing import Any

from fastapi import APIRouter, HTTPException, Request


def create_runs_router() -> APIRouter:
    router = APIRouter(prefix="/api", tags=["agent-runs"])

    @router.get("/agent/runs/{run_id}")
    def get_run(run_id: int, request: Request) -> dict[str, Any]:
        run = request.app.state.store.get_run(run_id)
        if run is None:
            raise HTTPException(status_code=404, detail="Run not found")
        return run

    @router.get("/chats/{chat_id}/runs")
    def list_chat_runs(chat_id: int, request: Request) -> list[dict[str, Any]]:
        return request.app.state.store.list_chat_runs(chat_id)

    @router.post("/agent/runs/{run_id}/stop")
    def stop_run(run_id: int, request: Request) -> dict[str, bool]:
        run = request.app.state.store.get_run(run_id)
        if run is None:
            raise HTTPException(status_code=404, detail="Run not found")
        if run["status"] != "running":
            return {"stopped": False}
        request.app.state.run_cancellations[run_id] = True
        return {"stopped": True}

    return router
