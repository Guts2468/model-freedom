"""Fixed synthetic comparisons. No chat pipeline, persistence or network client."""
import time
from contextlib import closing
from datetime import datetime, timezone
from uuid import uuid4

from app.evals import compare_runs as scoring

MAX_TOKENS = 256


def _label(value):
    return str(value).replace("\\", "/").split("/")[-1]


def _measurement(task_id, status, ttft=None, generation=None, prompt=None):
    return dict(task_id=task_id, status=status, ttft_s=ttft,
                generation_tokens_per_second=generation, prompt_tokens_per_second=prompt,
                detail={"fail": "Expected answer criteria unmet.",
                        "skipped": "Requires chat storage or attachments."}.get(status))


def _report(snapshot, measured, *, live):
    return dict(
        id=uuid4().hex if live else snapshot["name"],
        mode="live" if live else "fixture",
        created_at=datetime.now(timezone.utc).isoformat() if live else None,
        model=_label(snapshot["model"] or "Unknown model"),
        adapters=[f"{_label(a['id'])} × {a['scale']}" for a in snapshot["adapter_scales"]],
        n_ctx=snapshot["context"].get("n_ctx"),
        temperature=snapshot["sampling"].get("temperature"),
        max_tokens=MAX_TOKENS if live else snapshot["sampling"].get("max_tokens"),
        measured=measured,
    )


def examples():
    return [_report(run, [
        _measurement(row["task_id"], row["status"], row.get("ttft_s"),
                     row.get("generation_tokens_per_second"), row.get("prompt_tokens_per_second"))
        for row in run["measured"]
    ], live=False) for run in scoring.run_offline()["runs"]]


def run_comparison(active, lease, status):
    snapshot = scoring._status_snapshot(status)
    adapters = [scoring._chat_adapter_request(a) for a in snapshot["adapter_scales"]]
    params = {**snapshot["sampling"], "max_tokens": MAX_TOKENS}

    def generate(task):
        messages = [*task.get("history", []), {"role": "user", "content": task["prompt"]}]
        start = time.perf_counter()
        ttft = None
        chunks = []
        with closing(active.stream_deltas(messages, params, adapters=adapters, pin=lease)) as stream:
            while True:
                try:
                    kind, text = next(stream)
                except StopIteration as end:
                    rates = scoring.provider_rates(end.value)
                    break
                if kind == "content":
                    if ttft is None and text.strip():
                        ttft = time.perf_counter() - start
                    chunks.append(text)
        if ttft is None:
            raise RuntimeError("Empty completion")
        return "".join(chunks), ttft, rates

    tasks = scoring.load_tasks(scoring.DEFAULT_FIXTURES)
    generate({"prompt": "Reply with the single word ready."})
    measured = []
    for task in tasks:
        if scoring._live_skip_reason(task):
            measured.append(_measurement(task["id"], "skipped"))
            continue
        output, ttft, rates = generate(task)
        passed = scoring.score_task(task, output)["passed"]
        measured.append(_measurement(task["id"], "pass" if passed else "fail", ttft, *rates))
    return _report(snapshot, measured, live=True)
