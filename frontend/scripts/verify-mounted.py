#!/usr/bin/env python3
"""Mounted React verification for composer, model picker, Settings, and reruns.

Starts a synthetic local API and Vite, then drives Chromium through Playwright.
No real user data, model files, or external services are used.
"""
from __future__ import annotations

import json
import os
import socket
import subprocess
import sys
import threading
import time
import urllib.error
import urllib.request
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlparse

ROOT = Path(__file__).resolve().parents[1]
API_HOST = "127.0.0.1"
API: str

LOCK = threading.Lock()
STREAM_GATE = threading.Event()
STREAM_GATE.set()
STATE = {
    "settings_delay_s": 0.0,
    "settings_fail": False,
    "stream_hold": False,
    "load_calls": [],
    "streams_started": 0,
    "streams_finished": 0,
    "last_stream_had_rerun": False,
}
SETTINGS = {
    "hf_opt_in": False,
    "file_tools_enabled": False,
    "vllm_opt_in": False,
    "setup_complete": True,
    "skill_router_enabled": False,
    "memory_estimate_cache_type_k": None,
    "memory_estimate_cache_type_v": None,
    "memory_estimate_runtime_overhead_bytes": None,
    "memory_estimate_reserve_bytes": None,
}
MODEL = {
    "path": "/synthetic/tiny.gguf",
    "name": "tiny.gguf",
    "format": "gguf",
    "size_bytes": 1048576,
    "modified_at": 1,
    "exists": True,
    "metadata": {"quantization": "Q4_K_M", "architecture": "llama", "context_length": 4096,
                 "tokenizer.chat_template": "[INST] PRIVATE_TEMPLATE [/INST] {{ raise_exception('Only user and assistant roles are supported!') }}"},
}
ADAPTER = {
    "id": 1,
    "path": "/synthetic/style.gguf",
    "name": "Style",
    "alpha": 1.0,
    "scale": 1.0,
    "enabled": True,
    "role": "general",
}
CHAT = {
    "id": 1,
    "title": "Synthetic chat",
    "project_id": None,
    "skills": [],
    "transcript_version": 1,
    "attachments": [],
    "messages": [
        {"id": 1, "role": "user", "content": "hello"},
        {"id": 2, "role": "assistant", "content": "ORIGINAL-ANSWER", "reasoning": "ORIGINAL-REASONING"},
    ],
}
INFERENCE = {"backend_available": True, "loaded": False, "adapters": [], "backend": "llama_server"}


def reset_chat() -> None:
    CHAT.update({
        "transcript_version": 1,
        "messages": [
            {"id": 1, "role": "user", "content": "hello"},
            {"id": 2, "role": "assistant", "content": "ORIGINAL-ANSWER", "reasoning": "ORIGINAL-REASONING"},
        ],
    })


class Handler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"

    def log_message(self, fmt, *args):
        return

    def _read_json(self):
        length = int(self.headers.get("Content-Length") or 0)
        if not length:
            return {}
        raw = self.rfile.read(length)
        return json.loads(raw.decode("utf-8")) if raw else {}

    def _send(self, status, payload):
        body = payload if isinstance(payload, (bytes, bytearray)) else json.dumps(payload).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        path = urlparse(self.path).path
        if path == "/api/hub/recommended":
            return self._send(200, {"models": [{"repo_id": "org/test", "display_name": "Test model"}]})
        if path == "/api/hub/repo/org/test/variants":
            with LOCK:
                free = STATE.get("disk_free", 2**30)
                space = STATE.get("hub_space", {})
            if free == "error":
                return self._send(503, {"detail": "Synthetic space refresh failed"})
            return self._send(200, {
                "repo_id": "org/test", "managed_free_bytes": free, **space,
                "variants": [{"filename": f"test-{size}.gguf", "size_bytes": size * 2**30,
                              "fit": "unknown", "quantization": f"Q{size}"} for size in (1, 2, 0)],
            })
        if path == "/api/device":
            with LOCK:
                mode = STATE.get("device", "normal")
            if mode == "error":
                return self._send(503, {"detail": "sample unavailable"})
            free = {"zero": 0, "unknown": None}.get(mode, 6 * 2**30)
            return self._send(200, {
                "ram": {"total_bytes": 16 * 2**30, "available_bytes": 8 * 2**30},
                "vram": {"available": True, "name": "Test GPU", "total_bytes": 8 * 2**30,
                         "free_bytes": free, "detail": "synthetic"},
                "gpu": {"available": True, "name": "Test GPU", "detail": "synthetic"},
            })
        if path == "/api/health":
            return self._send(200, {
                "status": "ok", "local_only": True, "database": "ok", "telemetry": False,
                "llama_server": {"available": True, "path": "/synthetic/llama-server", "detail": "synthetic"},
            })
        if path == "/api/settings":
            with LOCK:
                delay = STATE["settings_delay_s"]
            if delay:
                time.sleep(delay)
            with LOCK:
                return self._send(200, dict(SETTINGS))
        if path == "/api/scan-roots":
            return self._send(200, {"roots": ["/synthetic"]})
        if path == "/api/fs/browse" or path.startswith("/api/fs/browse?"):
            query = parse_qs(urlparse(self.path).query)
            current = (query.get("path") or ["/synthetic"])[0]
            parent = "/synthetic" if current != "/synthetic" else None
            if current == "/synthetic":
                entries = [{"name": "models", "path": "/synthetic/models", "is_dir": True, "size_bytes": 0}]
            else:
                entries = [{"name": "tiny.gguf", "path": f"{current}/tiny.gguf", "is_dir": False, "size_bytes": 1024}]
            return self._send(200, {"path": current, "parent": parent, "entries": entries})
        if path == "/api/models":
            return self._send(200, [MODEL])
        if path == "/api/inference/status":
            with LOCK:
                return self._send(200, dict(INFERENCE))
        if path == "/api/adapters":
            return self._send(200, [ADAPTER])
        if path in {"/api/projects", "/api/skills", "/api/serving-profiles"}:
            return self._send(200, [])
        if path == "/api/chats":
            return self._send(200, [CHAT])
        if path == "/api/chats/1":
            return self._send(200, CHAT)
        if path == "/api/chats/1/context":
            return self._send(200, {"total_tokens": 12, "budget_tokens": 4096, "sections": []})
        if path == "/__harness/state":
            with LOCK:
                return self._send(200, {
                    "load_calls": list(STATE["load_calls"]),
                    "inference": dict(INFERENCE),
                    "streams_started": STATE["streams_started"],
                    "streams_finished": STATE["streams_finished"],
                    "last_stream_had_rerun": STATE["last_stream_had_rerun"],
                })
        return self._send(404, {"detail": f"missing {path}"})

    def do_POST(self):
        path = urlparse(self.path).path
        body = self._read_json()
        if path == "/__harness/config":
            with LOCK:
                if "disk_free" in body:
                    STATE["disk_free"] = body["disk_free"]
                    STATE["hub_space"] = body.get("hub_space", {})
                if "estimate_mode" in body:
                    STATE["estimate_mode"] = body["estimate_mode"]
                if "device" in body:
                    STATE["device"] = body["device"]
                if "settings_delay_s" in body:
                    STATE["settings_delay_s"] = float(body["settings_delay_s"])
                if "settings_fail" in body:
                    STATE["settings_fail"] = bool(body["settings_fail"])
                if "stream_hold" in body:
                    STATE["stream_hold"] = bool(body["stream_hold"])
                    if STATE["stream_hold"]:
                        STREAM_GATE.clear()
                    else:
                        STREAM_GATE.set()
                if body.get("release_stream"):
                    STREAM_GATE.set()
                if body.get("reset_loads"):
                    STATE["load_calls"] = []
                if body.get("reset_streams"):
                    STATE["streams_started"] = 0
                    STATE["streams_finished"] = 0
                    STATE["last_stream_had_rerun"] = False
                if body.get("reset_chat"):
                    reset_chat()
                if body.get("unload"):
                    INFERENCE.update({"loaded": False, "model_path": None, "adapters": []})
            return self._send(200, {"ok": True})
        if path == "/api/scan-roots":
            root = body.get("path") or body.get("root")
            return self._send(200, {"roots": ["/synthetic"]})
        if path == "/api/settings":
            with LOCK:
                fail = STATE["settings_fail"]
                delay = STATE["settings_delay_s"]
            if delay:
                time.sleep(delay)
            if fail:
                return self._send(500, {"detail": "synthetic save failed"})
            with LOCK:
                SETTINGS.update(body)
                return self._send(200, dict(SETTINGS))
        if path == "/api/inference/load":
            with LOCK:
                STATE["load_calls"].append(body)
                INFERENCE.update({
                    "backend_available": True,
                    "loaded": True,
                    "model_path": body.get("model_path"),
                    "parameters": body.get("parameters"),
                    "adapters": body.get("loras") or [],
                    "backend": body.get("backend") or "llama_server",
                })
                return self._send(200, dict(INFERENCE))
        if path == "/api/inference/unload":
            with LOCK:
                INFERENCE.update({"loaded": False, "model_path": None, "adapters": []})
            return self._send(200, {"unloaded": True})
        if path == "/api/models/memory-estimate":
            with LOCK:
                mode = STATE.get("estimate_mode", "short")
            if mode == "error":
                return self._send(503, {"detail": "Estimate temporarily unavailable"})
            mib = 2**20
            return self._send(200, {
                "status": "unknown" if mode == "unknown" else "insufficient_memory",
                "allocated_kv_tokens": 4096,
                "traced": {"n_ctx": 4096},
                "free_vram_bytes": 152 * mib,
                "advisory_headroom_bytes": None if mode == "unknown" else -40 * mib,
                "reasons": ["Missing assumptions"] if mode == "unknown" else [],
                "components": {"estimated_total_bytes": 192 * mib, "kv_cache_bytes": 64 * mib,
                               "weight_proxy_bytes": 128 * mib},
                "disclaimer": "Advisory estimate only",
            })
        if path == "/api/chat/stream":
            is_rerun = bool(body.get("rerun_from_message_id"))
            with LOCK:
                hold = STATE["stream_hold"]
                STATE["streams_started"] += 1
                STATE["last_stream_had_rerun"] = is_rerun
            self.close_connection = True
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream; charset=utf-8")
            self.send_header("Cache-Control", "no-cache")
            self.send_header("Connection", "close")
            self.end_headers()
            if hold and not STREAM_GATE.wait(timeout=30):
                self.wfile.write(b"data: {\"error\":\"stream hold timed out\"}\n\n\n")
                self.wfile.flush()
                with LOCK:
                    STATE["streams_finished"] += 1
                return
            # Commit before notifying the client. Only the refreshed chat carries this text.
            with LOCK:
                if is_rerun:
                    CHAT["messages"] = [
                        {"id": 1, "role": "user", "content": "hello"},
                        {"id": 3, "role": "assistant", "content": "SAVED-REPLACEMENT", "reasoning": "NEW-REASONING"},
                    ]
                    CHAT["transcript_version"] = 2
                STATE["streams_finished"] += 1
            events = [
                {"reasoning": "NEW-REASONING"},
                {"token": "REPLACEMENT"},
                {"rerun_committed": True, "message_id": 3, "transcript_version": 2},
                {"run_status": "completed", "prompt_tokens": 320, "context_budget": 3072,
                 "timings": {"predicted_n": 15, "predicted_ms": 500, "prompt_per_second": 640}},
                {"done": True},
            ]
            for event in events:
                payload = json.dumps(event, separators=(",", ":"))
                self.wfile.write(f"data: {payload}\n\n".encode("utf-8"))
                self.wfile.flush()
            return
        return self._send(404, {"detail": f"missing {path}"})

    def do_PATCH(self):
        return self._send(200, CHAT)

    def do_DELETE(self):
        return self._send(204, b"")


def api(path, payload=None):
    data = None if payload is None else json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(
        API + path,
        data=data,
        method="POST" if payload is not None else "GET",
        headers={"Content-Type": "application/json"} if payload is not None else {},
    )
    with urllib.request.urlopen(req, timeout=10) as resp:
        raw = resp.read()
        return json.loads(raw.decode("utf-8")) if raw else None


def wait_http(url, server, timeout=20):
    deadline = time.time() + timeout
    last = None
    while time.time() < deadline:
        if server.poll() is not None:
            raise RuntimeError("Vite exited before becoming ready")
        try:
            with urllib.request.urlopen(url, timeout=1) as resp:
                if resp.status < 500:
                    return
        except Exception as exc:  # noqa: BLE001
            last = exc
            time.sleep(0.15)
    raise RuntimeError(f"timed out waiting for {url}: {last}")


def accessible_name(locator):
    return locator.evaluate(
        """el => el.getAttribute('aria-label')
            || el.getAttribute('aria-labelledby')
            || (el.labels && el.labels[0] && el.labels[0].textContent)
            || ''"""
    )


def replace_typed(locator, text):
    locator.click(click_count=3)
    locator.type(text, delay=30)


def ensure_playwright_browsers():
    configured = os.environ.get("PLAYWRIGHT_BROWSERS_PATH")
    home_cache = Path.home() / ".cache" / "ms-playwright"
    if configured and not Path(configured).exists() and home_cache.exists():
        os.environ["PLAYWRIGHT_BROWSERS_PATH"] = str(home_cache)
    elif not configured and home_cache.exists():
        os.environ["PLAYWRIGHT_BROWSERS_PATH"] = str(home_cache)


def run_checks(app_url):
    results = []

    def report(name, ok, detail):
        status = "PASS" if ok else "FAIL"
        print(f"{status} {name}: {detail}", flush=True)
        results.append(ok)
        return ok

    api("/__harness/config", {
        "reset_loads": True, "reset_chat": True, "unload": True,
        "settings_delay_s": 0, "settings_fail": False, "stream_hold": False,
    })

    from playwright.sync_api import sync_playwright

    with sync_playwright() as p:
        browser = p.chromium.launch(headless=True)
        bench = browser.new_page()
        posts = []
        pending = []
        bench_status = dict(INFERENCE, loaded=True, model_path=MODEL["path"])
        sample = dict(id="fixture", mode="fixture", model="Offline example", adapters=[],
                      measured=[dict(task_id="json", status="pass", ttft_s=0.123),
                                dict(task_id="retrieval", status="skipped")])

        def comparisons(route):
            if route.request.method == "GET":
                return route.fulfill(json={"runs": [sample, dict(sample, id="second", model="Second fixture")]})
            posts.append(route.request.post_data_json)
            if len(posts) == 1:
                return route.fulfill(status=409, json={"detail": "Comparison already running"})
            pending.append(route)

        bench.route("**/api/evals/comparisons", comparisons)
        bench.route("**/api/inference/status", lambda route: route.fulfill(
            json=bench_status))
        bench.goto(app_url, wait_until="networkidle")
        bench.locator(".nav-item").filter(has_text="Bench").click()
        bench.locator(".bench-run-option input").first.check(timeout=5000)
        button = bench.locator(".bench-live-button")
        report("benchmark requires opt-in", not posts and button.is_disabled(), str(posts))
        card = bench.locator(".bench-comparison-card")
        report("benchmark excludes skips and renders missing rates",
               all(x in card.inner_text() for x in ["100.0%", "0.123", "—"]), card.inner_text())
        bench.locator(".bench-confirm-label input").check()
        button.click()
        bench.locator(".bench-error").wait_for(timeout=4000)
        button.click()
        bench.locator(".bench-run-option input").first.uncheck()
        bench.locator(".bench-run-option input").nth(1).check()
        pending.pop().fulfill(json=dict(sample, id="new", mode="live", model="Synthetic live"))
        card.nth(1).wait_for(timeout=4000)
        report("benchmark retains latest selection", "Second fixture" in card.nth(1).inner_text(), "pending run")
        bench_status.update(loaded=False, model_path=None)
        bench.get_by_text("Load a local model to enable live benchmarks.", exact=False).wait_for(timeout=10000)
        report("unload preserves comparison", card.count() == 2 and button.is_disabled(), "offline")
        report("benchmark retries explicitly and clears consent",
               posts == [{"confirm_live": True}] * 2 and button.is_disabled(), str(posts))
        bench.set_viewport_size({"width": 480, "height": 800})
        report("benchmark cards stack on narrow screens",
               card.nth(1).bounding_box()["y"] > card.first.bounding_box()["y"], "480px")
        bench.close()
        page = browser.new_page(viewport={"width": 1280, "height": 800})
        page.clock.install()
        memory_requests = []
        page.on("request", lambda req: memory_requests.append(req)
                if urlparse(req.url).path in {"/api/device", "/api/models/memory-estimate"} else None)
        page.goto(app_url, wait_until="networkidle")
        monitor = page.get_by_role("group", name="Live memory monitor")
        refresh = monitor.get_by_role("button", name="Refresh memory readings")
        gpu = monitor.locator(".device-meter").filter(has_text="Test GPU")
        gpu.get_by_text("6.00 GiB free of 8.00 GiB").wait_for(timeout=4000)
        report("live device meters show used percentages",
               gpu.get_by_role("progressbar").get_attribute("aria-valuenow") == "25"
               and "8.00 GiB available" in monitor.inner_text(), monitor.inner_text())
        report("unloaded empty chat keeps the new-chat prompt",
               page.locator(".chat-empty").get_by_text("What can I help you build today?").is_visible(),
               page.locator(".chat-studio").inner_text())

        def sample(mode, expected):
            api("/__harness/config", {"device": mode})
            refresh.click()
            monitor.get_by_text(expected, exact=True).wait_for(timeout=3000)

        sample("zero", "0 B free of 8.00 GiB")
        report("zero free VRAM triggers critical warning",
               gpu.locator(".device-warning.critical").is_visible(), gpu.inner_text())
        # Chromium headless does not reliably hide background tabs. Drive the
        # visibility event and hold the resumed request until we check the UI.
        def visibility(value):
            page.evaluate("""value => {
                Object.defineProperty(document, 'visibilityState', { configurable: true, value });
                document.dispatchEvent(new Event('visibilitychange'));
            }""", value)

        visibility("hidden")
        monitor.get_by_text("Stale", exact=True).wait_for(timeout=2000)
        report("hidden monitor suppresses critical warning",
               not gpu.locator(".device-warning").count(), gpu.inner_text())
        pending = []
        page.route("**/api/device", lambda route: pending.append(route), times=1)
        with page.expect_request("**/api/device"):
            visibility("visible")
        monitor.locator("button:disabled").wait_for(timeout=2000)
        report("pending resume keeps prior sample stale",
               monitor.get_by_text("Stale", exact=True).is_visible()
               and not gpu.locator(".device-warning").count(), monitor.inner_text())
        pending[0].continue_()
        gpu.locator(".device-warning.critical").wait_for(timeout=2000)
        page.evaluate("delete document.visibilityState")
        sample("error", "Stale")
        report("stale sample retains last value and suppresses warnings",
               "0 B free" in gpu.inner_text() and not monitor.locator(".device-warning").count(),
               monitor.inner_text())
        sample("unknown", "Unknown")
        report("unknown VRAM hides usage and warnings",
               not gpu.get_by_role("progressbar").count() and not gpu.locator(".device-warning").count(),
               gpu.inner_text())
        sample("normal", "6.00 GiB free of 8.00 GiB")
        report("monitor recovers after refresh", monitor.get_by_text("Live", exact=True).is_visible(),
               monitor.inner_text())
        page.wait_for_selector("button.model-picker-toggle")
        page.click("button.model-picker-toggle")
        page.wait_for_selector(".model-picker-panel")
        page.locator(".model-picker-panel .picker-row").filter(has_text="tiny.gguf").first.click()
        page.click("button.model-picker-toggle")
        template = page.locator('[aria-label="Chat template advisory"]')
        template.wait_for(timeout=3000)
        report("picker identifies embedded format without displaying template source",
               "Mistral" in template.inner_text() and "assistant roles only" in template.inner_text()
               and "PRIVATE_TEMPLATE" not in template.inner_text(), template.inner_text())
        cost = page.locator(".advisory-note").filter(has_text="allocated tokens")
        cost.wait_for(timeout=4000)
        report("picker uses allocated tokens for context cost",
               "4,096 allocated tokens" in cost.inner_text() and "16.00 MiB per 1,024" in cost.inner_text(),
               cost.inner_text())
        compare = page.get_by_role("table", name="Smaller context estimates")
        compare.wait_for(timeout=3000)
        half = compare.get_by_role("row").filter(has_text="2,048")
        quarter = compare.get_by_role("row").filter(has_text="1,024")
        report("smaller contexts compare projected shortages and headroom",
               "32.00 MiB" in half.inner_text() and "8.00 MiB short" in half.inner_text()
               and "16.00 MiB" in quarter.inner_text() and "8.00 MiB left" in quarter.inner_text(),
               compare.inner_text())
        tip = page.locator(".memory-guidance")
        report("picker recommends the largest tested positive context",
               "1,024 tokens" in tip.inner_text() and "8.00 MiB" in tip.inner_text(), tip.inner_text())
        estimate_refresh = page.get_by_role("button", name="Refresh estimate", exact=True)
        before = api("/__harness/state")["load_calls"]
        for mode, expected in [("unknown", "Missing assumptions"), ("error", "Estimate temporarily unavailable")]:
            api("/__harness/config", {"estimate_mode": mode})
            estimate_refresh.click()
            page.locator(".advisory-section").get_by_text(expected, exact=False).first.wait_for(timeout=3000)
            report(f"{mode} clears comparison", compare.count() == 0, mode)
            if mode == "unknown":
                report("unknown estimate points to Settings without stale advice",
                       "Settings" in tip.inner_text() and "1,024" not in tip.inner_text(), tip.inner_text())
            else:
                report("estimate error clears guidance", tip.count() == 0, mode)
        api("/__harness/config", {"estimate_mode": "short"})
        estimate_refresh.click()
        compare.wait_for(timeout=3000)
        report("retry restores comparison without loading", before == api("/__harness/state")["load_calls"],
               "load calls unchanged")
        page.set_viewport_size({"width": 390, "height": 720})
        # React repositions the portal on resize. Wait for the layout condition.
        fits_picker = """el => {
            const bounds = el.closest('.model-picker-panel').getBoundingClientRect();
            const table = el.getBoundingClientRect();
            return table.left >= bounds.left && table.right <= bounds.right && table.right <= 390;
        }"""
        page.wait_for_function(fits_picker, arg=compare.element_handle(), timeout=3000)
        report("comparison stays inside narrow picker", compare.evaluate(fits_picker),
               str(compare.bounding_box()))
        page.set_viewport_size({"width": 1280, "height": 800})
        page.clock.fast_forward(61_000)
        page.get_by_text("Estimate expired.", exact=True).wait_for(timeout=3000)
        report("expired estimate removes projections", compare.count() == 0 and cost.count() == 0,
               "snapshot expired")
        estimate_refresh.click()
        compare.wait_for(timeout=3000)
        probes = [r for r in memory_requests if urlparse(r.url).path == "/api/device"]
        estimates = [r for r in memory_requests if urlparse(r.url).path == "/api/models/memory-estimate"]
        report("memory requests stay local and limit model data to the estimate",
               bool(probes and estimates)
               and all(r.url == app_url + "/api/device" and r.method == "GET" and not r.post_data for r in probes)
               and all(r.url == app_url + "/api/models/memory-estimate" and r.method == "POST"
                       and set(r.post_data_json) == {"model_path", "n_ctx", "n_gpu_layers"} for r in estimates),
               f"{len(probes)} device probes and {len(estimates)} estimates")
        opener = page.get_by_role("button", name="Browse GGUF", exact=True)
        opener.click()
        dialog = page.locator(".directory-browser")
        dialog.wait_for()
        folder = dialog.locator(".browse-list button").last
        folder.wait_for(timeout=3000)
        close = dialog.get_by_role("button", name="Close browser")
        close.focus()
        page.keyboard.press("Shift+Tab")
        report("model browser wraps reverse Tab", folder.evaluate(
            "el => document.activeElement === el"
        ), "focus remains inside")
        page.keyboard.press("Tab")
        report("model browser wraps forward Tab", close.evaluate(
            "el => document.activeElement === el"
        ), "close button focused")
        page.keyboard.press("Escape")
        dialog.wait_for(state="detached", timeout=3000)
        report("model browser restores opener focus", opener.count() == 1 and opener.evaluate(
            "el => document.activeElement === el"
        ), "picker remains open")
        page.click("button.picker-row")
        page.click("button.primary:has-text('Load')")
        page.wait_for_selector("text=Ready when you are")
        page.locator(".recent-item").first.click()
        page.wait_for_selector("text=ORIGINAL-ANSWER")
        loads_before = api("/__harness/state")["load_calls"]

        page.click("button.plus-btn")
        page.wait_for_selector(".composer-menu")
        composer_row = page.locator(".composer-menu .menu-adapter-row")
        composer_row.locator("input[type=checkbox]").check()
        scale = composer_row.locator("input.adapter-scale")
        replace_typed(scale, "0.33")
        typed = scale.input_value()
        report("composer types 0.33", typed == "0.33", f"value={typed!r}")
        scale.press("Enter")
        after_enter = scale.input_value()
        report("composer Enter commits 0.33", after_enter in {"0.33", "0.330"}, f"value={after_enter!r}")
        replace_typed(scale, "0")
        scale.press("Enter")
        after_zero = scale.input_value()
        report("composer Enter commits zero", after_zero in {"0", "0.0"}, f"value={after_zero!r}")
        replace_typed(scale, "0.33")
        scale.blur()
        after_blur = scale.input_value()
        report("composer blur commits 0.33", after_blur in {"0.33", "0.330"}, f"value={after_blur!r}")
        composer_row.locator("input[type=checkbox]").uncheck()
        checked = composer_row.locator("input[type=checkbox]").is_checked()
        scale_inputs = composer_row.locator("input.adapter-scale").count()
        report("composer disable hides scale and unchecks", (not checked) and scale_inputs == 0, f"checked={checked} scale_inputs={scale_inputs}")
        composer_row.locator("input[type=checkbox]").check()
        restored = composer_row.locator("input.adapter-scale").input_value()
        report("composer re-enable restores one scale", restored in {"0.33", "0.330"}, f"value={restored!r}")
        composer_name = accessible_name(composer_row.locator("input.adapter-scale"))
        report("composer scale has accessible name", bool(str(composer_name).strip()), f"name={composer_name!r}")
        page.mouse.click(10, 10)
        report("composer outside click dismisses", page.locator(".composer-menu").count() == 0, f"menus={page.locator('.composer-menu').count()}")

        page.click("button.model-picker-toggle")
        page.wait_for_selector(".model-picker-panel")
        picker_row = page.locator(".model-picker-panel .picker-adapter-row")
        report("picker shows enabled adapter checked", picker_row.locator("input[type=checkbox]").is_checked(), "checked")
        picker_scale = picker_row.locator("input.adapter-scale")
        replace_typed(picker_scale, "1")
        picker_scale.blur()
        picker_scale = picker_row.locator("input.adapter-scale")
        picker_scale.click(click_count=3)
        intermediates = []
        for ch in ["0", ".", "3", "3"]:
            picker_scale.type(ch, delay=30)
            intermediates.append(picker_scale.input_value())
        picker_typed = picker_scale.input_value()
        report(
            "picker types 0.33",
            picker_typed == "0.33",
            f"intermediates={intermediates!r} typed={picker_typed!r}",
        )
        picker_scale.press("Enter")
        picker_enter = picker_scale.input_value()
        report("picker Enter keeps 0.33", picker_enter in {"0.33", "0.330"}, f"value={picker_enter!r}")
        replace_typed(picker_scale, "0")
        picker_scale.blur()
        picker_zero = picker_scale.input_value()
        report("picker blur commits zero", picker_zero in {"0", "0.0"}, f"value={picker_zero!r}")
        picker_row.locator("input[type=checkbox]").click()
        picker_checked_after = picker_row.locator("input[type=checkbox]").is_checked()
        picker_scale_count = picker_row.locator("input.adapter-scale").count()
        report("picker disable unchecks and hides scale", (not picker_checked_after) and picker_scale_count == 0, f"checked={picker_checked_after} scale_inputs={picker_scale_count}")
        picker_row.locator("input[type=checkbox]").click()
        picker_restored = picker_row.locator("input.adapter-scale").input_value()
        report("picker re-enable restores one scale", picker_restored in {"0", "0.0"}, f"value={picker_restored!r}")
        picker_name = accessible_name(picker_row.locator("input.adapter-scale"))
        report("picker scale has accessible name", bool(str(picker_name).strip()), f"name={picker_name!r}")
        page.mouse.click(10, 10)
        report("picker outside click dismisses", page.locator(".model-picker-panel").count() == 0, f"panels={page.locator('.model-picker-panel').count()}")

        resident = dict(INFERENCE, loaded=True, model_path=MODEL["path"], model_file_changed=False)
        page.route("**/api/inference/status", lambda route: route.fulfill(json=resident))
        with page.expect_response("**/api/inference/status"):
            page.click("button.model-picker-toggle")
        load_button = page.locator("button.model-picker-toggle + button.primary")
        load_button.wait_for(state="hidden", timeout=3000)
        resident["runtime_diagnostics"] = {
            "phase": "started", "before_load": {"device": "Test GPU", "free_bytes": 4294967296},
            "codes": [],
        }
        resident.update(loaded=False, requested_model_path=MODEL["path"], model_path="/resolved/blob")
        with page.expect_response("**/api/inference/status", timeout=6000):
            pass
        page.locator(".send-btn").wait_for()
        report("transient health loss keeps the indexed alias resident",
               not load_button.count() and "resident model:" in page.locator('[aria-label="Memory advisory"]').inner_text(),
               "unhealthy process, no exit diagnostic")
        resident["model_file_changed"] = True
        load_button.wait_for(state="visible", timeout=6000)
        report("picker offers reload after same-path replacement", load_button.is_enabled(), "external edit")
        health = page.locator(".runtime-health")
        health.wait_for(timeout=3000)
        report("runtime shows the pre-load sample", "4.00 GiB" in health.inner_text(), health.inner_text())
        report("changed model suppresses template claims", "Rescan" in template.inner_text(), template.inner_text())
        resident.update(loaded=True, model_file_changed=False)
        load_button.wait_for(state="hidden", timeout=6000)
        report("reloading a replaced file cannot revive cached template metadata",
               "Rescan" in template.inner_text(), template.inner_text())
        resident["loaded"] = False
        resident["runtime_diagnostics"]["codes"] = ["unexpected_exit"]
        page.get_by_text("Server stopped", exact=True).wait_for(timeout=6000)
        report("unexpected exit offers recovery", "stopped unexpectedly" in health.inner_text(), health.inner_text())
        transcript = page.locator(".chat-messages")
        export_button = page.get_by_role("button", name="Export", exact=True)
        composer_input = page.locator(".composer textarea")
        send_button = page.locator(".send-btn")
        rerun_button = page.locator(".message-action").filter(has_text="Rerun")
        report("stopped model keeps saved transcript and export accessible",
               transcript.get_by_text("ORIGINAL-ANSWER").is_visible() and export_button.is_enabled(),
               f"transcript={transcript.inner_text()!r} export={export_button.is_enabled()}")
        report("stopped model disables generation actions",
               composer_input.is_disabled() and send_button.is_disabled() and rerun_button.is_disabled(),
               f"input={composer_input.is_disabled()} send={send_button.is_disabled()}"
               f" rerun={rerun_button.is_disabled()}")
        resident["model_path"] = None
        resident["runtime_diagnostics"].update(phase="unloaded", codes=["gpu_compilation", "forced_kill"],
                                               after_unload={"device": "Test GPU", "free_bytes": 0})
        # Losing the resident model keeps the saved transcript and disables generation.
        if not page.locator(".model-picker-panel").count():
            page.click("button.model-picker-toggle")
        page.get_by_text("GPU compilation failed", exact=False).wait_for(timeout=8000)
        report("unload retains both samples and actionable warnings",
               all(x in health.inner_text() for x in ("4.00 GiB", "0 B", "forced stop", "GPU driver")),
               health.inner_text())
        resident["runtime_diagnostics"] = {"phase": "failed", "codes": []}
        health.get_by_text("Load failed.", exact=False).wait_for(timeout=6000)
        report("failed load offers guidance without stale samples",
               "model path" in health.inner_text() and "After unload" not in health.inner_text(),
               health.inner_text())
        page.unroute("**/api/inference/status")
        with page.expect_response("**/api/inference/status", timeout=6000):
            pass
        page.mouse.click(10, 10)

        loads_after = api("/__harness/state")["load_calls"]
        report("adapter edits never auto-load", len(loads_after) == len(loads_before), f"before={len(loads_before)} after={len(loads_after)}")

        page.click("button.gear-btn")
        page.wait_for_selector(".settings-panel")
        slider_names = page.locator(".settings-panel input[type=range]").evaluate_all(
            """els => els.map(el => el.getAttribute('aria-label')
                || el.getAttribute('aria-labelledby')
                || (el.labels && el.labels[0] && el.labels[0].textContent)
                || '')"""
        )
        report("settings sliders have accessible names", all(str(name).strip() for name in slider_names) and len(slider_names) == 2, f"names={slider_names!r}")
        in_settings = page.evaluate("() => !!(document.activeElement && document.activeElement.closest('.settings-panel'))")
        report("opening settings moves keyboard focus into the dialog", in_settings, f"in_settings={in_settings}")
        page.keyboard.press("Tab")
        tab_in_settings = page.evaluate("() => !!(document.activeElement && document.activeElement.closest('.settings-panel'))")
        report("tab keeps focus inside settings", tab_in_settings, f"in_settings={tab_in_settings}")
        page.select_option("#advisory-cache-k", "q5_1")
        page.select_option("#advisory-cache-v", "q4_1")
        hf = page.get_by_role("checkbox", name="Enable Hugging Face Hub access", exact=False)
        hf.check()
        report("draft opt-in cannot search before save",
               page.locator(".settings-panel .hf-search input:enabled").count() == 0, "unsaved consent")
        hf.uncheck()
        page.fill("#advisory-overhead", "12")
        api("/__harness/config", {"settings_fail": True})
        page.click("button:has-text('Save Settings')")
        page.wait_for_selector(".settings-panel .error")
        kept = page.input_value("#advisory-overhead")
        err = page.locator(".settings-panel .error").inner_text()
        report("failed save keeps draft and shows error", kept == "12" and "fail" in err.lower(), f"draft={kept!r} err={err!r}")
        api("/__harness/config", {"settings_fail": False})
        # A different client changes an untouched switch while this draft is open.
        api("/api/settings", {"vllm_opt_in": True, "hf_opt_in": True})
        save = page.get_by_role("button", name="Save Settings")
        vllm = page.get_by_role("checkbox", name="Enable optional vLLM HTTP backend", exact=False)
        with page.expect_response(lambda r: r.url.endswith("/api/settings") and r.request.method == "POST") as retry:
            save.click()
        page.wait_for_selector("#advisory-cache-k:not([disabled])")
        saved = api("/api/settings")
        sent = retry.value.request
        report("retry retains a switch explicitly toggled back and omits untouched switches",
               not saved["hf_opt_in"] and not hf.is_checked()
               and set(sent.post_data_json) == {"hf_opt_in", "memory_estimate_cache_type_k",
                                                "memory_estimate_cache_type_v", "memory_estimate_runtime_overhead_bytes"}
               and set(sent.headers.get("x-settings-fields", "").split(",")) == set(sent.post_data_json),
               str(sent.post_data_json))
        report("retry saves both cache formats and preserves external changes",
               saved["memory_estimate_cache_type_k"] == "q5_1"
               and saved["memory_estimate_cache_type_v"] == "q4_1"
               and saved["vllm_opt_in"] and vllm.is_checked(), str(saved))
        vllm.uncheck()
        with page.expect_response(lambda r: r.url.endswith("/api/settings") and r.request.method == "POST") as second_save:
            save.click()
        page.wait_for_selector("#advisory-cache-k:not([disabled])")
        report("successful retry clears previous edits",
               second_save.value.request.post_data_json == {"vllm_opt_in": False}
               and not api("/api/settings")["vllm_opt_in"], str(second_save.value.request.post_data_json))

        page.locator(".settings-panel").focus()
        page.keyboard.press("Shift+Tab")
        shift_in_settings = page.evaluate("() => !!(document.activeElement && document.activeElement.closest('.settings-panel'))")
        report("shift+tab from focused settings dialog keeps focus inside", shift_in_settings, f"in_settings={shift_in_settings}")
        page.locator(".settings-backdrop").click(position={"x": 5, "y": 5}, force=True)
        backdrop_open = page.locator(".settings-panel").count() == 1
        report("settings backdrop keeps the dialog open", backdrop_open, f"open={backdrop_open}")
        page.locator(".add-root button:has-text('Browse')").click()
        page.wait_for_selector(".directory-browser")
        in_browser = page.evaluate("() => !!(document.activeElement && document.activeElement.closest('.directory-browser'))")
        report("nested scan-root browser receives focus", in_browser, f"in_browser={in_browser}")
        page.locator(".directory-browser").focus()
        page.keyboard.press("Shift+Tab")
        shift_in_browser = page.evaluate("() => !!(document.activeElement && document.activeElement.closest('.directory-browser'))")
        report("shift+tab from focused browser dialog keeps focus inside", shift_in_browser, f"in_browser={shift_in_browser}")
        page.keyboard.press("Escape")
        report("nested escape restores Browse focus", page.locator(".add-root button:has-text('Browse')").evaluate("el => document.activeElement === el"), "Browse focus")
        report("escape closes only the nested browser", page.locator(".directory-browser").count() == 0 and page.locator(".settings-panel").count() == 1, f"browser={page.locator('.directory-browser').count()} settings={page.locator('.settings-panel').count()}")
        page.keyboard.press("Escape")
        report("escape closes settings after nested browser is dismissed", page.locator(".settings-panel").count() == 0, f"settings={page.locator('.settings-panel').count()}")
        report("closing settings restores opener focus", page.locator("button.gear-btn").evaluate("el => document.activeElement === el"), "Settings opener")

        api("/__harness/config", {"settings_delay_s": 1.2})
        page.click("button.gear-btn")
        page.wait_for_selector(".settings-panel")
        disabled_during_load = page.locator("#advisory-reserve").is_disabled()
        page.wait_for_selector("#advisory-reserve:not([disabled])", timeout=5000)
        page.fill("#advisory-reserve", "7")
        report("slow settings load disables inputs until the response arrives", disabled_during_load and page.input_value("#advisory-reserve") == "7", f"disabled_during_load={disabled_during_load}")
        api("/__harness/config", {"settings_delay_s": 0})
        page.keyboard.press("Escape")

        page.set_viewport_size({"width": 390, "height": 720})
        report("memory monitor fits narrow viewport", monitor.evaluate(
            "el => el.getBoundingClientRect().right <= 391 && el.scrollWidth <= el.clientWidth + 1"
        ), str(monitor.bounding_box()))
        page.click("button.model-picker-toggle")
        page.wait_for_selector(".model-picker-panel")
        box = page.locator(".model-picker-panel").bounding_box()
        fits = bool(box) and box["x"] >= 0 and box["x"] + box["width"] <= 391
        report("narrow viewport keeps picker in view", fits, f"box={box}")
        page.keyboard.press("Escape")
        page.click("button.gear-btn")
        page.wait_for_selector(".settings-panel")
        sbox = page.locator(".settings-panel").bounding_box()
        report("narrow viewport keeps settings usable", bool(sbox) and sbox["width"] <= 390, f"box={sbox}")
        page.keyboard.press("Escape")
        page.set_viewport_size({"width": 1280, "height": 800})

        api("/__harness/config", {"reset_chat": True, "reset_streams": True, "stream_hold": True})
        page.locator(".recent-item").first.click()
        page.wait_for_selector("text=ORIGINAL-ANSWER")
        page.click("button:has-text('Rerun')")
        deadline = time.time() + 10
        while time.time() < deadline:
            if api("/__harness/state")["streams_started"] >= 1:
                break
            time.sleep(0.05)
        harness_mid = api("/__harness/state")
        live = page.locator(".thinking-block.live").count()
        thinking = page.locator("text=Thinking…").count()
        original_visible = page.locator("text=ORIGINAL-ANSWER").count()
        report(
            "held rerun keeps original visible until the stream completes",
            harness_mid["streams_started"] == 1 and harness_mid["last_stream_had_rerun"] and harness_mid["streams_finished"] == 0
            and live == 0
            and thinking == 0
            and original_visible == 1,
            f"harness={harness_mid} live={live} thinking={thinking} original_visible={original_visible}",
        )
        api("/__harness/config", {"release_stream": True, "stream_hold": False})
        page.wait_for_selector("text=SAVED-REPLACEMENT", timeout=8000)
        harness = api("/__harness/state")
        report(
            "rerun stream terminates and refreshes committed transcript",
            page.locator("text=ORIGINAL-ANSWER").count() == 0
            and harness["streams_finished"] == 1
            and harness["last_stream_had_rerun"],
            f"harness={harness}",
        )

        metrics = page.locator(".inference-metrics")
        metrics.wait_for(timeout=4000)
        text = metrics.inner_text()
        report("chat shows answer latency, compiled budget and last-call provider speeds",
               all(part in text for part in ("First answer", "320", "3,072", "30 tok/s", "640 tok/s")),
               text)

        page.route("**/api/serving-profiles", lambda route: route.fulfill(json=[{
            "id": 42, "name": "Unavailable profile", "backend": "llama_server",
            "base_model": MODEL["path"], "port": 18081,
        }]))

        def fail_profile(route):
            page.route("**/api/inference/status", lambda request: request.fulfill(json={
                **INFERENCE, "loaded": False, "model_path": None,
                "runtime_diagnostics": {"phase": "failed", "codes": ["gpu_compilation"]},
            }), times=1)
            route.fulfill(status=409, json={"detail": "Synthetic profile error"})

        page.route("**/api/serving-profiles/42/apply", fail_profile, times=1)
        page.locator(".nav-item").filter(has_text="Profiles").click()
        page.locator(".profile-card").filter(has_text="Unavailable profile").get_by_text("Apply", exact=True).click()
        page.locator(".runtime-health").get_by_text("GPU compilation failed", exact=False).wait_for(timeout=4000)
        report("failed serving profile updates diagnostics", True, "GPU compilation failure")

        hub_requests = []
        page.on("request", lambda req: hub_requests.append(req.url) if "/api/hub/" in req.url else None)
        page.locator(".nav-item").filter(has_text="Model hub").click()
        hub = page.locator(".model-hub")
        opt_in = hub.get_by_role("button", name="Enable Hugging Face access")
        if opt_in.is_visible():
            opt_in.click()
            opt_in.wait_for(state="hidden", timeout=3000)
        search = hub.get_by_placeholder("Search models")
        submit = hub.get_by_role("button", name="Search", exact=True)
        held_search = []
        page.route("**/api/hub/search?*", held_search.append, times=1)
        search.fill("old")
        report("typing alone does not search", not any("/hub/search?" in url for url in hub_requests), "local edit")
        with page.expect_request("**/api/hub/search?*"):
            submit.click()
        search.fill("new")
        report("editing the search releases the previous request", submit.is_enabled(), "new query")
        held_search[0].fulfill(json={"models": [{"id": "old/stale"}]})
        page.wait_for_timeout(150)
        report("late matches stay out of the edited search",
               not hub.get_by_text("old/stale").count(), "old/stale")
        page.route("**/api/hub/search?*", lambda route: route.fulfill(
            status=429, json={"detail": "Search limit reached"}), times=1)
        search.press("Enter")
        hub.get_by_text("Search limit reached").wait_for(timeout=3000)
        report("search error preserves query and allows retry",
               search.input_value() == "new" and submit.is_enabled(), "429")
        page.route("**/api/hub/search?*", lambda route: route.fulfill(json={"models": []}), times=1)
        submit.click()
        hub.get_by_text("No matching models found.").wait_for(timeout=3000)
        report("empty result replaces the previous error", not hub.get_by_text("Search limit reached").count(), "empty")
        page.route("**/api/hub/search?*", lambda route: route.fulfill(
            json={"models": [{"id": "org/test"}]}), times=1)
        search.fill("test")
        submit.click()
        hub.get_by_role("button", name="org/test", exact=True).click()
        refresh_space = hub.get_by_role("button", name="Refresh space")
        refresh_space.wait_for(timeout=3000)
        hub.locator(".variant-row").nth(2).wait_for(timeout=3000)

        def download_button(size):
            return hub.locator(".variant-row").filter(has_text=f"test-{size}.gguf").get_by_role("button")

        report("Hub distinguishes exact fit, shortage and missing size",
               download_button(1).is_enabled() and download_button(2).is_disabled()
               and download_button(0).is_enabled(), hub.inner_text()[:500])
        page.set_viewport_size({"width": 390, "height": 720})
        report("Hub disk guidance fits narrow rows", hub.locator(".variant-row").evaluate_all(
            "rows => rows.every(row => row.scrollWidth <= row.clientWidth + 1)"), "390px viewport")
        page.set_viewport_size({"width": 1280, "height": 800})
        for free, blocked, label in [(0, True, "0 B"), (None, False, "unknown"),
                                     (3 * 2**30, False, "3.00 GiB")]:
            api("/__harness/config", {"disk_free": free})
            with page.expect_response("**/api/hub/repo/org/test/variants") as response:
                refresh_space.click()
            response.value.finished()
            hub.locator(".hub-space-available").filter(has_text=label).wait_for(timeout=3000)
            page.wait_for_function("""blocked => {
                const buttons = [...document.querySelectorAll('.variant-row button')];
                return buttons.length === 3 && buttons.slice(0, 2).every(b => b.disabled === blocked)
                    && !buttons[2].disabled;
            }""", arg=blocked, timeout=3000)
            report(f"Hub refresh with {free} free bytes", download_button(2).is_disabled() == blocked,
                   hub.inner_text()[:450])
        for available, expected in [(2**30, "shortage"), (None, "unknown")]:
            api("/__harness/config", {"disk_free": 3 * 2**30,
                                     "hub_space": {"managed_available_bytes": available}})
            refresh_space.click()
            row = hub.locator(".variant-row").filter(has_text="test-2.gguf")
            hub.locator(f'.variant-row[data-space="{expected}"]').filter(
                has_text="test-2.gguf").wait_for(timeout=3000)
            hub.locator(".hub-space-available").filter(
                has_text="unknown" if available is None else "1.00 GiB").wait_for(timeout=3000)
            report(f"reservation-aware download eligibility with {available} available",
                   download_button(1).is_enabled() and download_button(2).is_disabled() == (available is not None),
                   row.inner_text()[:120])

        api("/__harness/config", {"disk_free": "error"})
        refresh_space.click()
        hub.get_by_text("Synthetic space refresh failed", exact=False).first.wait_for(timeout=3000)
        report("failed refresh removes previous disk projection",
               "unknown" in hub.locator(".hub-space-available").inner_text()
               and "unknown" in hub.locator(".hub-space-raw").inner_text()
               and not hub.locator(".variant-space.available").count(), "no stale balance")
        report("Hub preview does not download or load",
               all("/download" not in url for url in hub_requests)
               and api("/__harness/state")["load_calls"] == harness["load_calls"], str(hub_requests))

        api("/__harness/config", {"disk_free": 3 * 2**30})
        refresh_space.click()
        hub.locator(".hub-space-available").filter(has_text="3.00 GiB").wait_for(timeout=3000)
        requests = []
        loads = []
        trusted = "ab" * 32

        finished_jobs = {}

        def mock_download(route):
            body = route.request.post_data_json
            requests.append(body)
            job = dict(job_id=str(len(requests)), filename=body["filename"], path="/synthetic/test.gguf",
                       bytes_downloaded=42, total_bytes=42, status="complete")
            if len(requests) == 1:
                job.update(status="error", error=f"SHA-256 mismatch: expected {trusted}, got {'cd' * 32}")
            elif len(requests) == 2:
                job.update(sha256="cd" * 32, checksum_verified=True)
            else:
                job.update(sha256=trusted, checksum_verified="expected_sha256" in body)
            finished_jobs[job["job_id"]] = job
            route.fulfill(json=dict(job_id=job["job_id"], filename=job["filename"],
                                    status="queued", bytes_downloaded=0))

        load_paths = []

        def intercept_load(route):
            load_paths.append(urlparse(route.request.url).path)
            loads.append(route.request.post_data_json)
            page.route("**/api/inference/status", lambda request: request.fulfill(json={
                **INFERENCE, "loaded": False, "model_path": None,
                "runtime_diagnostics": {"phase": "failed", "codes": ["native_crash"]},
            }), times=1)
            route.fulfill(status=503, json={"detail": "Synthetic load intercepted"})

        page.route("**/api/hub/space", lambda route: route.fulfill(
            json={"managed_free_bytes": 3 * 2**30, "managed_available_bytes": 3 * 2**30}))
        page.route("**/api/hub/download", mock_download)
        page.route("**/api/hub/download/verified", mock_download)
        page.route("**/api/hub/download/verified", lambda route: route.fulfill(
            status=404, json={"detail": "Verified endpoint unavailable"}), times=1)
        page.route("**/api/hub/downloads/*", lambda route: route.fulfill(
            json=finished_jobs[route.request.url.rsplit("/", 1)[-1]]))
        page.route("**/api/inference/load", intercept_load)
        page.route("**/api/inference/load/verified", intercept_load)
        field = hub.locator(".variant-row").filter(has_text="test-1.gguf").locator("input")
        auto_load = hub.get_by_role("checkbox", name="Load after download")
        report("Hub defaults to loading after download", auto_load.is_checked(), "default")
        report("load checkbox stays compact", auto_load.bounding_box()["width"] <= 20, "desktop")
        field.fill("bad")
        report("invalid SHA-256 blocks only its own variant",
               download_button(1).is_disabled() and download_button(2).is_enabled(), "invalid digest")
        page.set_viewport_size({"width": 390, "height": 720})
        page.get_by_title("Collapse sidebar", exact=True).click()
        field.fill(trusted.upper())
        download_button(1).click()
        hub.get_by_text("Verified endpoint unavailable", exact=False).wait_for(timeout=3000)
        hub.locator(".hub-space-available").filter(has_text="3.00 GiB").wait_for(timeout=3000)
        report("rejected start restores disk guidance", download_button(1).is_enabled(), "404")
        report("older server never receives unchecked fallback", not requests and not loads
               and not any(url.endswith("/hub/download") for url in hub_requests), "404")
        download_button(1).click()
        job_panel = hub.locator(".download-job")
        job_panel.get_by_text("SHA-256 mismatch", exact=False).wait_for(timeout=3000)
        report("long checksum error fits narrow layout", job_panel.evaluate(
            "el => el.scrollWidth <= el.clientWidth + 1"), "390px viewport")
        report("mismatch never requests a load", not loads and
               requests[0]["expected_sha256"].lower() == trusted, "synthetic mismatch")
        download_button(1).click()
        hub.get_by_text("Automatic loading was blocked", exact=False).wait_for(timeout=3000)
        report("conflicting success response blocks automatic loading",
               not loads and job_panel.locator(".checksum-unverified").count() == 1, "wrong digest")
        download_button(2).click()
        hub.get_by_text("Synthetic load intercepted", exact=False).wait_for(timeout=3000)
        page.locator(".runtime-health").get_by_text("native crash", exact=False).wait_for(timeout=4000)
        report("failed Hub launch updates runtime diagnostics", True, "native crash")
        report("blank variant omits digest and reports unverified result",
               "expected_sha256" not in requests[2] and len(loads) == 1 and job_panel.locator(".checksum-unverified").count() == 1
               and trusted in job_panel.inner_text(), job_panel.inner_text()[:180])
        download_button(1).click()
        hub.get_by_text("Synthetic load intercepted", exact=False).wait_for(timeout=3000)
        report("only blank checksum uses original endpoint",
               sum(url.endswith("/hub/download") for url in hub_requests) == 1
               and sum(url.endswith("/hub/download/verified") for url in hub_requests) == 4, "request paths")
        report("verified load uses job identity without path fallback",
               load_paths == ["/api/inference/load", "/api/inference/load/verified"]
               and loads[0]["model_path"] == "/synthetic/test.gguf"
               and loads[1]["job_id"] == "4" and "model_path" not in loads[1], "verified job 4")
        report("trusted digest survives variant change and matches",
               len(loads) == 2 and job_panel.locator(".checksum-verified").count() == 1 and requests[3]["expected_sha256"].lower() == trusted
               and trusted in job_panel.inner_text(), job_panel.inner_text()[:180])
        page.set_viewport_size({"width": 390, "height": 720})
        report("Hub checksum fits narrow layout", job_panel.evaluate(
            "el => el.scrollWidth <= el.clientWidth + 1"), "390px viewport")

        api("/__harness/config", {"disk_free": 3 * 2**30,
                                 "hub_space": {"managed_available_bytes": 2**30}})
        refresh_space.click()
        hub.locator('.variant-row[data-space="shortage"]').filter(
            has_text="test-2.gguf").wait_for(timeout=3000)
        first_row = hub.locator(".variant-row").filter(has_text="test-1.gguf")
        report("startup shortage still permits a verified download",
               download_button(1).is_enabled()
               and "1.00 GiB short" in first_row.locator(".variant-startup-value").inner_text()
               and "2.00 GiB" in first_row.locator(".variant-startup-detail").inner_text(),
               first_row.inner_text()[:300])
        report("narrow startup projection fits", first_row.evaluate(
            "el => el.scrollWidth <= el.clientWidth + 1"), "390px viewport")
        auto_load.uncheck()
        before_loads = list(load_paths)
        with page.expect_response("**/api/models", timeout=5000):
            download_button(1).click()
        job_panel.locator(".checksum-verified").wait_for(timeout=3000)
        auto_load.check()
        refresh_space.click()
        hub.locator('.variant-row[data-space="shortage"]').filter(
            has_text="test-2.gguf").wait_for(timeout=3000)
        report("download only refreshes inventory and never loads retroactively",
               len(requests) == 5 and requests[-1]["expected_sha256"].lower() == trusted
               and load_paths == before_loads and hub.is_visible(), str(load_paths))

        auto_load.uncheck()
        held_start = []
        page.route("**/api/hub/download/verified", held_start.append, times=1)
        with page.expect_request("**/api/hub/download/verified"):
            download_button(1).click()
        auto_load.check()
        with page.expect_response("**/api/models", timeout=5000):
            mock_download(held_start[0])
        job_panel.locator(".checksum-verified").wait_for(timeout=3000)
        report("pending start retains download-only choice",
               len(requests) == 6 and load_paths == before_loads and hub.is_visible(), str(load_paths))
        page.route("**/api/hub/download/verified", lambda route: route.fulfill(json={
            "status": "complete", "sha256": trusted, "checksum_verified": True,
            "job_id": "unindexed", "filename": "test-1.gguf", "indexed": False,
        }), times=1)
        with page.expect_response("**/api/models"):
            download_button(1).click()
        job_panel.get_by_text("File saved but missing", exact=False).wait_for(timeout=3000)
        report("unindexed download offers recovery and skips load", load_paths == before_loads, "saved")
        page.route("**/api/hub/download/verified", lambda route: route.fulfill(json={
            "status": "running", "job_id": "cancel-me", "filename": "test-1.gguf",
        }), times=1)
        page.route("**/api/hub/downloads/cancel-me", lambda route: route.fulfill(json={
            "status": "running", "job_id": "cancel-me", "filename": "test-1.gguf",
        }))
        page.route("**/api/hub/downloads/cancel-me/cancel", lambda route: route.fulfill(json={
            "status": "cancelled", "job_id": "cancel-me", "filename": "test-1.gguf",
        }))
        download_button(1).click()
        cancel = job_panel.get_by_role("button", name="Cancel")
        cancel.wait_for(timeout=3000)
        held_refresh = []
        page.route("**/api/hub/repo/org/test/variants", held_refresh.append, times=1)
        with page.expect_request("**/api/hub/repo/org/test/variants"):
            refresh_space.click()
        with page.expect_response("**/api/hub/space"):
            cancel.click()
        held_refresh[0].fulfill(json={"repo_id": "org/test", "managed_free_bytes": 0,
            "managed_available_bytes": 0, "variants": [{"filename":"test-1.gguf", "size_bytes": 2**30}]})
        hub.locator(".hub-space-available").filter(has_text="3.00 GiB").wait_for(timeout=3000)
        report("late refresh cannot restore cancelled reservation",
               download_button(1).is_enabled() and load_paths == before_loads, "cancelled")

        # Hold a real browser request past two polling intervals.
        held = []
        def start_running(job_id):
            running = dict(status="running", job_id=job_id, filename="test-1.gguf",
                           bytes_downloaded=1, total_bytes=42)
            page.route("**/api/hub/download/verified", lambda route: route.fulfill(json=running), times=1)
            return running

        starts = sum(url.endswith("/hub/download/verified") for url in hub_requests)
        start_running("lost-job")
        page.route("**/api/hub/downloads/lost-job", held.append)
        with page.expect_request("**/api/hub/downloads/lost-job"):
            download_button(1).click()
        page.wait_for_timeout(1150)
        report("slow status requests do not overlap", len(held) == 1, f"requests={len(held)}")
        for route in held[:]:
            route.fulfill(status=404, json={"detail": "Download job not found"})
        page.wait_for_timeout(650)
        report("missing job releases controls without restarting or loading",
               "Status: unavailable" in job_panel.inner_text() and download_button(1).is_enabled()
               and len(held) == 1 and load_paths == before_loads
               and sum(url.endswith("/hub/download/verified") for url in hub_requests) == starts + 1,
               job_panel.inner_text()[:150])

        running = start_running("retry-job")
        page.route("**/api/hub/downloads/retry-job", lambda route: route.fulfill(
            json={**running, "status": "cancelled"}))
        page.route("**/api/hub/downloads/retry-job", lambda route: route.fulfill(
            status=503, json={"detail": "Temporary failure"}), times=1)
        download_button(1).click()
        job_panel.get_by_text("Retrying", exact=False).wait_for(timeout=3000)
        report("transient status failure keeps transfer reserved",
               download_button(1).is_disabled() and cancel.is_enabled(), "retry pending")
        job_panel.get_by_text("Status: cancelled").wait_for(timeout=5000)
        report("recovered status clears retry notice without loading",
               "Retrying" not in job_panel.inner_text() and download_button(1).is_enabled()
               and load_paths == before_loads, job_panel.inner_text()[:150])

        running = start_running("gone-at-cancel")
        page.route("**/api/hub/downloads/gone-at-cancel", lambda route: route.fulfill(json=running))
        page.route("**/api/hub/downloads/gone-at-cancel/cancel", lambda route: route.fulfill(
            status=404, json={"detail": "Download job not found"}))
        download_button(1).click()
        cancel.click()
        job_panel.get_by_text("Download status unavailable", exact=False).wait_for(timeout=3000)
        report("missing job during cancellation releases controls",
               download_button(1).is_enabled() and load_paths == before_loads, "no automatic load")

        start_running("denied")
        page.route("**/api/hub/downloads/denied", lambda route: route.fulfill(
            status=403, json={"detail": "Forbidden"}))
        with page.expect_response("**/api/hub/downloads/denied"):
            download_button(1).click()
        job_panel.get_by_text("HTTP 403", exact=False).wait_for(timeout=3000)
        report("permanent status failure releases controls without claiming transfer failure",
               "Status: unavailable" in job_panel.inner_text() and not cancel.count()
               and download_button(1).is_enabled() and load_paths == before_loads, job_panel.inner_text()[:150])

        page.route("**/api/hub/search?*", lambda route: route.fulfill(
            json={"models": [{"id": "org/remote-result"}]}))
        page.set_viewport_size({"width": 1280, "height": 800})
        page.get_by_title("Toggle sidebar", exact=True).click()
        page.set_default_timeout(5000)
        page.click("button.gear-btn")
        panel = page.locator(".settings-panel")
        remote = panel.get_by_label("Search Hugging Face models")
        pending_search = []
        page.route("**/api/hub/search?*", pending_search.append, times=1)
        remote.fill("remote")
        with page.expect_request("**/api/hub/search?*"):
            remote.press("Enter")
        hf.uncheck()
        pending_search[0].fulfill(json={"models": [{"id": "org/remote-result"}]})
        hf.check()
        report("turning access off discards a pending settings search",
               remote.input_value() == "" and not panel.get_by_text("org/remote-result").count(), "settings")
        page.keyboard.press("Escape")
        page.locator(".recent-item").first.click()
        page.click("button.model-picker-toggle")
        picker = page.locator(".model-picker-panel")
        local = picker.get_by_placeholder("Search local models")
        local.fill("tiny")
        remote = picker.get_by_label("Search Hugging Face models")
        remote.fill("remote")
        remote.press("Enter")
        picker.get_by_text("org/remote-result").wait_for(timeout=3000)
        page.keyboard.press("Escape")
        page.click("button.model-picker-toggle")
        report("picker closes remote search independently of local filter",
               local.input_value() == "tiny" and remote.input_value() == ""
               and not picker.get_by_text("org/remote-result").count(), "picker")

        page.route("**/api/hub/repo/org/remote-result/variants", lambda route: route.fulfill(
            status=502, json={"detail": "Variant lookup failed"}))
        remote.fill("remote")
        remote.press("Enter")
        picker.get_by_text("org/remote-result").click()
        hub.wait_for(state="visible")
        opened = hub.get_by_text("Variants for org/remote-result").count() == 1
        report("picker selection opens the chosen Hub repository", opened, "org/remote-result")
        if opened:
            hub.get_by_text("Variant lookup failed", exact=False).wait_for()
        # Hold an older settings refresh and a committed File Tools response.
        page.click("button.gear-btn")
        panel.get_by_label("Search Hugging Face models").wait_for()
        old_reads = []
        page.route("**/api/settings", old_reads.append, times=1)
        with page.expect_request("**/api/settings"):
            page.keyboard.press("Escape")
        old_writes = []
        page.route("**/api/settings", old_writes.append, times=1)
        with page.expect_request("**/api/settings"):
            page.locator(".sidebar-tools-toggle").click()
        old_snapshot = old_writes[0].fetch()
        assert old_snapshot.json()["hf_opt_in"] is True
        pending_search = []
        page.route("**/api/hub/search?*", pending_search.append, times=1)
        search.fill("late")
        with page.expect_request("**/api/hub/search?*"):
            search.press("Enter")
        report("new Hub search clears previous variant error",
               not hub.get_by_text("Variant lookup failed", exact=False).count(), "new search")
        page.click("button.gear-btn")
        panel.get_by_label("Search Hugging Face models").wait_for()
        assert hf.is_checked()
        hf.uncheck()
        with page.expect_response(lambda r: r.url.endswith("/api/settings") and r.request.method == "POST") as revoked:
            save.click()
        assert revoked.value.request.post_data_json == {"hf_opt_in": False}
        assert revoked.value.json()["hf_opt_in"] is False
        pending_search[0].fulfill(json={"models": [{"id": "org/stale-result"}]})
        opt_in.wait_for(state="attached")
        report("saved opt-out hides Hub matches before settings refresh",
               not search.count() and not hub.get_by_text("org/stale-result").count(), "revoked")

        with page.expect_response("**/api/settings"):
            page.keyboard.press("Escape")
        with page.expect_response("**/api/settings"):
            old_reads[0].fulfill(status=503, json={"detail": "Superseded settings failure"})
        with page.expect_response("**/api/settings"):
            old_writes[0].fulfill(response=old_snapshot)
        page.wait_for_timeout(250)
        report("late settings failure stays hidden after newer save",
               not page.get_by_text("Superseded settings failure", exact=False).count(), "stale GET")
        report("late File Tools response cannot restore revoked Hub consent",
               opt_in.is_visible() and not search.count(), "stale POST")

        toggle = page.locator(".sidebar-tools-toggle")
        assert "On" in toggle.inner_text()
        pending_health = []
        page.route("**/api/health", pending_health.append, times=1)
        page.route("**/api/settings", lambda route: route.fulfill(status=503, json={"detail": "Read unavailable"})
                   if route.request.method == "GET" else route.continue_(), times=2)
        with page.expect_request("**/api/health"):
            toggle.click()
        report("successful File Tools write survives a failed settings read",
               "Off" in toggle.inner_text() and not api("/api/settings")["file_tools_enabled"], toggle.inner_text())
        with page.expect_response("**/api/health"):
            toggle.click()
        with page.expect_response("**/api/health"):
            pending_health[0].fulfill(status=503, json={"detail": "Obsolete health failure"})
        page.wait_for_timeout(150)
        report("newer toggle wins over stale health errors",
               "On" in toggle.inner_text() and api("/api/settings")["file_tools_enabled"]
               and not page.get_by_text("Obsolete health failure", exact=False).count(), toggle.inner_text())

        page.close()
        library = browser.new_page(viewport={"width": 1280, "height": 800})
        calculations = []
        digest = "ab" * 32
        items = [
            dict(MODEL, inventory_status="present", current_size_bytes=2**20,
                 sha256=None, duplicate_count=0),
            dict(MODEL, name="copy.gguf", path="/archive/copy.gguf", inventory_status="present",
                 current_size_bytes=2**20, sha256=digest, duplicate_count=0),
            dict(MODEL, name="missing.gguf", path="/archive/missing.gguf", exists=False,
                 inventory_status="missing", current_size_bytes=None),
            dict(MODEL, name="changed.safetensors", path="/archive/changed.safetensors",
                 format="safetensors", inventory_status="changed", current_size_bytes=3 * 2**20),
        ]

        def calculate(route):
            calculations.append(route.request.post_data_json)
            items[0].update(sha256=digest, duplicate_count=1)
            items[1].update(duplicate_count=1)
            route.fulfill(json={"sha256": digest, "path": MODEL["path"], "algorithm": "sha256"})

        library.route("**/api/models", lambda route: route.fulfill(json=items))
        library.route("**/api/models/verify", calculate)
        library.goto(app_url, wait_until="networkidle")
        library.locator(".nav-item").filter(has_text="Models").click()
        listing = library.locator(".model-list")
        listing.wait_for(timeout=3000)
        report("library listing does not hash automatically", not calculations, str(calculations))
        cards = listing.locator(".model-card")
        tiny = cards.filter(has_text="tiny.gguf")
        search = listing.locator("#model-library-search")
        library.set_viewport_size({"width": 1000, "height": 800})
        library.evaluate("""document.querySelector('[style*="--sidebar-width"]').style.setProperty(
            '--sidebar-width', '460px')""")
        controls = listing.locator(".model-controls")
        report("filters fit beside expanded sidebar", controls.evaluate(
            "el => el.scrollWidth <= el.clientWidth + 1"), str(controls.bounding_box()))
        library.set_viewport_size({"width": 1280, "height": 800})
        search.fill("archive q4")
        report("library search combines path and quantization", cards.count() == 3, str(cards.count()))
        search.fill("")
        status = listing.locator("#model-status-filter")
        status.select_option("missing")
        report("missing path cannot be selected or hashed", cards.count() == 1
               and cards.locator(".model-select-button").is_disabled()
               and cards.get_by_role("button", name="Calculate SHA-256").is_disabled(), cards.inner_text()[:120])
        status.select_option("all")
        listing.locator("#model-format-filter").select_option("safetensors")
        report("format filter isolates changed file", cards.count() == 1
               and cards.locator(".model-select-button").is_disabled(), cards.inner_text()[:100])
        listing.locator("#model-format-filter").select_option("all")
        expected = tiny.locator("input")
        expected.fill("0" * 64)
        tiny.get_by_role("button", name="Calculate SHA-256").click()
        tiny.locator(".model-digest-comparison.mismatch").wait_for(timeout=3000)
        expected.fill(digest.upper())
        tiny.locator(".model-digest-comparison.match").wait_for(timeout=3000)
        report("digest comparison stays local and recognizes identical paths",
               calculations == [{"path": MODEL["path"]}]
               and tiny.locator(".model-duplicate-badge").inner_text().endswith("1"),
               str(calculations))
        library.set_viewport_size({"width": 390, "height": 720})
        heading = listing.locator(".model-list-heading")
        report("mobile heading shrinks to content", heading.evaluate(
            "el => getComputedStyle(el).flexBasis === 'auto'"), str(heading.bounding_box()))
        report("checksum card fits narrow layout", tiny.evaluate(
            "el => el.scrollWidth <= el.clientWidth + 1 && el.getBoundingClientRect().right <= 391"),
            str(tiny.bounding_box()))
        library.set_viewport_size({"width": 1280, "height": 800})
        library.route("**/api/models", lambda route: route.fulfill(
            status=503, json={"detail": "Recheck unavailable"}), times=1)
        library.route("**/api/models/verify", lambda route: route.fulfill(
            status=400, json={"detail": "Read failed"}), times=1)
        tiny.get_by_role("button", name="Calculate SHA-256").click()
        listing.get_by_text("Read failed", exact=False).wait_for(timeout=3000)
        report("failed calculation leaves inventory visible",
               listing.locator(".model-digest-value").count() == 2, "previous inventory")
        held = []
        library.route("**/api/models/verify", held.append, times=1)
        with library.expect_request("**/api/models/verify"):
            tiny.get_by_role("button", name="Calculate SHA-256").click()
        listing.locator(".model-duplicate-badge").first.wait_for(state="hidden", timeout=3000)
        report("hashing hides all duplicate badges", bool(held), "pending verification")
        held[0].fulfill(status=409, json={"detail": "File changed during verification"})
        listing.get_by_text("File changed during verification", exact=False).wait_for(timeout=3000)
        report("conflict hides stale match and duplicate counts",
               not tiny.locator(".model-digest-comparison.match, .model-digest-value").count()
               and not listing.locator(".model-duplicate-badge").count()
               and listing.locator(".model-digest-value").count() == 1, "409")
        digest = "cd" * 32
        tiny.get_by_role("button", name="Calculate SHA-256").click()
        listing.get_by_text("Recheck unavailable", exact=False).wait_for(timeout=3000)
        report("failed reload preserves unrelated digest",
               cards.filter(has_text="copy.gguf").locator(".model-digest-value").count() == 1, "copy.gguf")
        report("failed post-hash reload suppresses prior match and duplicates",
               not tiny.locator(".model-digest-comparison.match, .model-digest-value, .model-duplicate-badge").count(),
               tiny.inner_text()[:120])
        listing.get_by_role("button", name="Refresh", exact=True).click()
        tiny.locator(".model-digest-comparison.mismatch").wait_for(timeout=3000)
        items[0].update(inventory_status="changed", current_size_bytes=123, sha256=None, duplicate_count=0)
        items[1].update(duplicate_count=0)
        listing.get_by_role("button", name="Refresh", exact=True).click()
        listing.locator('.model-card[data-status="changed"]').filter(has_text="tiny.gguf").wait_for(timeout=3000)
        report("refresh invalidates replaced file digest", not tiny.locator(".model-digest-value").count()
               and not tiny.locator(".model-digest-comparison.match").count(), tiny.inner_text()[:140])
        report("library inspection never loads a model",
               api("/__harness/state")["load_calls"] == harness["load_calls"], str(calculations))
        library.route("**/api/models", lambda route: route.fulfill(
            status=503, json={"detail": "Inventory unavailable"}), times=1)
        listing.get_by_role("button", name="Refresh", exact=True).click()
        listing.get_by_role("alert").wait_for(timeout=3000)
        report("library refresh reports a failed request",
               "Inventory unavailable" in listing.get_by_role("alert").inner_text(),
               listing.get_by_role("alert").inner_text())
        listing.get_by_role("button", name="Refresh", exact=True).click()
        listing.get_by_role("alert").wait_for(state="hidden", timeout=3000)
        browser.close()

    failed = sum(1 for ok in results if not ok)
    print(f"\n{len(results) - failed}/{len(results)} mounted checks passed", flush=True)
    return 1 if failed else 0


def main():
    ensure_playwright_browsers()
    try:
        import playwright  # noqa: F401
    except ImportError as exc:
        raise SystemExit(f"Playwright is required for mounted verification: {exc}") from exc

    global API
    with ThreadingHTTPServer((API_HOST, 0), Handler) as api_server:
        API = f"http://{API_HOST}:{api_server.server_port}"
        # Keep the test proxy separate from any desktop API or Vite dev server.
        with socket.socket() as sock:
            sock.bind((API_HOST, 0))
            port = sock.getsockname()[1]
        app_url = f"http://{API_HOST}:{port}"
        script = """
            import {createServer} from 'vite';
            const server = await createServer({logLevel: 'error', server: {
                host: '127.0.0.1', port: Number(process.argv[1]), strictPort: true,
                proxy: {'/api': {target: process.argv[2], changeOrigin: true}}
            }});
            await server.listen();
        """
        with subprocess.Popen(
            ["node", "--input-type=module", "-e", script, str(port), API], cwd=ROOT
        ) as vite:
            threading.Thread(target=api_server.serve_forever, daemon=True).start()
            try:
                wait_http(app_url, vite)
                return run_checks(app_url)
            finally:
                api_server.shutdown()
                if vite.poll() is None:
                    vite.terminate()
                    try:
                        vite.wait(timeout=5)
                    except subprocess.TimeoutExpired:
                        vite.kill()


if __name__ == "__main__":
    sys.exit(main())
