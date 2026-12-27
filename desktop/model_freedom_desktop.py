#!/usr/bin/env python3
"""
Model Freedom - Desktop Launcher

PySide6/Qt WebEngine launcher embedding the local frontend and managing the backend process.
"""
from __future__ import annotations

import argparse
import fcntl
import atexit
import json
import os
import signal
import socket
import sys
import time
import urllib.error
import urllib.request
import uuid
from pathlib import Path

from PySide6.QtCore import QObject, QProcess, QProcessEnvironment, QSettings, QTimer, QUrl, Qt, Slot
from PySide6.QtGui import QAction, QIcon
from PySide6.QtWebChannel import QWebChannel
from PySide6.QtWebEngineCore import QWebEnginePage, QWebEngineProfile, QWebEngineSettings
from PySide6.QtWebEngineWidgets import QWebEngineView
from PySide6.QtWidgets import (
    QApplication,
    QFileDialog,
    QLabel,
    QMainWindow,
    QMessageBox,
    QPushButton,
    QVBoxLayout,
    QWidget,
)

DEFAULT_PORT = 8765
HEALTH_TIMEOUT_S = 30.0
UNLOAD_TIMEOUT_S = 2.0
BACKEND_GRACEFUL_WAIT_MS = 6000
BACKEND_KILL_WAIT_MS = 1000
OWNED_CHILD_REAP_S = 1.0
INSTANCE_KEY = "model-freedom-single-instance"


def _ensure_backend_on_path() -> None:
    if getattr(sys, "frozen", False) and hasattr(sys, "_MEIPASS"):
        root = Path(sys._MEIPASS)
    else:
        root = Path(__file__).resolve().parent.parent / "backend"
    root_str = str(root)
    if root_str not in sys.path:
        sys.path.insert(0, root_str)


_ensure_backend_on_path()

from app.inference import reap_owned_inference_children  # noqa: E402
from app.resources import frontend_dist as resolve_frontend_dist  # noqa: E402
from app.resources import icon_path as resolve_icon_path  # noqa: E402
from app.resources import OWNED_PID_FILENAME, owned_inference_pid_file  # noqa: E402
from app.resources import normalize_ownership_token  # noqa: E402
from app.resources import ownership_token_from_env  # noqa: E402
from app.resources import user_data_dir  # noqa: E402


def port_is_free(port: int, host: str = "127.0.0.1") -> bool:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        try:
            sock.bind((host, port))
        except OSError:
            return False
    return True


def pick_free_port(preferred: int) -> int:
    if port_is_free(preferred):
        return preferred
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("127.0.0.1", 0))
        return int(sock.getsockname()[1])


def http_json(url: str, method: str = "GET", timeout: float = 1.5) -> tuple[int, dict | None]:
    request = urllib.request.Request(url, method=method, data=b"" if method == "POST" else None)
    try:
        with urllib.request.urlopen(request, timeout=timeout) as response:
            payload = response.read().decode("utf-8")
            data = json.loads(payload) if payload else None
            return int(response.status), data if isinstance(data, dict) else None
    except urllib.error.HTTPError as error:
        return int(error.code), None
    except (urllib.error.URLError, TimeoutError, json.JSONDecodeError, OSError):
        return 0, None


class DesktopBridge(QObject):
    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self._parent = parent

    @Slot(result=str)
    def pickGgufFile(self) -> str:
        path, _selected = QFileDialog.getOpenFileName(
            self._parent,
            "Select base GGUF model",
            str(Path.home()),
            "GGUF models (*.gguf);;All files (*)",
        )
        return path or ""

    @Slot(result=str)
    def pickDirectory(self) -> str:
        path = QFileDialog.getExistingDirectory(
            self._parent,
            "Select folder",
            str(Path.home()),
        )
        return path or ""

    @Slot(result="QVariantList")
    def pickFiles(self) -> list:
        paths, _selected = QFileDialog.getOpenFileNames(
            self._parent,
            "Attach files",
            str(Path.home()),
            "All files (*)",
        )
        return list(paths or [])


class ModelFreedomLauncher(QMainWindow):
    def __init__(
        self,
        backend_port: int = DEFAULT_PORT,
        frontend_dist: Path | None = None,
        smoke_test: bool = False,
        data_dir: Path | None = None,
    ):
        super().__init__()
        self.requested_port = backend_port
        self.backend_port = backend_port
        self.frontend_dist = frontend_dist or resolve_frontend_dist()
        self.smoke_test = smoke_test
        self.data_dir = data_dir or user_data_dir()
        self.ownership_token = normalize_ownership_token(uuid.uuid4().hex)
        self.backend_process: QProcess | None = None
        self.backend_ready = False
        self.frontend_loaded = False
        self._awaiting_spa_load = False
        self._closing = False
        self._cleaned = False
        self._health_deadline = 0.0
        self.devtools_view: QWebEngineView | None = None
        self.settings = QSettings("Model Freedom", "Model Freedom")

        self.setWindowTitle("Model Freedom")
        self.resize(1400, 900)
        self.setMinimumSize(1000, 700)
        self._restore_geometry()

        self.status_banner = QLabel("")
        self.status_banner.setWordWrap(True)
        self.status_banner.hide()
        self.restart_button = QPushButton("Restart backend")
        self.restart_button.clicked.connect(self.restart_backend)
        self.restart_button.hide()

        self.web_view = QWebEngineView()
        profile_root = self.data_dir / "qt-profile"
        profile_root.mkdir(parents=True, exist_ok=True)
        self.profile = QWebEngineProfile("model-freedom", self)
        self.profile.setCachePath(str(profile_root / "cache"))
        self.profile.setPersistentStoragePath(str(profile_root / "storage"))
        self.page = QWebEnginePage(self.profile, self.web_view)
        self.web_view.setPage(self.page)

        self.bridge = DesktopBridge(self)
        self.channel = QWebChannel(self.page)
        self.channel.registerObject("desktop", self.bridge)
        self.page.setWebChannel(self.channel)

        settings = self.web_view.settings()
        settings.setAttribute(QWebEngineSettings.WebAttribute.LocalContentCanAccessRemoteUrls, True)
        settings.setAttribute(QWebEngineSettings.WebAttribute.LocalContentCanAccessFileUrls, True)
        settings.setAttribute(QWebEngineSettings.WebAttribute.JavascriptEnabled, True)
        settings.setAttribute(QWebEngineSettings.WebAttribute.LocalStorageEnabled, True)

        container = QWidget()
        layout = QVBoxLayout(container)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(0)
        layout.addWidget(self.status_banner)
        layout.addWidget(self.restart_button)
        layout.addWidget(self.web_view, 1)
        self.setCentralWidget(container)

        self.create_menu_bar()
        self.web_view.loadFinished.connect(self.on_load_finished)
        self.web_view.setHtml(
            "<html><body style='background:#1a1a2e;color:#eaeaea;font-family:sans-serif;padding:40px'>"
            "<h2>Starting Model Freedom…</h2>"
            "<p>Waiting for the local backend health check.</p>"
            "</body></html>"
        )

        self._select_port()
        self.start_backend()

        self.check_backend_timer = QTimer(self)
        self.check_backend_timer.timeout.connect(self.check_backend_and_load)
        self._health_deadline = time.time() + HEALTH_TIMEOUT_S
        self.check_backend_timer.start(250)

        atexit.register(self.cleanup)

    def _restore_geometry(self) -> None:
        geometry = self.settings.value("geometry")
        state = self.settings.value("windowState")
        if geometry is not None:
            self.restoreGeometry(geometry)
        if state is not None:
            self.restoreState(state)

    def _persist_geometry(self) -> None:
        self.settings.setValue("geometry", self.saveGeometry())
        self.settings.setValue("windowState", self.saveState())

    def _select_port(self) -> None:
        if port_is_free(self.requested_port):
            self.backend_port = self.requested_port
            return
        free_port = pick_free_port(self.requested_port)
        if free_port == self.requested_port or not port_is_free(free_port):
            QMessageBox.critical(
                self,
                "Port unavailable",
                f"Port {self.requested_port} is already in use and no free local port could be allocated.",
            )
            raise SystemExit(1)
        self.backend_port = free_port
        print(f"Port {self.requested_port} is in use; using {self.backend_port} instead.")

    def create_menu_bar(self) -> None:
        menubar = self.menuBar()

        file_menu = menubar.addMenu("&File")
        quit_action = QAction("&Quit", self)
        quit_action.setShortcut("Ctrl+Q")
        quit_action.triggered.connect(self.close)
        file_menu.addAction(quit_action)

        view_menu = menubar.addMenu("&View")
        reload_action = QAction("&Reload", self)
        reload_action.setShortcut("Ctrl+R")
        reload_action.triggered.connect(self.web_view.reload)
        view_menu.addAction(reload_action)

        devtools_action = QAction("Developer &Tools", self)
        devtools_action.setShortcut("F12")
        devtools_action.triggered.connect(self.open_devtools)
        view_menu.addAction(devtools_action)

        help_menu = menubar.addMenu("&Help")
        about_action = QAction("&About Model Freedom", self)
        about_action.triggered.connect(self.show_about)
        help_menu.addAction(about_action)

    def open_devtools(self) -> None:
        if self.devtools_view is None:
            self.devtools_view = QWebEngineView()
            self.devtools_view.setWindowTitle("Model Freedom DevTools")
            self.devtools_view.resize(1000, 700)
        self.page.setDevToolsPage(self.devtools_view.page())
        self.devtools_view.show()
        self.devtools_view.raise_()
        self.devtools_view.activateWindow()

    def show_about(self) -> None:
        QMessageBox.about(
            self,
            "About Model Freedom",
            "<h3>Model Freedom</h3>"
            "<p>Local-first desktop application for discovering, configuring, and running local LLMs with LoRA adapter support.</p>"
            "<p>No telemetry • No forced prompts • Full file access</p>"
            "<p>Version 1.0.0</p>",
        )

    def _backend_environment(self) -> QProcessEnvironment:
        env = QProcessEnvironment.systemEnvironment()
        env.insert("MODEL_FREEDOM_DATA_DIR", str(self.data_dir))
        env.insert("MODEL_FREEDOM_OWNERSHIP_TOKEN", self.ownership_token)
        env.insert("MODEL_FREEDOM_USE_USER_DATA", "1")
        env.insert("MODEL_FREEDOM_SERVE_FRONTEND", "1")
        env.insert("MODEL_FREEDOM_FRONTEND_DIST", str(self.frontend_dist))
        if not getattr(sys, "frozen", False):
            backend_dir = str(Path(__file__).resolve().parent.parent / "backend")
            existing = env.value("PYTHONPATH", "")
            env.insert("PYTHONPATH", backend_dir if not existing else backend_dir + os.pathsep + existing)
        return env

    def start_backend(self) -> None:
        """Start the FastAPI backend process."""
        self.backend_ready = False
        self._closing = False
        self._cleaned = False
        self.backend_process = QProcess(self)
        self.backend_process.setProcessEnvironment(self._backend_environment())
        self.backend_process.setWorkingDirectory(str(self.data_dir))

        if getattr(sys, "frozen", False):
            self.backend_process.setProgram(sys.executable)
            self.backend_process.setArguments(["--serve-backend", f"--port={self.backend_port}"])
        else:
            backend_dir = Path(__file__).resolve().parent.parent / "backend"
            if not backend_dir.exists():
                self._show_backend_error(f"Backend directory not found: {backend_dir}")
                return
            self.backend_process.setProgram(sys.executable)
            self.backend_process.setArguments(
                [
                    "-m",
                    "uvicorn",
                    "app.main:app",
                    "--host",
                    "127.0.0.1",
                    f"--port={self.backend_port}",
                    "--app-dir",
                    str(backend_dir),
                ]
            )

        self.backend_process.readyReadStandardOutput.connect(self.on_backend_stdout)
        self.backend_process.readyReadStandardError.connect(self.on_backend_stderr)
        self.backend_process.finished.connect(self.on_backend_finished)

        print(f"Starting backend on port {self.backend_port}...")
        self.backend_process.start()

        if not self.backend_process.waitForStarted(5000):
            self._show_backend_error("Failed to start backend process")

    def on_backend_stdout(self) -> None:
        if self.backend_process is None:
            return
        data = self.backend_process.readAllStandardOutput().data().decode(errors="replace")
        if data.strip():
            print(f"[Backend] {data.strip()}")

    def on_backend_stderr(self) -> None:
        if self.backend_process is None:
            return
        data = self.backend_process.readAllStandardError().data().decode(errors="replace")
        if data.strip():
            print(f"[Backend ERROR] {data.strip()}")

    def on_backend_finished(self, exit_code: int, exit_status: QProcess.ExitStatus) -> None:
        if self.sender() is not self.backend_process:
            return
        print(f"Backend process finished with exit code {exit_code} ({exit_status})")
        self.backend_ready = False
        if self._closing or self.smoke_test:
            return
        self._show_backend_error(
            f"The backend exited unexpectedly (code {exit_code}). The window is no longer connected to a live API."
        )

    def _show_backend_error(self, message: str) -> None:
        self.status_banner.setText(message)
        self.status_banner.setStyleSheet("background:#7f1d1d;color:#fff;padding:10px 16px;")
        self.status_banner.show()
        self.restart_button.show()
        if not self.smoke_test:
            QMessageBox.critical(self, "Backend error", message)
        else:
            print(message)
            QTimer.singleShot(200, lambda: sys.exit(1))

    def restart_backend(self) -> None:
        self.status_banner.hide()
        self.restart_button.hide()
        self.frontend_loaded = False
        if self.backend_process and self.backend_process.state() == QProcess.ProcessState.Running:
            self.cleanup()
        self._select_port()
        self.start_backend()
        self._health_deadline = time.time() + HEALTH_TIMEOUT_S
        self.check_backend_timer.start(250)

    def check_backend_and_load(self) -> None:
        """Poll /api/health until the backend is ready, then load the SPA."""
        status, payload = http_json(f"http://127.0.0.1:{self.backend_port}/api/health")
        if status == 200 and payload and payload.get("status") == "ok":
            self.backend_ready = True
            self.check_backend_timer.stop()
            self.load_frontend()
            return
        if time.time() >= self._health_deadline:
            self.check_backend_timer.stop()
            self._show_backend_error(
                f"Backend did not become healthy on http://127.0.0.1:{self.backend_port}/api/health "
                f"within {int(HEALTH_TIMEOUT_S)} seconds."
            )

    def load_frontend(self) -> None:
        """Load the frontend from the same-origin backend serving the SPA."""
        url = QUrl(f"http://127.0.0.1:{self.backend_port}/")
        print(f"Loading frontend from backend at {url.toString()}")
        self._awaiting_spa_load = True
        self.web_view.load(url)

    def on_load_finished(self, ok: bool) -> None:
        if not self._awaiting_spa_load:
            return
        if not ok:
            print("Failed to load frontend")
            self._show_backend_error("Failed to load the Model Freedom interface.")
            return
        print("Frontend loaded successfully")
        self.frontend_loaded = True
        if self.smoke_test:
            status, payload = http_json(f"http://127.0.0.1:{self.backend_port}/api/health")
            print(f"SMOKE_HEALTH status={status} payload={json.dumps(payload)}")
            QTimer.singleShot(500, lambda: self._finish_smoke(0 if status == 200 else 1))

    def _unload_inference(self) -> None:
        url = f"http://127.0.0.1:{self.backend_port}/api/inference/unload"
        status, _payload = http_json(url, method="POST", timeout=UNLOAD_TIMEOUT_S)
        print(f"Inference unload status={status}")

    def _owned_pid_file(self) -> Path:
        # Share the backend's effective DB path calculation (MODEL_FREEDOM_DB,
        # relative paths against the backend cwd, default user-data DB).
        # Path arithmetic only: never initialize or migrate the database here.
        token = getattr(self, "ownership_token", None) or ownership_token_from_env()
        return owned_inference_pid_file(data_dir=self.data_dir, ownership_token=token)

    def _finish_smoke(self, code: int) -> None:
        self._closing = True
        self.cleanup()
        QApplication.instance().exit(code)

    def cleanup(self) -> None:
        """Drain/stop owned inference children, then stop the backend process."""
        if self._cleaned:
            return
        self._cleaned = True
        self._closing = True
        view = getattr(self, "web_view", None)
        if view is not None:
            view.stop()
            view.setUrl(QUrl("about:blank"))
            app = QApplication.instance()
            if app is not None:
                app.processEvents()
        if self.backend_process and self.backend_process.state() == QProcess.ProcessState.Running:
            self._unload_inference()
            print("Stopping backend...")
            self.backend_process.terminate()
            if not self.backend_process.waitForFinished(BACKEND_GRACEFUL_WAIT_MS):
                self.backend_process.kill()
                self.backend_process.waitForFinished(BACKEND_KILL_WAIT_MS)
        owned = self._owned_pid_file()
        reap_owned_inference_children(owned, timeout_s=OWNED_CHILD_REAP_S)
        legacy = owned.with_name(OWNED_PID_FILENAME)
        if legacy != owned:
            reap_owned_inference_children(
                legacy, timeout_s=OWNED_CHILD_REAP_S, legacy_orphan_only=True
            )

    def closeEvent(self, event) -> None:  # type: ignore[no-untyped-def]
        self._closing = True
        self._persist_geometry()
        if self.devtools_view is not None:
            self.devtools_view.close()
        self.cleanup()
        event.accept()


def run_backend_server(port: int) -> None:
    _ensure_backend_on_path()
    os.environ.setdefault("MODEL_FREEDOM_USE_USER_DATA", "1")
    import uvicorn
    from app.main import create_app

    uvicorn.run(create_app(), host="127.0.0.1", port=port, log_level="info")


def acquire_single_instance(data_dir: Path):
    lock_path = data_dir / "model-freedom.lock"
    handle = open(lock_path, "a+", encoding="utf-8")
    try:
        fcntl.flock(handle.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        handle.close()
        return None
    handle.seek(0)
    handle.truncate()
    handle.write(str(os.getpid()))
    handle.flush()
    return handle


def main() -> None:
    parser = argparse.ArgumentParser(description="Model Freedom Desktop Launcher")
    parser.add_argument("--port", type=int, default=DEFAULT_PORT, help="Backend port")
    parser.add_argument("--frontend", type=Path, help="Frontend dist directory")
    parser.add_argument("--smoke", action="store_true", help="Run in smoke test mode (headless)")
    parser.add_argument("--serve-backend", action="store_true", help="Run only the bundled FastAPI backend")
    args = parser.parse_args()

    if args.serve_backend:
        run_backend_server(args.port)
        return

    QApplication.setHighDpiScaleFactorRoundingPolicy(Qt.HighDpiScaleFactorRoundingPolicy.PassThrough)

    app = QApplication(sys.argv)
    app.setApplicationName("Model Freedom")
    app.setApplicationVersion("1.0.0")
    app.setOrganizationName("Model Freedom")

    icon_file = resolve_icon_path()
    if icon_file.exists():
        app.setWindowIcon(QIcon(str(icon_file)))
        print(f"Using icon {icon_file}")
    else:
        print(f"Icon not found: {icon_file}")

    data_dir = user_data_dir()
    os.environ.setdefault("MODEL_FREEDOM_DATA_DIR", str(data_dir))
    os.environ.setdefault("MODEL_FREEDOM_USE_USER_DATA", "1")

    lock = acquire_single_instance(data_dir)
    if lock is None:
        message = "Model Freedom is already running. Close the existing window before launching another instance."
        print(message, file=sys.stderr)
        if os.environ.get("QT_QPA_PLATFORM") != "offscreen":
            QMessageBox.warning(None, "Model Freedom", message)
        sys.exit(0)

    window = ModelFreedomLauncher(
        backend_port=args.port,
        frontend_dist=args.frontend,
        smoke_test=args.smoke,
        data_dir=data_dir,
    )
    window._instance_lock = lock  # keep alive
    app.aboutToQuit.connect(window.cleanup)

    def _request_quit(_signum: int, _frame: object) -> None:
        window.close()
        app.quit()

    signal.signal(signal.SIGTERM, _request_quit)
    signal.signal(signal.SIGINT, _request_quit)
    signal_timer = QTimer()
    signal_timer.start(250)
    signal_timer.timeout.connect(lambda: None)
    window._signal_timer = signal_timer

    if icon_file.exists():
        window.setWindowIcon(QIcon(str(icon_file)))

    if not args.smoke:
        window.show()
    else:
        window.show()

    sys.exit(app.exec())


if __name__ == "__main__":
    main()
