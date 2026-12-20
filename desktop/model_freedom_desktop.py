#!/usr/bin/env python3
"""
Model Freedom - Desktop Launcher

PySide6/Qt WebEngine launcher embedding the local frontend and managing the backend process.
"""
import sys
import os
import subprocess
import signal
import time
import atexit
from pathlib import Path

from PySide6.QtWidgets import QApplication, QMainWindow, QMessageBox
from PySide6.QtWebEngineWidgets import QWebEngineView
from PySide6.QtWebEngineCore import QWebEngineProfile, QWebEngineSettings
from PySide6.QtCore import QUrl, QTimer, Qt, QProcess
from PySide6.QtGui import QIcon, QAction


class ModelFreedomLauncher(QMainWindow):
    def __init__(self, backend_port: int = 8765, frontend_dist: Path = None, smoke_test: bool = False):
        super().__init__()
        self.backend_port = backend_port
        self.frontend_dist = frontend_dist or Path(__file__).parent.parent / "frontend" / "dist"
        self.smoke_test = smoke_test
        self.backend_process = None
        self.backend_ready = False
        
        self.setWindowTitle("Model Freedom")
        self.resize(1400, 900)
        self.setMinimumSize(1000, 700)
        
        # Set up the web view
        self.web_view = QWebEngineView()
        self.setCentralWidget(self.web_view)
        
        # Configure web engine settings
        profile = QWebEngineProfile.defaultProfile()
        settings = self.web_view.settings()
        settings.setAttribute(QWebEngineSettings.WebAttribute.LocalContentCanAccessRemoteUrls, True)
        settings.setAttribute(QWebEngineSettings.WebAttribute.LocalContentCanAccessFileUrls, True)
        settings.setAttribute(QWebEngineSettings.WebAttribute.JavascriptEnabled, True)
        settings.setAttribute(QWebEngineSettings.WebAttribute.LocalStorageEnabled, True)
        
        # Create menu bar
        self.create_menu_bar()
        
        # Start backend
        self.start_backend()
        
        # Wait for backend then load frontend
        self.check_backend_timer = QTimer()
        self.check_backend_timer.timeout.connect(self.check_backend_and_load)
        self.check_backend_timer.start(1000)
        
        # Handle cleanup on exit
        atexit.register(self.cleanup)
    
    def create_menu_bar(self):
        menubar = self.menuBar()
        
        # File menu
        file_menu = menubar.addMenu("&File")
        
        quit_action = QAction("&Quit", self)
        quit_action.setShortcut("Ctrl+Q")
        quit_action.triggered.connect(self.close)
        file_menu.addAction(quit_action)
        
        # View menu
        view_menu = menubar.addMenu("&View")
        
        reload_action = QAction("&Reload", self)
        reload_action.setShortcut("Ctrl+R")
        reload_action.triggered.connect(self.web_view.reload)
        view_menu.addAction(reload_action)
        
        devtools_action = QAction("Developer &Tools", self)
        devtools_action.setShortcut("F12")
        devtools_action.triggered.connect(lambda: self.web_view.page().setDevToolsPage(self.web_view.page()))
        view_menu.addAction(devtools_action)
        
        # Help menu
        help_menu = menubar.addMenu("&Help")
        
        about_action = QAction("&About Model Freedom", self)
        about_action.triggered.connect(self.show_about)
        help_menu.addAction(about_action)
    
    def show_about(self):
        QMessageBox.about(self, "About Model Freedom",
            "<h3>Model Freedom</h3>"
            "<p>Local-first desktop application for discovering, configuring, and running local LLMs with LoRA adapter support.</p>"
            "<p>No telemetry • No forced prompts • Full file access</p>"
            "<p>Version 1.0.0</p>")
    
    def start_backend(self):
        """Start the FastAPI backend process."""
        backend_dir = Path(__file__).parent.parent / "backend"
        if not backend_dir.exists():
            print(f"Backend directory not found: {backend_dir}")
            return
        
        # Use the same Python executable
        python_exe = sys.executable
        
        self.backend_process = QProcess(self)
        self.backend_process.setWorkingDirectory(str(backend_dir))
        self.backend_process.setProgram(python_exe)
        self.backend_process.setArguments(["-m", "uvicorn", "app.main:app", "--host", "127.0.0.1", f"--port={self.backend_port}", "--app-dir", "."])
        
        # Connect signals
        self.backend_process.readyReadStandardOutput.connect(self.on_backend_stdout)
        self.backend_process.readyReadStandardError.connect(self.on_backend_stderr)
        self.backend_process.finished.connect(self.on_backend_finished)
        
        # Start the process
        print(f"Starting backend on port {self.backend_port}...")
        self.backend_process.start()
        
        if not self.backend_process.waitForStarted(5000):
            print("Failed to start backend process")
    
    def on_backend_stdout(self):
        data = self.backend_process.readAllStandardOutput().data().decode()
        print(f"[Backend] {data.strip()}")
        if "Application startup complete" in data or "Uvicorn running" in data:
            self.backend_ready = True
    
    def on_backend_stderr(self):
        data = self.backend_process.readAllStandardError().data().decode()
        print(f"[Backend ERROR] {data.strip()}")
    
    def on_backend_finished(self, exit_code, exit_status):
        print(f"Backend process finished with exit code {exit_code}")
        self.backend_ready = False
    
    def check_backend_and_load(self):
        """Check if backend is ready and load frontend."""
        if self.backend_ready:
            self.check_backend_timer.stop()
            self.load_frontend()
    
    def load_frontend(self):
        """Load the frontend from the same-origin backend serving the SPA."""
        url = QUrl(f"http://127.0.0.1:{self.backend_port}/")
        print(f"Loading frontend from backend at {url.toString()}")
        self.web_view.load(url)
        
        # Handle load errors
        self.web_view.loadFinished.connect(self.on_load_finished)
    
    def on_load_finished(self, ok: bool):
        if not ok:
            print("Failed to load frontend")
            if self.smoke_test:
                QTimer.singleShot(1000, lambda: sys.exit(1))
        else:
            print("Frontend loaded successfully")
            if self.smoke_test:
                # For smoke test, just verify it loads and exit
                QTimer.singleShot(2000, lambda: sys.exit(0))
    
    def cleanup(self):
        """Clean up backend process on exit."""
        if self.backend_process and self.backend_process.state() == QProcess.ProcessState.Running:
            print("Stopping backend...")
            self.backend_process.terminate()
            if not self.backend_process.waitForFinished(3000):
                self.backend_process.kill()
                self.backend_process.waitForFinished(1000)
    
    def closeEvent(self, event):
        self.cleanup()
        event.accept()


def main():
    import argparse
    
    parser = argparse.ArgumentParser(description="Model Freedom Desktop Launcher")
    parser.add_argument("--port", type=int, default=8765, help="Backend port")
    parser.add_argument("--frontend", type=Path, help="Frontend dist directory")
    parser.add_argument("--smoke", action="store_true", help="Run in smoke test mode (headless)")
    args = parser.parse_args()
    
    # Enable high DPI scaling
    QApplication.setHighDpiScaleFactorRoundingPolicy(Qt.HighDpiScaleFactorRoundingPolicy.PassThrough)
    
    app = QApplication(sys.argv)
    app.setApplicationName("Model Freedom")
    app.setApplicationVersion("1.0.0")
    app.setOrganizationName("Model Freedom")
    
    # Set application icon if available
    icon_path = Path(__file__).parent.parent / "frontend" / "public" / "icon.svg"
    if icon_path.exists():
        app.setWindowIcon(QIcon(str(icon_path)))
    
    window = ModelFreedomLauncher(
        backend_port=args.port,
        frontend_dist=args.frontend,
        smoke_test=args.smoke
    )
    
    if not args.smoke:
        window.show()
    
    sys.exit(app.exec())


if __name__ == "__main__":
    main()
