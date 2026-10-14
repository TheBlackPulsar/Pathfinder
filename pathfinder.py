import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent
BACKEND_DIR = ROOT / "backend"
FRONTEND_DIR = ROOT / "frontend"
BACKEND_PYTHON = BACKEND_DIR / "venv" / "Scripts" / "python.exe"


def stop_process(process):
    if process is None or process.poll() is not None:
        return
    subprocess.run(
        ["taskkill", "/F", "/T", "/PID", str(process.pid)],
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
        check=False,
    )


def open_terminal(title, command, cwd):
    return subprocess.Popen(
        ["cmd", "/c", f"title {title} & {command}"],
        cwd=cwd,
        creationflags=subprocess.CREATE_NEW_CONSOLE,
    )


def ensure_backend():
    requirements = BACKEND_DIR / "requirements.txt"
    if not requirements.is_file():
        print(f"Backend requirements were not found: {requirements}")
        return False
    if not BACKEND_PYTHON.is_file():
        print("Creating the backend environment.")
        created = subprocess.run([sys.executable, "-m", "venv", str(BACKEND_DIR / "venv")])
        if created.returncode != 0 or not BACKEND_PYTHON.is_file():
            print("The backend environment could not be created.")
            return False
    installed = subprocess.run(
        [str(BACKEND_PYTHON), "-m", "pip", "show", "fastapi"],
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )
    if installed.returncode == 0:
        return True
    print("Installing backend requirements. This can take a few minutes.")
    result = subprocess.run(
        [str(BACKEND_PYTHON), "-m", "pip", "install", "-r", str(requirements)],
        cwd=BACKEND_DIR,
    )
    if result.returncode != 0:
        print("Backend requirements could not be installed.")
        return False
    return True


def ensure_frontend():
    if not (FRONTEND_DIR / "package.json").is_file():
        print(f"Frontend was not found: {FRONTEND_DIR}")
        return False
    if (FRONTEND_DIR / "node_modules").is_dir():
        return True
    print("Installing frontend requirements. This can take a few minutes.")
    result = subprocess.run(["cmd", "/c", "npm install"], cwd=FRONTEND_DIR)
    if result.returncode != 0:
        print("Frontend requirements could not be installed.")
        return False
    return True


def main():
    if not ensure_backend() or not ensure_frontend():
        return 1

    print("Starting backend in its own terminal on http://127.0.0.1:8000")
    backend = open_terminal("Pathfinder Backend", f"{BACKEND_PYTHON} main.py", BACKEND_DIR)

    frontend = None
    try:
        print("Waiting 10 seconds, then starting the frontend. Ctrl+C stops both.")
        time.sleep(10)
        if backend.poll() is not None:
            print(f"Backend stopped before the frontend could start (exit {backend.returncode}).")
            return backend.returncode or 1

        print("Starting frontend in its own terminal on http://localhost:5173")
        frontend = open_terminal("Pathfinder Frontend", "npm run dev", FRONTEND_DIR)
        print("Both servers are running. Ctrl+C stops them.")
        while True:
            if backend.poll() is not None and frontend.poll() is not None:
                print("Both servers have stopped.")
                return backend.returncode or frontend.returncode or 0
            time.sleep(0.1)
    except KeyboardInterrupt:
        print("Stopping both servers.")
        return 0
    finally:
        stop_process(frontend)
        stop_process(backend)


if __name__ == "__main__":
    sys.exit(main())
