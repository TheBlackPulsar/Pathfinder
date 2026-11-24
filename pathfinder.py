import json
import os
import shutil
import subprocess
import sys
import tempfile
import time
import urllib.request
import winreg
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent
BACKEND_DIR = ROOT / "backend"
FRONTEND_DIR = ROOT / "frontend"
BACKEND_PYTHON = BACKEND_DIR / "venv" / "Scripts" / "python.exe"
PYTHON_INSTALLER = "https://www.python.org/ftp/python/3.12.9/python-3.12.9-amd64.exe"
NODE_INDEX = "https://nodejs.org/dist/index.json"


def stop_process(process):
    """Force-kill a Windows process tree started by this launcher.

    Args:
        process: A ``subprocess.Popen`` instance, or ``None``.
    """
    if process is None or process.poll() is not None:
        return
    subprocess.run(
        ["taskkill", "/F", "/T", "/PID", str(process.pid)],
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
        check=False,
    )


def open_terminal(title, command, cwd):
    """Open a new console window that runs ``command`` in ``cwd``.

    Args:
        title: Window title shown in the new console.
        command: Shell command string passed to ``cmd /c``.
        cwd: Working directory for the new process.

    Returns:
        The ``Popen`` handle of the new console process.
    """
    return subprocess.Popen(
        ["cmd", "/c", f"title {title} & {command}"],
        cwd=cwd,
        creationflags=subprocess.CREATE_NEW_CONSOLE,
    )


def refresh_path():
    """Reload ``PATH`` from the Windows registry into this process."""
    found = []
    for hive, subkey in (
        (winreg.HKEY_CURRENT_USER, r"Environment"),
        (winreg.HKEY_LOCAL_MACHINE, r"SYSTEM\CurrentControlSet\Control\Session Manager\Environment"),
    ):
        try:
            with winreg.OpenKey(hive, subkey) as key:
                value, _ = winreg.QueryValueEx(key, "Path")
        except OSError:
            continue
        found.extend(entry for entry in value.split(os.pathsep) if entry)
    current = [entry for entry in os.environ.get("PATH", "").split(os.pathsep) if entry]
    merged = []
    for entry in found + current:
        if entry not in merged:
            merged.append(entry)
    os.environ["PATH"] = os.pathsep.join(merged)


def prepend_path(directory):
    """Put ``directory`` at the front of ``PATH`` for this process.

    Args:
        directory: Absolute path to prepend.
    """
    os.environ["PATH"] = str(directory) + os.pathsep + os.environ.get("PATH", "")


def python_is_312_64(executable):
    """Return whether ``executable`` is a 64-bit Python 3.12 interpreter.

    Args:
        executable: Path to a ``python.exe``, or a falsey value.

    Returns:
        ``True`` only for Python 3.12 with an 8-byte pointer size.
    """
    if not executable or not Path(executable).is_file():
        return False
    probe = subprocess.run(
        [
            executable,
            "-c",
            "import struct,sys; raise SystemExit(0 if sys.version_info[:2]==(3,12) and struct.calcsize('P')==8 else 1)",
        ],
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )
    return probe.returncode == 0


def find_python312():
    """Locate a usable 64-bit Python 3.12 on this machine.

    Returns:
        Absolute path to ``python.exe``, or ``None`` if none is found.
    """
    candidates = [sys.executable]
    launcher = shutil.which("py")
    if launcher:
        probe = subprocess.run(
            [launcher, "-3.12", "-c", "import sys; print(sys.executable)"],
            capture_output=True,
            text=True,
        )
        if probe.returncode == 0:
            candidates.append(probe.stdout.strip())
    local = os.environ.get("LOCALAPPDATA", "")
    program_files = os.environ.get("ProgramFiles", r"C:\Program Files")
    candidates.extend(
        [
            str(Path(local) / "Programs" / "Python" / "Python312" / "python.exe"),
            str(Path(program_files) / "Python312" / "python.exe"),
        ]
    )
    for candidate in candidates:
        if python_is_312_64(candidate):
            return candidate
    return None


def download(url, destination):
    """Download ``url`` to ``destination``, printing progress.

    Args:
        url: Remote file URL.
        destination: Local path to write.

    Raises:
        OSError: If the download fails.
    """
    print(f"Downloading {url}")
    urllib.request.urlretrieve(url, destination)


def try_winget(package_id):
    """Install a package with winget when available.

    Args:
        package_id: Winget package id (for example ``Python.Python.3.12``).

    Returns:
        ``True`` if winget reported success after a PATH refresh.
    """
    winget = shutil.which("winget")
    if not winget:
        return False
    command = [
        winget,
        "install",
        "--id",
        package_id,
        "-e",
        "--accept-package-agreements",
        "--accept-source-agreements",
        "--disable-interactivity",
    ]
    installed = subprocess.run(command + ["--scope", "user"])
    if installed.returncode != 0:
        installed = subprocess.run(command)
    refresh_path()
    return installed.returncode == 0


def install_python312():
    """Install Python 3.12 (64-bit) via winget or the official installer.

    Returns:
        Path to the new interpreter, or ``None`` on failure.
    """
    print("Python 3.12 (64-bit) is required. Installing it before the servers start.")
    if try_winget("Python.Python.3.12") and find_python312():
        return find_python312()
    installer = Path(tempfile.gettempdir()) / "python-3.12.9-amd64.exe"
    try:
        download(PYTHON_INSTALLER, installer)
    except OSError as error:
        print(f"Python 3.12 could not be downloaded: {error}")
        return None
    subprocess.run(
        [
            str(installer),
            "/quiet",
            "InstallAllUsers=0",
            "PrependPath=1",
            "Include_pip=1",
            "Include_test=0",
        ]
    )
    refresh_path()
    return find_python312()


def node_version():
    """Return the installed Node.js version tuple, or ``None`` if missing.

    Returns:
        ``(major, minor, ...)`` integers, or ``None``.
    """
    node = shutil.which("node")
    npm = shutil.which("npm")
    if not node or not npm:
        return None
    probe = subprocess.run([node, "-p", "process.versions.node"], capture_output=True, text=True)
    if probe.returncode != 0:
        return None
    try:
        return tuple(int(part) for part in probe.stdout.strip().split("."))
    except ValueError:
        return None


def node_is_usable(version):
    """Return whether ``version`` meets the Vite engine requirement.

    Args:
        version: Version tuple from ``node_version``, or ``None``.

    Returns:
        ``True`` for Node 20.19+, 22.12+, or any major above 22.
    """
    if version is None:
        return False
    major, minor = version[0], version[1]
    # Vite requires Node ^20.19.0 or >=22.12.0; other 20.x / 22.x builds fail at install.
    if major == 20:
        return minor >= 19
    return (major == 22 and minor >= 12) or major > 22


def install_node():
    """Install a usable Node.js LTS via winget or a portable zip.

    Returns:
        ``True`` if a usable Node is on ``PATH`` afterwards.
    """
    print("Node.js 20.19+ or 22.12+ is required. Installing it before the servers start.")
    if try_winget("OpenJS.NodeJS.LTS") and node_is_usable(node_version()):
        return True
    try:
        with urllib.request.urlopen(NODE_INDEX, timeout=60) as response:
            releases = json.load(response)
    except OSError as error:
        print(f"The Node.js release list could not be read: {error}")
        return False
    chosen = None
    for release in releases:
        if not release.get("lts"):
            continue
        numbers = tuple(int(part) for part in release["version"].lstrip("v").split("."))
        if node_is_usable(numbers):
            chosen = release["version"]
            break
    if chosen is None:
        print("No suitable Node.js release was found.")
        return False
    archive = Path(tempfile.gettempdir()) / f"node-{chosen}-win-x64.zip"
    try:
        download(f"https://nodejs.org/dist/{chosen}/node-{chosen}-win-x64.zip", archive)
    except OSError as error:
        print(f"Node.js could not be downloaded: {error}")
        return False
    target = Path(os.environ.get("LOCALAPPDATA", tempfile.gettempdir())) / "Pathfinder" / "nodejs"
    if target.exists():
        shutil.rmtree(target)
    target.mkdir(parents=True)
    with zipfile.ZipFile(archive) as packed:
        packed.extractall(target)
    home = next(target.glob("node-*-win-x64"), target)
    prepend_path(home)
    return node_is_usable(node_version())


def ask(question):
    """Ask a yes/no question on stdin until the user answers.

    Args:
        question: Prompt text without the ``[y/n]`` suffix.

    Returns:
        ``True`` for yes, ``False`` for no.
    """
    while True:
        answer = input(f"{question} [y/n]: ").strip().lower()
        if answer in {"y", "yes"}:
            return True
        if answer in {"n", "no"}:
            return False
        print("Please answer y or n.")


def prepare_runtimes():
    """Ensure Python 3.12 and a usable Node.js are available.

    Returns:
        Path to Python 3.12, or ``None`` if the user declines or install fails.
    """
    python = find_python312()
    node_ok = node_is_usable(node_version())
    if python and node_ok:
        print(f"Using Python 3.12: {python}")
        print(f"Using Node.js {'.'.join(str(part) for part in node_version())}")
        return python
    missing = []
    if not python:
        missing.append("Python 3.12 (64-bit)")
    if not node_ok:
        missing.append("Node.js 20.19+ or 22.12+")
    print("Missing: " + ", ".join(missing) + ".")
    if not ask("Install the missing programs now?"):
        print("Stopped. Install them and start this script again.")
        return None
    if not python:
        python = install_python312()
        if not python:
            print("Python 3.12 could not be installed.")
            return None
        print(f"Using Python 3.12: {python}")
    if not node_ok:
        if not install_node() or not node_is_usable(node_version()):
            print("Node.js could not be installed.")
            return None
        print(f"Using Node.js {'.'.join(str(part) for part in node_version())}")
    return python


def backend_requirements_ready():
    """Return whether the backend venv exists and has FastAPI installed."""
    if not BACKEND_PYTHON.is_file() or not python_is_312_64(str(BACKEND_PYTHON)):
        return False
    installed = subprocess.run(
        [str(BACKEND_PYTHON), "-m", "pip", "show", "fastapi"],
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )
    return installed.returncode == 0


def frontend_requirements_ready():
    """Return whether ``frontend/node_modules`` already exists."""
    return (FRONTEND_DIR / "node_modules").is_dir()


def ensure_backend(python):
    """Create the backend venv if needed and install ``requirements.txt``.

    Args:
        python: Host Python 3.12 used to create the venv.

    Returns:
        ``True`` on success, ``False`` if creation or install fails.
    """
    requirements = BACKEND_DIR / "requirements.txt"
    if not requirements.is_file():
        print(f"Backend requirements were not found: {requirements}")
        return False
    venv_dir = BACKEND_DIR / "venv"
    if BACKEND_PYTHON.is_file() and not python_is_312_64(str(BACKEND_PYTHON)):
        print("Replacing the backend environment because it does not use Python 3.12 (64-bit).")
        shutil.rmtree(venv_dir)
    if not BACKEND_PYTHON.is_file():
        print("Creating the backend environment.")
        created = subprocess.run([python, "-m", "venv", str(venv_dir)])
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
    """Run ``npm install`` in the frontend when ``node_modules`` is missing.

    Returns:
        ``True`` on success, ``False`` if the project or install fails.
    """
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
    """Install missing runtimes and start backend then frontend terminals.

    Returns:
        Process exit code (``0`` on clean Ctrl+C or both servers exiting).
    """
    python = prepare_runtimes()
    if python is None:
        return 1
    backend_ready = backend_requirements_ready()
    frontend_ready = frontend_requirements_ready()
    if backend_ready and frontend_ready:
        print("Project requirements are already installed.")
    else:
        missing = []
        if not backend_ready:
            missing.append("backend requirements")
        if not frontend_ready:
            missing.append("frontend requirements")
        print("Missing: " + ", ".join(missing) + ".")
        if not ask("Install the missing requirements now?"):
            print("Stopped. Install the requirements and start this script again.")
            return 1
        if not backend_ready and not ensure_backend(python):
            return 1
        if not frontend_ready and not ensure_frontend():
            return 1

    print("Starting backend in its own terminal on http://127.0.0.1:8000")
    # Leave the backend command unquoted: quoting breaks when the venv path has spaces.
    backend = open_terminal("Pathfinder Backend", f"{BACKEND_PYTHON} main.py", BACKEND_DIR)

    frontend = None
    try:
        print("Waiting 10 seconds, then starting the frontend. Ctrl+C stops both.")
        # Give the API time to bind on :8000 before Vite starts proxying to it.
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
