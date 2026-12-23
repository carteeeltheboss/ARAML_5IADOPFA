"""Run the Windows app with an existing local llama-server and Qwen GGUF."""

import argparse
from contextlib import ExitStack
import json
from pathlib import Path
import shutil
import subprocess
import sys
import time
from urllib.error import URLError
from urllib.request import urlopen
import os


ROOT = Path(__file__).resolve().parents[1]
MODEL_ALIAS = "qwen2.5-coder-7b-instruct"


def served_models(url: str) -> set[str]:
    try:
        with urlopen(f"{url}/v1/models", timeout=2) as response:
            return {item["id"] for item in json.load(response)["data"]}
    except (URLError, TimeoutError, ValueError, KeyError):
        return set()


def stop_server(process: subprocess.Popen) -> None:
    if process.poll() is None:
        process.terminate()
        try:
            process.wait(timeout=5)
        except subprocess.TimeoutExpired:
            process.kill()
            process.wait()


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--server-exe", type=Path)
    parser.add_argument("--model-file", type=Path, default=(
        Path.home() / "Downloads" / "qwen2.5-coder-7b-instruct-q4_k_m.gguf"
    ))
    parser.add_argument("--model-port", type=int, default=8080)
    parser.add_argument("--app-port", type=int, default=8501)
    args = parser.parse_args()
    if (args.app_port == args.model_port
            or not all(1 <= port <= 65535 for port in (args.app_port, args.model_port))):
        parser.error("Use separate valid ports for the app and model server.")
    model_url = f"http://127.0.0.1:{args.model_port}"
    with ExitStack() as stack:
        active = served_models(model_url)
        if active and MODEL_ALIAS not in active:
            parser.error(f"Port {args.model_port} is serving a different model.")
        if MODEL_ALIAS not in active:
            executable = args.server_exe or Path(
                shutil.which("llama-server") or r"C:\AI\Bonsai\llama-server.exe"
            )
            if not executable.is_file():
                parser.error("Supply the path to llama-server.exe with --server-exe.")
            if not args.model_file.is_file():
                parser.error("Supply the path to your Qwen GGUF with --model-file.")
            log_dir = ROOT / ".venv" / "logs"
            log_dir.mkdir(parents=True, exist_ok=True)
            log = stack.enter_context((log_dir / f"llama-server-{args.model_port}.log").open("wb"))
            process = subprocess.Popen(
                [str(executable.resolve()), "-m", str(args.model_file.resolve()),
                 "--host", "127.0.0.1", "--port", str(args.model_port), "--alias", MODEL_ALIAS,
                 "-ngl", "99", "-c", "4096", "--no-webui"],
                cwd=executable.resolve().parent, stdout=log, stderr=subprocess.STDOUT,
                creationflags=subprocess.CREATE_NO_WINDOW if os.name == "nt" else 0,
            )
            stack.callback(stop_server, process)
            deadline = time.monotonic() + 90
            while MODEL_ALIAS not in served_models(model_url):
                if process.poll() is not None or time.monotonic() >= deadline:
                    parser.error(f"llama-server did not load {MODEL_ALIAS}. See {log.name}.")
                time.sleep(0.5)
        env = dict(os.environ, LLAMA_SERVER_URL=f"{model_url}/v1", LLAMA_SERVER_MODEL=MODEL_ALIAS)
        return subprocess.call(
            [sys.executable, "-m", "streamlit", "run", "app/main.py",
             "--server.address", "127.0.0.1", "--server.port", str(args.app_port),
             "--server.headless", "true", "--browser.gatherUsageStats", "false",
             "--client.toolbarMode", "minimal"],
            cwd=ROOT, env=env,
        )


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except KeyboardInterrupt:
        raise SystemExit(130) from None
