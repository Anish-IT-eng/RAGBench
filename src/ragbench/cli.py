from __future__ import annotations

import argparse
import json
from pathlib import Path
import subprocess
import sys
from typing import Sequence

from ragbench.domain.validation import ConfigValidationError, DatasetValidationError
from ragbench.experiments.config_loader import run_from_config_file


def _resolve_dashboard_path() -> Path:
    cwd_candidate = Path.cwd() / "app" / "dashboard.py"
    if cwd_candidate.is_file():
        return cwd_candidate
    pkg_candidate = Path(__file__).resolve().parents[2] / "app" / "dashboard.py"
    if pkg_candidate.is_file():
        return pkg_candidate
    raise FileNotFoundError(
        "Could not locate 'app/dashboard.py'. Run `ragbench` from the RAGBench repository root."
    )


def launch_dashboard(argv: Sequence[str] | None = None) -> int:
    """Launch the RAGBench Streamlit dashboard (`ragbench` CLI entrypoint)."""
    parser = argparse.ArgumentParser(prog="ragbench", description="Launch the RAGBench Streamlit dashboard.")
    parser.add_argument("--port", type=int, default=8501, help="Port for Streamlit server (default: 8501).")
    parser.add_argument("--headless", action="store_true", help="Run Streamlit in headless mode.")
    args, extra = parser.parse_known_args(argv)

    dashboard_path = _resolve_dashboard_path()
    cmd = [
        sys.executable,
        "-m",
        "streamlit",
        "run",
        str(dashboard_path),
        "--server.port",
        str(args.port),
    ]
    if args.headless:
        cmd.extend(["--server.headless", "true"])
    cmd.extend(extra)
    return subprocess.call(cmd)


def run_config_cli(argv: Sequence[str] | None = None) -> int:
    """Execute a RAGBench JSON configuration file (`ragbench-run` CLI entrypoint)."""
    parser = argparse.ArgumentParser(
        prog="ragbench-run",
        description="Execute a reproducible RAGBench retrieval experiment from a JSON config file.",
    )
    parser.add_argument("config", nargs="?", help="Path to JSON configuration file.")
    parser.add_argument("--config", "-c", dest="config_flag", help="Path to JSON configuration file.")
    parser.add_argument("--db", dest="db_path", default=None, help="Override SQLite database path.")
    parser.add_argument("--run-id", dest="run_id", default=None, help="Override experiment run_id.")
    args = parser.parse_args(argv)

    config_path = args.config_flag or args.config
    if not config_path:
        parser.error("Provide a JSON config path (e.g. `ragbench-run --config configs/sample_bm25.json`).")

    try:
        result = run_from_config_file(
            config_path=config_path,
            db_path_override=args.db_path,
            run_id_override=args.run_id,
        )
    except (ConfigValidationError, DatasetValidationError, FileNotFoundError) as exc:
        print(f"Configuration/Dataset Error: {exc}", file=sys.stderr)
        return 2
    except Exception as exc:
        print(f"Experiment Execution Error ({type(exc).__name__}): {exc}", file=sys.stderr)
        return 1

    print(json.dumps(result, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(run_config_cli())
