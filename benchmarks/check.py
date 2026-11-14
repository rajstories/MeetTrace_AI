"""Run tests and annotate their JSON report with reproducible source/hardware IDs."""
from datetime import datetime, timezone
import hashlib
import importlib.metadata
import json
import os
from pathlib import Path
import platform
import subprocess
import sys


def main():
    root = Path(__file__).resolve().parents[1]
    output = root / "benchmarks/results/phase1-tests.json"
    output.parent.mkdir(parents=True, exist_ok=True)
    result = subprocess.run([sys.executable, "-m", "pytest", "-q", "--json-report",
                             f"--json-report-file={output}"], cwd=root)
    if output.exists():
        report = json.loads(output.read_text())
        report["provenance"] = {
            "timestamp_utc": datetime.now(timezone.utc).isoformat(),
            "git_commit": subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=root, text=True).strip(),
            "git_dirty": bool(subprocess.check_output(["git", "status", "--porcelain"], cwd=root)),
            "python": sys.version, "platform": platform.platform(), "logical_cpus": os.cpu_count(),
            "packages": {p: importlib.metadata.version(p) for p in
                         ("pytest", "faster-whisper", "ctranslate2", "onnxruntime", "numpy", "streamlit")},
            "source_sha256": {str(p.relative_to(root)): hashlib.sha256(p.read_bytes()).hexdigest()
                               for folder in ("core", "utils", "tests", "benchmarks")
                               for p in (root / folder).glob("*.py")},
        }
        output.write_text(json.dumps(report, ensure_ascii=False, indent=2))
    return result.returncode


if __name__ == "__main__":
    sys.exit(main())
