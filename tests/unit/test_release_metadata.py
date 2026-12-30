import importlib
import tomllib
import zipfile
from pathlib import Path

import ragbench


def test_version_alignment():
    pyproject = tomllib.loads(Path("pyproject.toml").read_text(encoding="utf-8"))
    assert pyproject["project"]["version"] == ragbench.__version__ == "1.1.2"


def test_required_dependencies_declared():
    pyproject = tomllib.loads(Path("pyproject.toml").read_text(encoding="utf-8"))
    deps = " ".join(pyproject["project"]["dependencies"]).lower()
    for pkg in ["pandas", "numpy", "rank-bm25", "huggingface-hub", "torch", "transformers", "streamlit", "plotly"]:
        assert pkg in deps


def test_core_submodules_importable():
    for mod in [
        "ragbench.domain",
        "ragbench.ingestion",
        "ragbench.chunking",
        "ragbench.embeddings",
        "ragbench.retrieval",
        "ragbench.evaluation",
        "ragbench.experiments",
        "ragbench.storage",
        "ragbench.caching",
        "ragbench.reporting",
    ]:
        importlib.import_module(mod)


def test_required_docs_exist():
    for doc in ["README.md", "CHANGELOG.md", "PROJECT_STATUS.md", "reports/SCIFACT_BENCHMARK_STUDY.md"]:
        assert Path(doc).exists()


def test_v1_release_archive_preserved_and_clean():
    zpath = Path("RAGBench-v1.0.0.zip")
    if zpath.exists():
        with zipfile.ZipFile(zpath, "r") as zf:
            for name in zf.namelist():
                assert "__pycache__" not in name
                assert ".pytest_cache" not in name
                assert not name.endswith(".db")
