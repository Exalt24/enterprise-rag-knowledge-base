"""Break app/services/llamaindex_retrieval.py one way at a time and require tests/test_llamaindex_retrieval.py to fail.

    python eval/llamaindex_mutation_check.py          run every mutant, last line "N of N mutants caught"
    python eval/llamaindex_mutation_check.py --list

Each mutant is one exact text replacement in a COPY of the backend (app, eval and the one test file) made in a temporary
directory, so the working tree is never touched. CAUGHT means pytest exited 1 (a test failed). Exit 0 means the mutant
SURVIVED and any other code means it did not run; both fail the check, and so does a target that is not found exactly
once, because that means the code moved and this file is stale.
"""
import argparse
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

BACKEND = Path(__file__).resolve().parents[1]
MODULE = "app/services/llamaindex_retrieval.py"
TEST = "tests/test_llamaindex_retrieval.py"

MUTANTS = {
    "wrong-text-key": ('text_key=LANGCHAIN_TEXT_KEY', 'text_key="text"'),
    "metadata-not-unwrapped": ("if isinstance(nested, dict):", "if False:"),
    "metadata-embedded-with-text": ("excluded_embed_metadata_keys=keys,", "excluded_embed_metadata_keys=[],"),
    "ranking-reversed": (
        "pairs = [node_to_document(hit) for hit in response.source_nodes]",
        "pairs = [node_to_document(hit) for hit in reversed(response.source_nodes)]",
    ),
    "depth-ignored": ("k = k or self.top_k\n        if k not in", "k = self.top_k\n        if k not in"),
    "chunk-ids-dropped": ("id_=chunk.id,", "id_=None,"),
    "score-lost": ("float(hit.score or 0.0)", "0.0"),
    "query-embedded-as-document": (
        "return self._inner.embed_query(query)\n\n    async",
        "return self._inner.embed_documents([query])[0][::-1]\n\n    async",
    ),
}


def run_mutant(name: str, old: str, new: str) -> str:
    with tempfile.TemporaryDirectory(prefix="li-mutant-") as tmp:
        root = Path(tmp)
        for folder in ("app", "eval"):
            shutil.copytree(BACKEND / folder, root / folder, ignore=shutil.ignore_patterns("__pycache__"))
        (root / "tests").mkdir()
        shutil.copy(BACKEND / TEST, root / TEST)
        shutil.copy(BACKEND / "pytest.ini", root / "pytest.ini")
        target = root / MODULE
        source = target.read_text(encoding="utf-8")
        if source.count(old) != 1:
            return f"TARGET NOT FOUND ({source.count(old)} matches)"
        target.write_text(source.replace(old, new), encoding="utf-8")
        env = dict(os.environ, RENDER="true")
        done = subprocess.run(
            [sys.executable, "-m", "pytest", TEST, "-q", "-x", "-p", "no:cacheprovider"],
            cwd=root, env=env, capture_output=True, text=True, timeout=300,
        )
        if done.returncode == 1:
            failed = [line for line in done.stdout.splitlines() if line.startswith(("FAILED", "ERROR"))]
            return "CAUGHT " + (failed[0].split(" - ")[0] if failed else "(see pytest output)")
        return "SURVIVED" if done.returncode == 0 else f"DID NOT RUN (exit {done.returncode})"


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--list", action="store_true")
    args = parser.parse_args(argv)
    if args.list:
        print("\n".join(MUTANTS))
        return 0
    caught = 0
    for name, (old, new) in MUTANTS.items():
        verdict = run_mutant(name, old, new)
        caught += verdict.startswith("CAUGHT")
        print(f"{name:<30}{verdict}")
    print(f"{caught} of {len(MUTANTS)} mutants caught")
    return 0 if caught == len(MUTANTS) else 1


if __name__ == "__main__":
    sys.exit(main())
