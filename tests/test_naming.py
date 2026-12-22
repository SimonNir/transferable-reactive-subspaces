"""The method has one name: TRS. No file name or content may use a former one."""
import re
from pathlib import Path

import numpy as np

ROOT = Path(__file__).parents[1]
# Built from pieces so that this file does not match itself.
FORMER = ["i" + "rs", "intrin" + "sic", "si" + "sp", "stiffness[-_ ]informed"]
PATTERN = re.compile(r"(?<![A-Za-z])(?:" + "|".join(FORMER) + r")(?![A-Za-z])", re.IGNORECASE)
SKIP_DIRS = {".git", "__pycache__", ".pytest_cache", "private", "build", "dist", "run", ".venv"}
BINARY = {".png", ".jpg", ".pdf", ".pyc"}                      # compressed: names are checked, bytes are not


def repository_files():
    for path in sorted(ROOT.rglob("*")):
        parts = path.relative_to(ROOT).parts
        if path.is_file() and not any(p in SKIP_DIRS or p.endswith(".egg-info") for p in parts):
            yield path


def text_of(path):
    if path.suffix == ".npz":
        with np.load(path) as z:
            return "\n".join([*z.files, *(str(v) for k in z.files if z[k].dtype.kind in "US"
                                          for v in z[k].ravel())])
    if path.suffix in BINARY:
        return ""
    return path.read_text(encoding="latin-1")


def test_pattern_is_word_bounded():
    assert PATTERN.search("run_" + FORMER[2] + ".sh") and PATTERN.search(FORMER[0].upper() + " basis")
    assert not PATTERN.search("first stairs")


def test_no_former_names():
    hits = []
    for path in repository_files():
        name = str(path.relative_to(ROOT))
        if PATTERN.search(name):
            hits.append(f"{name}: file name")
        for number, line in enumerate(text_of(path).splitlines(), 1):
            if PATTERN.search(line):
                hits.append(f"{name}:{number}: {line.strip()[:80]}")
    assert not hits, "\n".join(hits[:50])
