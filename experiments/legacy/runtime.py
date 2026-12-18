"""Input bindings shared by the two validation-only historical baselines."""

import hashlib
import os
from pathlib import Path
import re


def reviewed_sources():
    path = Path(os.environ["CHOIRTRACE_LEGACY_SRC"])
    if not path.is_absolute() or not path.is_dir() or path.resolve() != path:
        raise ValueError("Expected the absolute path to reviewed legacy sources")
    for name in ("inference.py", "config.yaml"):
        f = path / name
        if not f.is_file() or f.is_symlink():
            raise ValueError("Missing local legacy dependency " + name)
    return path


def pin(name):
    digest = os.environ["CHOIRTRACE_" + name + "_SHA256"].lower()
    if not re.fullmatch(r"[a-f0-9]{64}", digest):
        raise ValueError("Missing or invalid reference digest for " + name)
    return digest


def model_arguments(name):
    file = Path(os.environ["CHOIRTRACE_" + name])
    if not file.is_absolute() or not file.is_file():
        raise ValueError("Supply a local checkpoint for " + name)
    return file, pin(name)


def source_id(src, cfg, runner):
    h = hashlib.sha256()
    for p in [Path(__file__), runner, cfg, src / "config.yaml", *sorted(src.glob("*.py"))]:
        h.update(p.name.encode("utf-8") + b"\0" + hashlib.sha256(p.read_bytes()).digest())
    return h.hexdigest()


def load_inference(src):
    """Load the operator's reviewed transcriber without shadowing ChoirTrace inference."""
    from importlib.util import spec_from_file_location, module_from_spec
    import sys

    sys.path.insert(0, str(src))
    spec = spec_from_file_location("legacy_transcriber", src / "inference.py")
    module = module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module
