# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors

import contextlib
import importlib
import importlib.util
import os
import sys
import types
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
SKILL = ROOT / "skills" / "sysprof"
SRC = SKILL / "src"
PATHS = [str(SRC), str(ROOT / "shared"), str(Path(__file__).parent)]


def _ours(k: str) -> bool:
    return k == "atom" or k.startswith("atom.")


def _atom_modules() -> dict:
    return {k: v for k, v in sys.modules.items() if _ours(k)}


@pytest.fixture(autouse=True, scope="module")
def sysprof_importable():
    """`import atom.sysprof` for these tests only: the other skills' tests find ATOM itself as `atom`,
    so sys.path and the `atom` modules are put back after each module."""
    saved = _atom_modules()
    for k in saved:
        del sys.modules[k]
    sys.path[:0] = PATHS
    yield
    for k in _atom_modules():
        del sys.modules[k]
    sys.modules.update(saved)
    for p in PATHS:
        sys.path.remove(p)


@pytest.fixture
def kit_run(tmp_path, monkeypatch):
    """The synthetic kit-layout run of kitrun_fixture: (run dir, point)."""
    import kitrun_fixture

    monkeypatch.delenv("ATOM_SYSPROF_OVERLAY", raising=False)
    return kitrun_fixture.build(tmp_path / "runs"), kitrun_fixture.POINT


@contextlib.contextmanager
def skill_package():
    """The skill's `atom` package (skills/sysprof/src) importable for the duration, then the
    session's own `atom` (an ATOM install the other layers' tests read) back as it was."""
    saved = {k: sys.modules.pop(k) for k in [k for k in sys.modules if _ours(k)]}
    sys.path.insert(0, str(SRC))
    importlib.invalidate_caches()
    try:
        yield
    finally:
        sys.path.remove(str(SRC))
        for k in [k for k in sys.modules if _ours(k)]:
            del sys.modules[k]
        sys.modules.update(saved)
        importlib.invalidate_caches()


@pytest.fixture
def sp():
    """The skill's src tree importable for the test (sp.load(name) imports one of its modules);
    check and catalog loaded."""
    with skill_package():
        yield types.SimpleNamespace(
            check=importlib.import_module("atom.sysprof.attach.check"),
            catalog=importlib.import_module("atom.sysprof.attach.catalog"),
            load=importlib.import_module,
        )


def _has(module: str) -> bool:
    try:
        return importlib.util.find_spec(module) is not None
    except (ImportError, ValueError):
        return False


@pytest.fixture
def tp_bin() -> str:
    """trace_processor_shell from ATOM_SYSPROF_TP_BIN, else skip the test (never a silent pass)."""
    path = os.environ.get("ATOM_SYSPROF_TP_BIN") or ""
    if not path or not os.access(path, os.X_OK):
        pytest.skip("trace_processor_shell not found (ATOM_SYSPROF_TP_BIN)")
    if not _has("perfetto"):
        pytest.skip("the perfetto Python package is not importable (PYTHONPATH)")
    return path
