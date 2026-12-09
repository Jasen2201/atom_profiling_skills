# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors

"""SKILL.md and recipes.md stay in step with the code: every profile command, spec key, status key and engine
metric they must name, the ATOM PRs by number, and the plugin's registration of the skill."""

import json
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
SKILL = ROOT / "skills" / "sysprof"
DOC = (SKILL / "SKILL.md").read_text()
RECIPES = (SKILL / "recipes.md").read_text()


def _section(title: str) -> str:
    return RECIPES.split(f"\n## {title}")[1].split("\n## ")[0]


def test_skill_md_names_every_profile_command():
    src = (SKILL / "src/atom/sysprof/harness/cli.py").read_text()
    cmds = set(re.findall(r'sub\.add_parser\("([a-z-]+)"', src))
    loop = re.search(r"for name in \(([^)]*)\):\n\s+p = sub\.add_parser\(name\)", src)
    cmds |= set(re.findall(r'"([a-z-]+)"', loop.group(1)))
    assert cmds >= {"init", "env", "plan", "check", "run", "observe", "resume", "status", "down", "analyze"}
    assert not [c for c in sorted(cmds) if f"profile {c}" not in DOC]


def test_recipes_name_every_spec_key():
    from atom.sysprof.harness import spec

    sec = _section("1. The spec")
    missing = [f"[{t}] {k}" for t, keys in spec.DEFAULTS.items() for k in keys if f"`{k}`" not in sec]
    missing += [f"[[{t}]] {k}" for t, keys in spec.KEYS.items() for k in sorted(keys) if f"`{k}`" not in sec]
    assert not missing
    assert not [f for f in spec.FORCED if f"`{f}`" not in sec]  # the flags the harness refuses in [load]


def test_every_status_key_and_text_is_documented():
    from atom.sysprof import coverage, verdict

    keys = {k for k in coverage.FAMILY_KEY.values() if k} | {"M-CEIL", "M-PUB", "M-NA"}
    table = _section("5. Statuses")
    assert not [k for k in sorted(keys) if f"| {k} |" not in table]
    assert not [k for k in sorted(keys) if k not in DOC]
    for text in (coverage.CAUSE_SKILL, verdict.M_CEIL, verdict.STORE_PUB.format(what="<field>")):
        assert text in table, text
    assert f"({coverage.ENGINE_CHANGE}); {coverage.CAUSE_SKILL}" in table
    assert coverage.TP_UNMEASURED.split(" (an ATOM build")[0] in table  # the absent tracepoints' status


def test_the_docs_name_each_engine_metric_and_the_prs():
    from atom.sysprof import coverage

    metrics = [m for ms, change, _ in coverage.ENGINE.values() if change == coverage.ENGINE_CHANGE for m in ms]
    assert len(metrics) == 7 and coverage.ENGINE_CHANGE == "ROCm/ATOM#4369 (open)"
    assert not [m for m in metrics if m not in _section("6. What each analysis needs")]
    for text in (DOC, RECIPES):
        flat = " ".join(text.split())
        assert "ROCm/ATOM#4348 (open)" in flat and "ROCm/ATOM#4369 (open)" in flat


def test_the_overlay_example_is_neutral_and_names_only_the_modules_slots():
    from atom.sysprof import capacity

    sec = _section("14. Site overlay")
    flat = " ".join(sec.split())
    assert "ships no overlay content" in flat and "made-up names" in flat
    assert not [g for g in capacity.LAUNCHER_GROUPS["owners_autosized"] if f"`{g}`" not in sec]
    shipped = (SKILL / "src/atom/sysprof/sql/atom_overlay/patterns.sql").read_text()
    assert "WHERE 0;" in shipped  # the shipped package holds no rows


def test_the_plugin_registers_every_skill_by_its_name():
    (plugin,) = json.loads((ROOT / ".claude-plugin" / "marketplace.json").read_text())["plugins"]
    assert "./skills/sysprof" in plugin["skills"] and plugin["source"] == "./"
    for rel in plugin["skills"]:
        front = (ROOT / rel / "SKILL.md").read_text().split("---\n")[1]
        assert re.search(r"^name: [a-z-]+$", front, re.M) and re.search(r"^description: \".+\"$", front, re.M), rel
    name = re.search(r"^name: (.+)$", DOC.split("---\n")[1], re.M).group(1)
    assert name == "atom-system-profile" and f"`{name}` (`skills/sysprof`)" in (ROOT / "README.md").read_text()
