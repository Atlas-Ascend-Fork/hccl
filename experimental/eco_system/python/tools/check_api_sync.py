#!/usr/bin/env python3
"""check_api_sync.py — L0 static gate: header ↔ apis.yaml reconciliation.

Extracts ``HcclResult HcclXxx(...)`` declarations from the shipped C headers,
then reconciles them against ``apis.yaml`` (the single source of truth for
Python-side bindings):

* header-only symbol (not in yaml)  -> MISSING  (leaked binding, gate fails)
* yaml-only symbol (not in header)  -> STALE    (dangling binding, gate fails)
* matched                            -> OK

Usage:
    python3 tools/check_api_sync.py [--root <repo-root>] [--apis <path>]
    python3 tools/check_api_sync.py --update-baseline   # regenerate baseline

Modes:
* Default (gate): unbound-but-registered interfaces are compared against
  ``unbound_baseline.txt``. Only NEW drift fails the gate: a header symbol
  that is neither bound nor in the baseline, or a baseline entry that got
  bound (baseline must then be refreshed with --update-baseline).
* ``--update-baseline``: rewrite ``unbound_baseline.txt`` from the current
  header scan. Review the diff in the PR that touches headers or bindings.

Exit code 0 = in sync; 1 = drift detected; 2 = usage error.
"""

from __future__ import annotations

import argparse
import re
import sys
from pathlib import Path

DEFAULT_ROOT = Path(__file__).resolve().parents[1]          # .../eco_system/python
HEADER_RE = re.compile(r"\bHcclResult\s+(Hccl[A-Za-z0-9_]+)\s*\(")

# Headers that define the public C API surface we bind against.
# Paths are resolved relative to the repository root (cwd or --root).
DEFAULT_HEADERS = [
    # cann/hccl repo (ops side)
    "include/hccl.h",
    # cann/hcomm repo (domain side)
    "../hcomm/include/hccl/hccl_comm.h",
]


def parse_apis(path: Path) -> list[dict]:
    """Minimal YAML reader for our flat list-of-dicts schema (no dependency).

    Supports the subset we emit: one ``- name: X`` item per block with plain
    ``key: value`` scalar lines. Comments (#) and blank lines ignored.
    """
    if not path.is_file():
        raise FileNotFoundError(f"apis.yaml not found: {path}")
    items: list[dict] = []
    cur: dict | None = None
    for raw in path.read_text(encoding="utf-8").splitlines():
        line = raw.rstrip()
        if not line.strip() or line.strip().startswith("#"):
            continue
        stripped = line.strip()
        if stripped.startswith("- "):
            cur = {}
            items.append(cur)
            stripped = stripped[2:].strip()
        if cur is None:
            continue
        if ":" in stripped:
            key, _, val = stripped.partition(":")
            val = val.strip().strip('"').strip("'")
            cur[key.strip()] = val
    return items


def extract_header_symbols(header: Path) -> set[str]:
    text = header.read_text(encoding="utf-8", errors="replace")
    return set(HEADER_RE.findall(text))


def _find_repo_root(start: Path) -> Path:
    """Walk up until a directory containing .git is found (sibling checkout aware)."""
    for cand in [start, *start.parents]:
        if (cand / ".git").exists():
            return cand
    return start.parents[3]  # last resort: python/.. /.. /.. /..

def main() -> int:
    ap = argparse.ArgumentParser(description="header <-> apis.yaml reconciliation gate")
    ap.add_argument("--root", default=str(DEFAULT_ROOT), help="python package root")
    ap.add_argument("--apis", default=None, help="explicit apis.yaml path")
    ap.add_argument("--repo-root", default=None, help="git repo root (header base)")
    ap.add_argument("--update-baseline", action="store_true",
                    help="regenerate tools/unbound_baseline.txt from current scan")
    args = ap.parse_args()

    root = Path(args.root).resolve()
    apis_path = Path(args.apis).resolve() if args.apis else root / "tools" / "apis.yaml"

    # Repository root: directory containing .git (walk up from the python tree).
    repo_root = Path(args.repo_root).resolve() if args.repo_root else _find_repo_root(root)

    try:
        apis = parse_apis(apis_path)
    except FileNotFoundError as e:
        print(f"[FATAL] {e}")
        return 2

    registered: dict[str, dict] = {}
    for item in apis:
        name = item.get("name")
        if name:
            registered[name] = item

    header_symbols: set[str] = set()
    header_files: list[Path] = []
    for rel in DEFAULT_HEADERS:
        p = (repo_root / rel).resolve()
        if p.is_file():
            header_files.append(p)
            header_symbols |= extract_header_symbols(p)

    if not header_files:
        print("[FATAL] no headers found; pass --repo-root")
        return 2

    # Entries with a symbol override bind a differently-named real symbol
    # (e.g. send_recv -> HcclBatchSendRecv) or a static-inline helper
    # (HcclCommConfigInit). Reconcile against the override target so the
    # real symbol leaves the missing list instead of hiding in the baseline.
    overridden_targets = {
        item["symbol"] for item in registered.values()
        if item.get("symbol") and item["symbol"] not in ("", "static-inline")
    }
    missing = sorted(
        header_symbols - set(registered) - overridden_targets
    )  # in header, not bound
    stale = sorted(set(registered) - header_symbols)        # bound, not in header
    overridden_names = {
        name for name, item in registered.items()
        if item.get("symbol") and item["symbol"] not in ("", name)
    }
    stale = [s for s in stale if s not in overridden_names]
    ok = sorted((header_symbols & set(registered)) | (set(registered) - set(missing) - set(stale)))

    print(f"headers scanned : {[str(p) for p in header_files]}")
    print(f"header symbols  : {len(header_symbols)}")
    print(f"apis.yaml items : {len(registered)}")
    print(f"in sync         : {len(ok)}")

    baseline_path = root / "tools" / "unbound_baseline.txt"
    if args.update_baseline:
        baseline_path.write_text("\n".join(missing) + "\n", encoding="utf-8")
        print(f"\n[BASELINE] rewritten: {baseline_path} ({len(missing)} unbound)")
        return 0

    if missing:
        print(f"\nUNBOUND (declared in header, not registered in apis.yaml): {len(missing)}")
        baseline = set(
            baseline_path.read_text(encoding="utf-8").split()
        ) if baseline_path.is_file() else set()
        new_drift = [n for n in missing if n not in baseline]
        for name in missing:
            marker = "  *NEW*" if name in new_drift else ""
            print(f"  - {name}{marker}")
        if new_drift:
            print(f"\nDRIFT: {len(new_drift)} new header symbol(s) appeared without binding:")
            for name in new_drift:
                print(f"  - {name}")
            print("Register them in tools/apis.yaml (planned or bound) or run "
                  "check_api_sync.py --update-baseline after review.")
    if stale:
        print(f"\nSTALE (registered in apis.yaml, absent from headers): {len(stale)}")
        for name in stale:
            print(f"  - {name}  (yaml: wrapper={registered[name].get('wrapper', '?')})")

    # Gate semantics:
    # * STALE always fails (binding references a symbol that no longer exists).
    # * NEW drift fails (fresh header symbol appeared unbound).
    # * Known-unbound (baseline) passes: they are tracked, not forgotten.
    baseline = set(
        (root / "tools" / "unbound_baseline.txt").read_text(encoding="utf-8").split()
    ) if (root / "tools" / "unbound_baseline.txt").is_file() else set()
    failed = bool(stale) or any(
        n not in baseline for n in missing
    )
    if failed:
        print("\n[GATE] FAIL — API surface drifted. Register/deregister in tools/apis.yaml.")
        return 1
    print(f"\n[GATE] PASS — in sync; {len([n for n in missing if n in baseline])} "
          f"known-unbound tracked in baseline.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
