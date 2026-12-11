#!/usr/bin/env python3
"""Create leakage-safe Freshness44 split manifests (Phase 11)."""

from __future__ import annotations

import json
import sys

from foodguard.freshness44_splits import DEFAULT_OUTPUT_DIR, create_splits


def main() -> int:
    try:
        validation = create_splits(DEFAULT_OUTPUT_DIR, verify_readable=True, run_phash_validation=True)
    except ValueError as exc:
        print(exc, file=sys.stderr)
        return 1
    print(json.dumps({"output": str(DEFAULT_OUTPUT_DIR), "validation": validation}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())