# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Load one digest on all ranks, or return to native behavior."""

import argparse
import json
from pathlib import Path

from .restart import command


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", required=True, type=Path)
    parser.add_argument("target", choices=("gpu", "store", "idle", "planner", "graph"))
    parser.add_argument("key", nargs="?", default="status")
    args = parser.parse_args()
    print(json.dumps(command(args.root, dict(target=args.target, key=args.key))))


if __name__ == "__main__":
    main()
