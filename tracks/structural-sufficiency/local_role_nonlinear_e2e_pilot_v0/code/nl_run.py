"""Command dispatcher for the round.

Examples:
    python code/nl_run.py verify
    python code/nl_run.py prepare
    python code/nl_run.py timing
    python code/nl_run.py train --arm NL-R32-LOG
    python code/nl_run.py checks
    python code/nl_run.py analyze
    python code/nl_run.py figure
"""

from __future__ import annotations

import sys

import nl_analyze
import nl_checks
import nl_figures
import nl_prepare
import nl_train


def main(argv: list[str] | None = None) -> int:
    args = list(sys.argv[1:] if argv is None else argv)
    if not args:
        print(__doc__)
        return 2
    cmd, rest = args[0], args[1:]
    if cmd == "verify":
        return nl_train.main(["verify", *rest])
    if cmd == "prepare":
        return nl_prepare.main()
    if cmd == "timing":
        return nl_train.main(["timing", *rest])
    if cmd == "train":
        return nl_train.main(["train", *rest])
    if cmd == "checks":
        return nl_checks.main()
    if cmd == "analyze":
        return nl_analyze.main()
    if cmd == "figure":
        return nl_figures.main()
    raise SystemExit(f"unknown command {cmd}")


if __name__ == "__main__":
    raise SystemExit(main())
