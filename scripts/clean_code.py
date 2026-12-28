"""Is the code that prints the results the code of the last commit? No model call, no key.

A report names the commit it ran from. A script edited since then, or a new file beside it, could
print other figures under that commit's name. The scripts that print results of the evaluation run
ask gap() first and refuse when it gives a reason. Files elsewhere, such as a report's own JSON,
do not count.
"""

from __future__ import annotations

import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
FOLDERS = ("scripts", "icfr_agent_evals")


def gap(root: Path = ROOT) -> str | None:
    """Why the files under FOLDERS are not those of the last commit, new files included, else None."""
    got = subprocess.run(["git", "-C", str(root), "status", "--porcelain", "-z", "--no-renames", "--untracked-files=all",
                          "--", *FOLDERS], capture_output=True)
    if got.returncode != 0:
        return "git cannot say whether the code is the committed code"
    changed = sorted(line[3:] for line in got.stdout.decode("utf-8", "replace").split("\0") if line)
    if not changed:
        return None
    more = f" and {len(changed) - 3} more" if len(changed) > 3 else ""
    return (f"the code is not that of the last commit: {', '.join(changed[:3])}{more}. Commit the change or put the file "
            "back, then run again")
