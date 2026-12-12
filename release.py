#!/usr/bin/env python3
"""Interactive release script for Padong: bumps version across metadata files and pushes git tag."""
from datetime import date
from pathlib import Path
import re
import subprocess
import sys

ROOT = Path(__file__).resolve().parent
VERSION_FILES = [
    "pyproject.toml",
    "padong/__init__.py",
    "CITATION.cff",
    ".zenodo.json",
    "README.md",
]
SEMVER_RE = re.compile(r"^\d+\.\d+\.\d+(?:[-+][0-9A-Za-z.-]+)?$")


def detect_current_version() -> str:
    init_file = ROOT / "padong/__init__.py"
    if init_file.exists():
        m = re.search(r'__version__\s*=\s*["\']([^"\']+)["\']', init_file.read_text())
        if m:
            return m.group(1)
    pyproject = ROOT / "pyproject.toml"
    if pyproject.exists():
        m = re.search(r'version\s*=\s*["\']([^"\']+)["\']', pyproject.read_text())
        if m:
            return m.group(1)
    return "0.1.3"


def run(cmd: list[str]) -> None:
    print(f"$ {' '.join(cmd)}")
    subprocess.run(cmd, cwd=ROOT, check=True)


def main() -> None:
    current = detect_current_version()
    parts = current.split(".")
    example = f"{parts[0]}.{parts[1]}.{int(parts[2]) + 1}" if len(parts) == 3 and parts[2].isdigit() else "0.1.4"

    print(f"Current Padong version: {current}")
    new_ver = input(f"Enter new version number (e.g., {example}): ").strip().lstrip("vV")

    if not SEMVER_RE.match(new_ver):
        print(f"[ERROR] Invalid version '{new_ver}'. Expected semantic version like '{example}'.")
        sys.exit(1)
    if new_ver == current:
        print(f"[ERROR] New version ({new_ver}) is identical to current version ({current}).")
        sys.exit(1)

    today = date.today().isoformat()
    updated = []
    for rel in VERSION_FILES:
        path = ROOT / rel
        if not path.exists():
            continue
        text = path.read_text()
        new_text = text.replace(current, new_ver)
        if rel == "CITATION.cff":
            new_text = re.sub(r"(date-released:\s*)\d{4}-\d{2}-\d{2}", rf"\g<1>{today}", new_text)
        if new_text != text:
            path.write_text(new_text)
            updated.append(rel)

    print(f"\nUpdated version {current} -> {new_ver} in: {', '.join(updated) if updated else '(none)'}")
    run([sys.executable, "-c", f"import padong; assert padong.__version__ == '{new_ver}', padong.__version__"])

    default_msg = f"Release v{new_ver}"
    note = input(f"Optional release summary (press Enter for '{default_msg}'): ").strip()
    commit_msg = f"{default_msg}: {note}" if note else default_msg

    confirm = input(f"\nCommit, tag 'v{new_ver}', and push to origin/main? [y/N]: ").strip().lower()
    if confirm != "y":
        print("Aborted before git commit/tag/push (file edits remain in working tree).")
        sys.exit(0)

    run(["git", "add", "-A"])
    run(["git", "commit", "-m", commit_msg])
    run(["git", "tag", "-a", f"v{new_ver}", "-m", commit_msg])
    run(["git", "push", "origin", "main", "--follow-tags"])
    print(f"\n[DONE] Released v{new_ver} to origin/main.")


if __name__ == "__main__":
    main()
