"""Fail if any tracked, public-facing file contains French prose.

English is the default language of every professional artifact in this
repository: code and comments, docstrings, READMEs, technical documentation,
protocols, benchmark reports, notebooks, model cards, interfaces, commit
messages, changelogs and release notes. Private discussion elsewhere may be in
any language; what ships here is English.

This is a release acceptance gate, not a style preference. Run it before
tagging:

    python scripts/check_english.py            # tracked files
    python scripts/check_english.py --commits  # also the branch's commit subjects

Detection is deliberately conservative: accented characters that English does
not use, plus a list of French function words that have no English homograph.
"Plus", "sur", "son", "pain", "chat", "coin" and friends are excluded because
they are also English words or common identifiers.

Two escape hatches, both narrow:

* This file is never scanned. It has to spell out the very patterns it looks
  for, so scanning it made the gate fail on itself on every run.
* A line carrying the marker ``lang-gate: ignore`` is skipped. Use it for the
  rare line that must carry a French string — a test fixture, a quoted
  citation — and say why in the same comment.
"""
from __future__ import annotations

import argparse, json, re, subprocess, sys
from pathlib import Path

ACCENTS = re.compile(r"[éèêëàâäçùûüôöîïœ]", re.I)

# French function words with no English homograph. Deliberately excludes
# 'plus', 'sur', 'son', 'note', 'pas', 'tour', 'mode', 'point', 'six', 'les'
# (in 'les' as part of identifiers), and anything that appears in CLI flags.
FRENCH = re.compile(
    r"\b(pour|avec|dans|cette|nous|sans|aucun|ainsi|donc|mais|très|être|"
    r"sont|peut|doit|chaque|toutes|entre|selon|parce|lorsque|afin|depuis|"
    r"jusqu|alors|encore|toujours|jamais|beaucoup|plusieurs|quelques|"
    r"ceci|cela|celui|celle|leurs|notre|votre|vers|chez|dès|déjà)\b", re.I)

# Names and terms that legitimately carry accents.
# Proper nouns and loanwords that legitimately carry accents. Matched whole,
# so the accent itself is consumed rather than left behind.
ALLOW = re.compile(
    r"(Kabor\u00e9|Nathana\u00ebl|Wendenda|Almgren|R\u00e9nyi|Poincar\u00e9|"
    r"Schr\u00f6dinger|na\u00efve|caf\u00e9|r\u00e9sum\u00e9|Ouedraogo)", re.I)

TEXT_SUFFIXES = {".py", ".md", ".txt", ".yml", ".yaml", ".toml", ".cfg",
                 ".cu", ".cuh", ".c", ".h", ".cpp", ".sh", ".ipynb"}

# Per-line opt-out, for the rare line that must carry a French string.
PRAGMA = "lang-gate: ignore"

# This checker is excluded from its own scan: it has to spell out the patterns
# it searches for, so including it made every run fail on this file alone.
SELF = Path(__file__).resolve()


def tracked_files() -> list[Path]:
    out = subprocess.run(["git", "ls-files"], capture_output=True, text=True).stdout
    files = []
    for p in out.split("\n"):
        if not p or Path(p).suffix not in TEXT_SUFFIXES:
            continue
        path = Path(p)
        try:
            if path.resolve() == SELF:
                continue
        except OSError:
            pass
        files.append(path)
    return files


def notebook_text(path: Path) -> list[tuple[int, str]]:
    """Source cells and markdown only — never cell outputs, which hold base64."""
    try:
        doc = json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        return []
    lines = []
    for i, cell in enumerate(doc.get("cells", [])):
        for line in cell.get("source", []):
            lines.append((i, line))
    return lines


def scan(path: Path) -> list[str]:
    hits = []
    if path.suffix == ".ipynb":
        items = [(f"cell {i}", line) for i, line in notebook_text(path)]
    else:
        try:
            items = [(str(n), l) for n, l in
                     enumerate(path.read_text(encoding="utf-8").splitlines(), 1)]
        except Exception:
            return []
    for where, line in items:
        if PRAGMA in line:
            continue
        stripped = ALLOW.sub("", line)
        if ACCENTS.search(stripped):
            hits.append(f"{path}:{where}: accented character — {line.strip()[:80]}")
        elif FRENCH.search(stripped):
            hits.append(f"{path}:{where}: French word — {line.strip()[:80]}")
    return hits


def scan_commits(base: str = "main") -> list[str]:
    out = subprocess.run(["git", "log", "--format=%s%n%b", f"{base}..HEAD"],
                         capture_output=True, text=True).stdout
    hits = []
    for n, line in enumerate(out.splitlines(), 1):
        s = ALLOW.sub("", line)
        if ACCENTS.search(s) or FRENCH.search(s):
            hits.append(f"commit text line {n}: {line.strip()[:80]}")
    return hits


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--commits", action="store_true",
                    help="also scan commit subjects and bodies on this branch")
    ap.add_argument("--base", default="main")
    args = ap.parse_args(argv)

    hits: list[str] = []
    files = tracked_files()
    for f in files:
        hits.extend(scan(f))
    if args.commits:
        hits.extend(scan_commits(args.base))

    print(f"language gate: scanned {len(files)} tracked text files"
          + (" and this branch's commit messages" if args.commits else ""))
    if hits:
        print(f"\n{len(hits)} item(s) need translating:\n")
        for h in hits:
            print("  " + h)
        print("\nFAIL — English is required for every public-facing artifact.")
        return 1
    print("PASS — no French prose found.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
