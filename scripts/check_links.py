"""Check relative Markdown links and #anchors (GitHub slug rules)."""

from __future__ import annotations

import argparse
from pathlib import Path
import re
import subprocess
import sys
import urllib.error
import urllib.request

ROOT = Path(__file__).resolve().parents[1]


def slugs(path: Path) -> set[str]:
    out: set[str] = set()
    seen: dict[str, int] = {}
    in_code = False
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.startswith("```"):
            in_code = not in_code
        if in_code or not line.startswith("#"):
            continue
        text = line.lstrip("#").strip()
        slug = re.sub(r"[^\w\- ]", "", text.lower()).replace(" ", "-")
        n = seen.get(slug, 0)
        seen[slug] = n + 1
        out.add(slug if n == 0 else f"{slug}-{n}")
    return out


def _probe_external(url: str, timeout: float) -> str | None:
    for method in ("HEAD", "GET"):
        req = urllib.request.Request(
            url, method=method, headers={"User-Agent": "ufactory-mujoco-link-check/1.0"}
        )
        try:
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                if 200 <= resp.status < 400:
                    return None
                return f"HTTP {resp.status}"
        except urllib.error.HTTPError as exc:
            if method == "HEAD" and exc.code in (403, 405):
                continue
            return f"HTTP {exc.code}"
        except (urllib.error.URLError, TimeoutError, OSError) as exc:
            return str(exc.reason if hasattr(exc, "reason") else exc)
    return "unreachable"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Check Markdown links and #anchors.")
    parser.add_argument("paths", nargs="*", help="Additional Markdown files beyond git-tracked *.md")
    parser.add_argument(
        "--check-external",
        action="store_true",
        help="Probe http(s) links over the network (disabled by default)",
    )
    parser.add_argument(
        "--timeout", type=float, default=10.0, help="HTTP timeout in seconds (default: 10)"
    )
    args = parser.parse_args(sys.argv[1:] if argv is None else argv)

    tracked = subprocess.run(
        ["git", "ls-files", "*.md"],
        cwd=ROOT,
        text=True,
        capture_output=True,
        check=True,
    ).stdout.split()
    files = [f for f in tracked if (ROOT / f).is_file()]
    for extra in args.paths:
        if extra not in files:
            files.append(extra)

    bad = 0
    external: dict[str, list[str]] = {}
    for rel in files:
        path = ROOT / rel
        text = re.sub(r"```.*?```", "", path.read_text(encoding="utf-8"), flags=re.S)
        for target in re.findall(r"\]\(([^)\s]+)\)", text):
            if re.match(r"^[a-z]+://|^mailto:", target):
                if target.startswith(("http://", "https://")):
                    external.setdefault(target, []).append(rel)
                continue
            link, _, anchor = target.partition("#")
            dest = path if not link else (path.parent / link).resolve()
            if not dest.exists():
                print(f"{rel}: missing {target}")
                bad += 1
                continue
            if anchor and dest.suffix == ".md" and anchor not in slugs(dest):
                print(f"{rel}: bad anchor {target}")
                bad += 1

    if args.check_external:
        for url, sources in sorted(external.items()):
            err = _probe_external(url, args.timeout)
            if err is not None:
                print(f"{sources[0]}: unreachable {url} ({err})")
                bad += 1

    print(f"checked {len(files)} files, {bad} problems")
    return 1 if bad else 0


if __name__ == "__main__":
    raise SystemExit(main())
