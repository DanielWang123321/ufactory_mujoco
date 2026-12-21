"""Check relative Markdown links, HTML img/a links, repo GitHub URLs, exact case, and #anchors."""

from __future__ import annotations

import argparse
import os
from pathlib import Path
import re
import subprocess
import sys
import urllib.error
import urllib.parse
import urllib.request

ROOT = Path(__file__).resolve().parents[1]

_REPO_BLOB_RE = re.compile(
    r"^https://github\.com/DanielWang123321/ufactory_mujoco/(?:blob|tree|raw)/master/(.+)$"
)
_REPO_RAW_RE = re.compile(
    r"^https://raw\.githubusercontent\.com/DanielWang123321/ufactory_mujoco/master/(.+)$"
)
_REPO_ANY_BLOB_RE = re.compile(
    r"^https://github\.com/DanielWang123321/ufactory_mujoco/(?:blob|tree|raw)/([^/]+)/(.+)$"
)
_REPO_ANY_RAW_RE = re.compile(
    r"^https://raw\.githubusercontent\.com/DanielWang123321/ufactory_mujoco/([^/]+)/(.+)$"
)


def slugs(path: Path) -> set[str]:
    """Extract GitHub-style heading anchors from a Markdown file."""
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


def _map_repo_url_to_rel(url: str) -> tuple[str, str] | None:
    """Map repo GitHub/raw master URLs to ``(repo_relative_path, anchor)`` or None."""
    m = _REPO_BLOB_RE.match(url) or _REPO_RAW_RE.match(url)
    if m is None:
        return None
    tail = m.group(1)
    path_and_query, _, anchor = tail.partition("#")
    rel_raw = path_and_query.split("?", 1)[0]
    rel_path = urllib.parse.unquote(rel_raw).lstrip("/")
    return rel_path, urllib.parse.unquote(anchor)


def _exists_exact_case(dest: Path, root: Path) -> bool:
    """Return True if ``dest`` exists and every component inside ``root`` matches exact casing."""
    if not dest.exists():
        return False
    root_resolved = root.resolve()
    try:
        rel = dest.relative_to(root_resolved)
    except ValueError:
        return True
    cur = root_resolved
    for part in rel.parts:
        if not cur.is_dir():
            return False
        names = {entry.name for entry in os.scandir(cur)}
        if part not in names:
            return False
        cur = cur / part
    return True


def _extract_targets(text: str) -> list[str]:
    """Extract Markdown links, HTML ``<img src>``, and HTML ``<a href>`` targets outside fenced code."""
    stripped = re.sub(r"```.*?```", "", text, flags=re.S)
    targets = list(re.findall(r"\]\(([^)\s]+)\)", stripped))
    targets.extend(m.group(2) for m in re.finditer(r"<img\b[^>]*\bsrc=([\"'])([^\"']+)\1", stripped, flags=re.I))
    targets.extend(m.group(2) for m in re.finditer(r"<a\b[^>]*\bhref=([\"'])([^\"']+)\1", stripped, flags=re.I))
    return targets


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


def check_files(
    files: list[str],
    *,
    root: Path | None = None,
    check_external: bool = False,
    timeout: float = 10.0,
) -> tuple[int, list[str]]:
    """Validate links across ``files`` relative to ``root``; return ``(problem_count, messages)``."""
    base_root = (ROOT if root is None else root).resolve()
    messages: list[str] = []
    external: dict[str, list[str]] = {}

    for rel in files:
        path = (base_root / rel).resolve()
        targets = _extract_targets(path.read_text(encoding="utf-8"))
        for target in targets:
            if re.match(r"^[a-zA-Z][a-zA-Z0-9+.-]*:", target):
                if target.startswith(("http://", "https://")):
                    mapped = _map_repo_url_to_rel(target)
                    if mapped is None:
                        other_ref = _REPO_ANY_BLOB_RE.match(target) or _REPO_ANY_RAW_RE.match(target)
                        if other_ref is not None:
                            messages.append(f"{rel}: non-master repo ref {other_ref.group(1)!r} in {target}")
                            continue
                        external.setdefault(target, []).append(rel)
                        continue
                    repo_rel, anchor = mapped
                    if not repo_rel:
                        messages.append(f"{rel}: missing {target}")
                        continue
                    dest = Path(os.path.normpath(base_root / repo_rel))
                    if not dest.is_relative_to(base_root) or not _exists_exact_case(dest, base_root):
                        messages.append(f"{rel}: missing {target}")
                        continue
                    if anchor and dest.suffix.lower() == ".md" and anchor not in slugs(dest):
                        messages.append(f"{rel}: bad anchor {target}")
                continue

            link, _, anchor = target.partition("#")
            if link.startswith("/"):
                messages.append(f"{rel}: missing {target}")
                continue
            dest = path if not link else Path(os.path.normpath(path.parent / urllib.parse.unquote(link)))
            if not dest.is_relative_to(base_root) or not _exists_exact_case(dest, base_root):
                messages.append(f"{rel}: missing {target}")
                continue
            if anchor and dest.suffix.lower() == ".md" and urllib.parse.unquote(anchor) not in slugs(dest):
                messages.append(f"{rel}: bad anchor {target}")

    if check_external:
        for url, sources in sorted(external.items()):
            err = _probe_external(url, timeout)
            if err is not None:
                messages.append(f"{sources[0]}: unreachable {url} ({err})")

    return len(messages), messages


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Check Markdown and HTML links, images, and #anchors.")
    parser.add_argument("paths", nargs="*", help="Additional Markdown files beyond git-tracked *.md")
    parser.add_argument(
        "--check-external",
        action="store_true",
        help="Probe non-repository http(s) links over the network (disabled by default)",
    )
    parser.add_argument(
        "--timeout", type=float, default=10.0, help="HTTP timeout in seconds (default: 10)"
    )
    args = parser.parse_args(sys.argv[1:] if argv is None else argv)

    base_root = ROOT.resolve()
    tracked = subprocess.run(
        ["git", "ls-files", "*.md"],
        cwd=base_root,
        text=True,
        capture_output=True,
        check=True,
    ).stdout.split()
    files = [f for f in tracked if (base_root / f).is_file()]
    for extra in args.paths:
        if extra not in files:
            files.append(extra)

    bad, messages = check_files(
        files,
        root=base_root,
        check_external=args.check_external,
        timeout=args.timeout,
    )
    for msg in messages:
        print(msg)
    print(f"checked {len(files)} files, {bad} problems")
    return 1 if bad else 0


if __name__ == "__main__":
    raise SystemExit(main())
