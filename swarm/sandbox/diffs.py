"""Pure-Python unified-diff parser and atomic applier (no git dependency).

Safety: paths must be relative, free of `..`/drive letters, and outside `.git`. Hunk context is
verified against the file; a hunk may drift (fuzz by offset) but never applies to mismatched text.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from pathlib import Path, PurePosixPath


class DiffError(ValueError):
    pass


@dataclass
class Hunk:
    old_start: int
    old_len: int
    new_len: int
    lines: list[tuple[str, str]] = field(default_factory=list)  # (' ' | '+' | '-', text)
    new_no_newline: bool = False

    @property
    def old_lines(self) -> list[str]:
        return [t for k, t in self.lines if k in " -"]

    @property
    def new_lines(self) -> list[str]:
        return [t for k, t in self.lines if k in " +"]


@dataclass
class FilePatch:
    old_path: str | None  # None => file is created
    new_path: str | None  # None => file is deleted
    hunks: list[Hunk] = field(default_factory=list)

    @property
    def paths(self) -> list[str]:
        return [p for p in (self.old_path, self.new_path) if p]

    @property
    def added_lines(self) -> list[str]:
        return [t for h in self.hunks for k, t in h.lines if k == "+"]


_HUNK = re.compile(r"^@@ -(\d+)(?:,(\d+))? \+(\d+)(?:,(\d+))? @@")


def _clean_path(raw: str) -> str | None:
    raw = raw.split("\t")[0].strip().strip('"')
    if raw == "/dev/null":
        return None
    if raw.startswith(("a/", "b/")):
        raw = raw[2:]
    p = PurePosixPath(raw.replace("\\", "/"))
    if not raw or p.is_absolute() or ".." in p.parts or ":" in p.parts[0] or ".git" in p.parts:
        raise DiffError(f"unsafe path in diff: {raw!r}")
    return str(p)


def parse_unified_diff(text: str) -> list[FilePatch]:
    lines = text.replace("\r\n", "\n").split("\n")
    patches: list[FilePatch] = []
    i = 0
    while i < len(lines):
        if lines[i].startswith("--- ") and i + 1 < len(lines) and lines[i + 1].startswith("+++ "):
            patch = FilePatch(_clean_path(lines[i][4:]), _clean_path(lines[i + 1][4:]))
            i += 2
            while i < len(lines) and (m := _HUNK.match(lines[i])):
                old_len = int(m.group(2) if m.group(2) is not None else 1)
                new_len = int(m.group(4) if m.group(4) is not None else 1)
                hunk = Hunk(int(m.group(1)), old_len, new_len)
                i += 1
                o = n = 0
                while (o < old_len or n < new_len) and i < len(lines):
                    ln = lines[i]
                    kind, body = (ln[:1] or " "), ln[1:]
                    if ln.startswith("\\"):
                        i += 1
                        continue
                    if kind not in " +-":
                        raise DiffError(f"bad hunk line: {ln!r}")
                    hunk.lines.append((kind, body))
                    o += kind in " -"
                    n += kind in " +"
                    i += 1
                if o != old_len or n != new_len:
                    raise DiffError("hunk line counts do not match header")
                if i < len(lines) and lines[i].startswith("\\"):
                    hunk.new_no_newline = bool(hunk.lines) and hunk.lines[-1][0] in " +"
                    i += 1
                patch.hunks.append(hunk)
            if not patch.hunks:
                raise DiffError(f"no hunks for {patch.new_path or patch.old_path}")
            patches.append(patch)
        else:
            i += 1
    if not patches:
        raise DiffError("no file patches found")
    return patches


def _find(lines: list[str], old: list[str], expect: int) -> int:
    if not old:
        return min(max(expect, 0), len(lines))
    hits = [s for s in range(len(lines) - len(old) + 1) if lines[s : s + len(old)] == old]
    if not hits:
        raise DiffError("hunk context does not match file")
    return min(hits, key=lambda s: abs(s - expect))


def _apply_hunks(content: str, patch: FilePatch) -> str:
    ends_nl = content.endswith("\n") or content == ""
    lines = content.split("\n")
    if content.endswith("\n"):
        lines.pop()
    if content == "":
        lines = []
    delta = 0
    for h in patch.hunks:
        expect = max(h.old_start - 1, 0) + delta if h.old_len else h.old_start + delta
        at = _find(lines, h.old_lines, expect)
        lines[at : at + len(h.old_lines)] = h.new_lines
        delta += len(h.new_lines) - len(h.old_lines)
        touches_end = at + len(h.new_lines) >= len(lines)
        if touches_end:
            ends_nl = not h.new_no_newline
    return "\n".join(lines) + ("\n" if ends_nl and lines else "")


def apply_patches(root: Path, patches: list[FilePatch]) -> list[str]:
    """Apply all patches under `root` atomically (all-or-nothing). Returns touched paths."""
    root = root.resolve()
    writes: dict[Path, str | None] = {}

    def target(rel: str) -> Path:
        p = (root / rel).resolve()
        if root not in p.parents:
            raise DiffError(f"path escapes repository: {rel}")
        return p

    for patch in patches:
        if patch.old_path is None:
            assert patch.new_path is not None
            dst = target(patch.new_path)
            if dst.exists() or dst in writes:
                raise DiffError(f"cannot create existing file {patch.new_path}")
            writes[dst] = _apply_hunks("", patch)
            continue
        src = target(patch.old_path)
        cur = writes.get(src)
        if cur is None:
            if not src.is_file():
                raise DiffError(f"file to patch not found: {patch.old_path}")
            cur = src.read_bytes().decode("utf-8")
        crlf = "\r\n" in cur
        new = _apply_hunks(cur.replace("\r\n", "\n"), patch)
        if crlf:
            new = new.replace("\n", "\r\n")
        if patch.new_path is None:
            if new.strip():  # deletion must remove all content
                raise DiffError(f"deletion of {patch.old_path} leaves content")
            writes[src] = None
        else:
            dst = target(patch.new_path)
            if dst != src:
                writes[src] = None
            writes[dst] = new
    for path, content in writes.items():
        if content is None:
            path.unlink(missing_ok=True)
        else:
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(content.encode("utf-8"))
    return sorted(str(p.relative_to(root)).replace("\\", "/") for p in writes)
