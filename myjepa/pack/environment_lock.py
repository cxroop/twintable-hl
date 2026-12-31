"""Pin a set of ordinary files and complete directories, and verify a relocated copy."""
import argparse
import hashlib
import json
import sys
from pathlib import Path


def digest(path):
    h = hashlib.sha256()
    with path.open("rb") as src:
        for block in iter(lambda: src.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def inventory(root, targets):
    files, dirs = {}, set()

    def visit(path):
        key = path.relative_to(root).as_posix()
        if path.is_symlink():
            raise ValueError(f"symbolic link: {key}")
        if path.is_dir():
            dirs.add(key)
            for child in path.iterdir():
                visit(child)
        elif path.is_file():
            files[key] = digest(path)
        else:
            raise ValueError(f"missing or special file: {key}")

    if not isinstance(targets, list) or not targets:
        raise ValueError("empty selection")
    for name in targets:
        rel = Path(name)
        if not name or rel.is_absolute() or ".." in rel.parts:
            raise ValueError("use relative paths below root")
        path = root
        for part in rel.parts:
            path = path / part
            if path.is_symlink():
                raise ValueError(f"symbolic link: {name}")
        visit(path)
    if not files:
        raise ValueError("no files selected")
    return dict(version=1, targets=sorted(set(targets)), directories=sorted(dirs), files=files)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    sub = ap.add_subparsers(dest="operation", required=True)
    for mode in ("create", "verify"):
        cmd = sub.add_parser(mode)
        cmd.add_argument("root", type=Path)
        cmd.add_argument("manifest", type=Path)
        if mode == "create":
            cmd.add_argument("targets", nargs="+")
        else:
            cmd.add_argument("--sha256", required=True)
    args = ap.parse_args()
    root, manifest = args.root, args.manifest
    if root.is_symlink() or not root.is_dir():
        ap.error("root must be a directory, not a link")
    root = root.resolve(strict=True)
    if manifest.is_symlink() or root in manifest.resolve().parents or root == manifest.resolve():
        ap.error("keep manifest outside root, without symlinks")
    if args.operation == "create":
        data = inventory(root, args.targets)
        raw = (json.dumps(data, sort_keys=True, indent=2) + "\n").encode()
        with manifest.open("xb") as out:
            out.write(raw)
    else:
        if not manifest.is_file():
            ap.error("missing manifest")
        raw = manifest.read_bytes()
        if hashlib.sha256(raw).hexdigest() != args.sha256:
            ap.error("untrusted manifest")
        data = json.loads(raw)
        if inventory(root, data["targets"]) != data:
            ap.error("locked environment changed")
    print(json.dumps(dict(sha256=hashlib.sha256(raw).hexdigest(), files=len(data["files"]))))


if __name__ == "__main__":
    try:
        main()
    except (OSError, ValueError, KeyError, TypeError, RuntimeError) as err:
        sys.exit(f"environment lock: {err}")
