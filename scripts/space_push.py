"""Deploy v2 into the existing HF Space, and keep v1 recoverable (docs/designs/publish_demo.md §8).

    uv run python scripts/space_push.py backup-v1   # tag the Space's current commit v1-final + local snapshot
    uv run python scripts/space_push.py push [--dry-run]
    uv run python scripts/space_push.py restore-v1  # print the git reset that brings v1 back

``push`` writes ONE commit: the app files, ``space/README.md`` as the Space's ``README.md`` (it holds
the ``sdk: docker`` front matter), with option 2 the default store (``<data>/default/<default_store>``,
as ``data/default/...``: the image copies it), and deletions of every Space file outside that set.
``backup-v1`` refuses to run twice with a different commit, and ``push`` refuses to run before it.
Needs ``HF_TOKEN`` (a write token) in the environment or ``.env``.
"""

from __future__ import annotations

import argparse
import fnmatch
import subprocess
from pathlib import Path

from satfinder.config import REPO_ROOT, data_dir
from satfinder.deploy import load_hf_token

SPACE = "marco-willi/sat-finder"
TAG = "v1-final"
INCLUDE = [
    "Dockerfile",
    "pyproject.toml",
    "uv.lock",
    "app.py",
    "src/**",
    "static/**",
    "configs/deploy.yaml",
    "configs/presets/**",
    "configs/regions/**",
]
EXCLUDE = ["**/__pycache__/**", "*.pyc", "static/tiles*/**", "src/satfinder/v1/**"]


def local_files() -> list[str]:
    tracked = subprocess.run(
        ["git", "ls-files", "--cached", "--others", "--exclude-standard"],
        cwd=REPO_ROOT, capture_output=True, text=True, check=True,
    ).stdout.split()  # fmt: skip
    keep = [
        f for f in tracked
        if any(fnmatch.fnmatch(f, p) for p in INCLUDE)
        and not any(fnmatch.fnmatch(f, p) for p in EXCLUDE)
        and (REPO_ROOT / f).is_file()
    ]  # fmt: skip
    # the viewer's local OpenSeadragon copy is gitignored; the page falls back to the CDN without it
    return sorted(keep)


def default_store_files() -> dict[str, Path]:
    """Option 2: the default store's files, at ``data/default/<default_store>/...`` in the Space repo
    (the Dockerfile copies ``data/default/``). Without option 2 only a placeholder keeps the directory."""
    from satfinder.deploy import load_deploy

    cfg = load_deploy()
    if not cfg.option2:
        return {"data/default/README.md": REPO_ROOT / "space" / "default_README.md"}
    root = data_dir() / "default" / str(cfg.default_store)
    if not (root / "schema.json").exists():
        raise SystemExit(
            f"{root} missing: run `make default-store` first (deploy.yaml has option 2)"
        )
    return {
        f"data/default/{cfg.default_store}/{f.relative_to(root).as_posix()}": f
        for f in sorted(root.rglob("*"))
        if f.is_file()
    }


def backup(api, space: str) -> None:
    snap = data_dir() / "v1_space"
    refs = api.list_repo_refs(space, repo_type="space")
    head = api.space_info(space).sha
    tags = {t.name: t.target_commit for t in refs.tags}
    if TAG in tags:
        print(f"{TAG} already at {tags[TAG][:8]} (head {head[:8]})")
    else:
        api.create_tag(space, tag=TAG, revision=head, repo_type="space",
                       tag_message="v1 before the v2 deploy")  # fmt: skip
        print(f"tagged {space}@{head[:8]} as {TAG}")
    from huggingface_hub import snapshot_download

    snapshot_download(space, repo_type="space", revision=TAG, local_dir=snap)
    n = sum(1 for f in snap.rglob("*") if f.is_file() and ".cache" not in f.parts)
    print(f"snapshot of {TAG}: {n} files in {snap}")


def commit_tree(api, space: str, files: dict[str, Path], message: str, dry: bool) -> None:
    """One commit that makes the Space hold exactly ``files`` (path in repo -> local file)."""
    from huggingface_hub import CommitOperationAdd, CommitOperationDelete

    remote = set(api.list_repo_files(space, repo_type="space"))
    keep = {".gitattributes"}  # LFS rules of the repo
    ops: list = [
        CommitOperationAdd(path_in_repo=k, path_or_fileobj=str(v)) for k, v in files.items()
    ]
    ops += [CommitOperationDelete(path_in_repo=f) for f in sorted(remote - files.keys() - keep)]
    n_del = len(ops) - len(files)
    print(f"{space}: {len(files)} files up, {n_del} deleted — {message}")
    if dry:
        for k in sorted(files):
            print("  +", k)
        return
    info = api.create_commit(space, operations=ops, commit_message=message, repo_type="space")
    print("commit:", info.oid)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("action", choices=["backup-v1", "push", "restore-v1"])
    ap.add_argument("--space", default=SPACE)
    ap.add_argument("--dry-run", action="store_true")
    a = ap.parse_args()
    load_hf_token()
    from huggingface_hub import HfApi

    api = HfApi()
    if a.action == "backup-v1":
        backup(api, a.space)
        return
    if a.action == "push":
        tags = {t.name for t in api.list_repo_refs(a.space, repo_type="space").tags}
        if TAG not in tags and not a.dry_run:
            raise SystemExit(f"run `backup-v1` first: {a.space} has no {TAG} tag")
        files = {f: REPO_ROOT / f for f in local_files()}
        files["README.md"] = REPO_ROOT / "space" / "README.md"
        files.update(default_store_files())
        rev = subprocess.run(["git", "rev-parse", "--short", "HEAD"], cwd=REPO_ROOT,
                             capture_output=True, text=True).stdout.strip()  # fmt: skip
        dirty = subprocess.run(["git", "status", "--porcelain"], cwd=REPO_ROOT,
                               capture_output=True, text=True).stdout.strip()  # fmt: skip
        what = f"{rev or 'no commit'}{' + uncommitted changes' if dirty else ''}"
        commit_tree(api, a.space, files, f"deploy v2 ({what})", a.dry_run)
        return
    restore(api, a.space, a.dry_run)


def restore(api, space: str, dry: bool) -> None:
    """Print how to make the Space exactly ``v1-final`` again (a git reset; not run from here).

    A commit cannot do it: the Space repo is capped at 1 GB and HF counts every file a commit brings
    in, even server-side copies of objects already in the history; v1 holds a 684.6 MB file
    (refused on 2026-11-06). A force-push of ``main`` to the tagged commit uploads nothing."""
    sha = next(
        t.target_commit for t in api.list_repo_refs(space, repo_type="space").tags if t.name == TAG
    )
    print(f"""To reset {space} to {TAG} ({sha[:8]}); this drops every commit after it on main:

    GIT_LFS_SKIP_SMUDGE=1 git clone https://huggingface.co/spaces/{space} /tmp/v1_reset
    cd /tmp/v1_reset && git push --force origin {sha}:refs/heads/main

(authenticate with an HF write token as the git password). Not tested whether HF accepts it.""")


if __name__ == "__main__":
    main()
