"""Check local 1550-raw and original Ref2VA files. Downloads require confirmation.

Run from ComfyUI with the worker Python. The default check is offline, needs
only Python 3.10+, and never loads the model. It checks sizes and small files.
Use --verify to hash existing large weights too. Run verify_single_gpu.py
separately to check the inference environment and model headers.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
import sys
from tempfile import TemporaryDirectory


# Pinned to the two download commands in the ComfyUI branch README.
REPOS = {
    "refvsr": ("TaoLiveAIGC/TaoMate-RefVSR", "06dffdc041ee5db9aa867caa725a4ac5a6c92b70", ""),
    "h3": ("MiniMaxAI/MiniMax-H3", "12253298adb81e36757eabebb81d2ba1c0cc70cc", "Ref2VA/"),
}
# Relative filename -> [byte length, Git blob ID or LFS SHA-256].
FILES = json.loads(Path(__file__).with_name("weights-1550.json").read_text(encoding="utf-8"))


def directories(root):
    root = root.expanduser().resolve()
    if (root / "ComfyUI/main.py").is_file():
        root = root / "ComfyUI"
    if not (root / "main.py").is_file():
        raise ValueError("Set --comfy-root to the ComfyUI directory containing main.py.")
    for key in ("TAOMATE_WEIGHTS", "TAOMATE_MODEL_ROOT"):
        if key in os.environ and not os.environ[key].strip():
            raise ValueError(f"{key} is empty. Unset it or supply the local model directory.")
    models = root / "models"
    pair = Path(os.getenv("TAOMATE_WEIGHTS", models / "TaoMate-RefVSR")).expanduser().resolve()
    base = Path(os.getenv("TAOMATE_MODEL_ROOT", models / "MiniMax-H3")).expanduser().resolve()
    h3 = base if base.name == "Ref2VA" else base / "Ref2VA"
    return {"refvsr": pair, "h3": h3.resolve()}


def matches(path, size, digest, verify):
    if not path.is_file() or path.stat().st_size != size:
        return False
    if len(digest) == 64:
        if not verify:
            return True
        h = hashlib.sha256()
    else:
        h = hashlib.sha1(f"blob {size}\0".encode(), usedforsecurity=False)
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(4 * 1024 * 1024), b""):
            h.update(block)
    return h.hexdigest() == digest


def inspect_files(group, folder, verify, verbose):
    needed = []
    conflicts = []
    print(f"\n{group}  {folder}")
    for name, (size, digest) in FILES[group].items():
        path = folder / name
        if path.exists() or path.is_symlink():
            if not matches(path, size, digest, verify):
                conflicts.append(name)
        elif not path.parent.resolve().is_relative_to(folder):
            conflicts.append(name)
        else:
            needed.append(name)
    if needed:
        preview = needed if verbose else needed[:5]
        more = " ... (use --verbose for all files)" if len(preview) < len(needed) else ""
        print(f"Missing ({len(needed)}): {', '.join(preview)}{more}")
    if conflicts:
        print(f"Conflict ({len(conflicts)}): {', '.join(conflicts)}")
    total = sum(FILES[group][name][0] for name in needed)
    parent = next(p for p in (folder, *folder.parents) if p.exists())
    if not parent.is_dir():
        raise ValueError(f"Expected a directory at {parent}.")
    free = shutil.disk_usage(parent).free
    print(f"Missing {total:,} bytes ({total / 1e9:.2f} GB). Free space {free / 1e9:.2f} GB.")
    if conflicts:
        print("Existing files will be preserved. Check the selected directory and revision.")
    if total > free:
        print("Insufficient free space for this group.")
    return needed, conflicts, total, free


def fetch(group, folder, names):
    from huggingface_hub import hf_hub_download

    repo, revision, prefix = REPOS[group]
    for index, name in enumerate(names, 1):
        target = folder / name
        if not target.parent.resolve().is_relative_to(folder):
            raise ValueError(f"Unexpected directory link for {target}.")
        target.parent.mkdir(parents=True, exist_ok=True)
        # Stage each file on the target disk. Hard-link only a verified, complete
        # file. If another process created the target, this fails without replacement.
        with TemporaryDirectory(prefix=".refvsr-", dir=target.parent) as tmp:
            if index == 1:
                probe = Path(tmp) / "probe"
                probe.touch()
                try:
                    os.link(probe, Path(tmp) / "link")
                except OSError as exc:
                    raise ValueError("The model filesystem must support hard links.") from exc
            print(f"[{index}/{len(names)}] Getting {prefix}{name}", flush=True)
            src = Path(hf_hub_download(
                repo_id=repo, filename=prefix + name, revision=revision, local_dir=tmp,
                endpoint="https://huggingface.co", token=False,
            ))
            if not matches(src, *FILES[group][name], verify=True):
                raise ValueError(f"Downloaded file failed verification: {name}")
            os.link(src.resolve(), target)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("--comfy-root", type=Path, default=Path.cwd(),
                        help="ComfyUI or Portable root (default: current directory)")
    parser.add_argument("--verify", action="store_true", help="Also hash existing large weight files.")
    parser.add_argument("--verbose", action="store_true", help="List every missing file.")
    parser.add_argument("--download", choices=REPOS, help="Offer to fetch only the selected group's missing files.")
    args = parser.parse_args(argv)
    folders = directories(args.comfy_root)
    group = args.download
    if not args.verify:
        print("Checking existing weights by size. Use --verify for full hashes.")
    if group is None:
        plans = [inspect_files(g, path, args.verify, args.verbose) for g, path in folders.items()]
        if any(missing or conflicts for missing, conflicts, _, _ in plans):
            print("\nOffline check only. Reuse original Ref2VA via TAOMATE_MODEL_ROOT "
                  "and the 1550-raw folder via TAOMATE_WEIGHTS.")
            print("Append --download refvsr or --download h3 to fill one group. "
                  "Converted single-file H3 checkpoints are unsupported.")
            return 1
    else:
        folder = folders[group]
        missing, conflicts, total, free = inspect_files(group, folder, args.verify, args.verbose)
        if conflicts:
            return 1
        if missing:
            if free < total:
                raise ValueError("Insufficient disk space. Allow extra space for cache and outputs.")
            repo, revision, _ = REPOS[group]
            print(f"Source: https://huggingface.co/{repo}/tree/{revision}")
            if group == "h3":
                print("This includes the upstream VAE Python code used during inference.")
            if input(f"Type {group} to download only these missing files: ").strip() != group:
                print("Cancelled. No download started.")
                return 1
            fetch(group, folder, missing)
    print("\nSelected files accounted for. Run tools/verify_single_gpu.py to check the full setup.")
    return 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except (KeyboardInterrupt, EOFError):
        sys.exit("\nCancelled.")
    except ImportError:
        sys.exit("Use the installed TaoMate worker environment with huggingface-hub.")
    except (OSError, ValueError) as exc:
        sys.exit(str(exc))
