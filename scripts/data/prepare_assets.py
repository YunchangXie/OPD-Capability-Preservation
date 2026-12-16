"""Download pinned models and optional OT3 and replay datasets without GPU compute."""

import argparse
import fnmatch
import hashlib
import json
import os
import shlex
import shutil
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
PATTERNS = ["*.json", "*.safetensors", "*.jinja", "merges.txt", "vocab.json", "README.md", "LICENSE"]


def sha256(path):
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def check_revision(revision):
    if len(revision) != 40 or any(c not in "0123456789abcdef" for c in revision):
        raise ValueError("Asset revision must be an immutable commit SHA")


def reserve_destination(path, source):
    marker = path / ".opd-source.json"
    if marker.exists():
        if json.loads(marker.read_text()) != source:
            raise ValueError(
                f"Different assets already exist at {path}; preserve them and choose a new asset root"
            )
    elif path.exists() and any(path.iterdir()):
        raise ValueError(f"Refusing to modify an untracked nonempty asset directory: {path}")
    path.mkdir(parents=True, exist_ok=True)
    marker.write_text(json.dumps(source, indent=2) + "\n")


def download(args):
    lock = json.loads((ROOT / "environment/colab_assets.lock.json").read_text())
    pins = lock["models"]
    if args.replay_repo:
        check_revision(args.replay_revision)
        if (
            not args.replay_sha256
            or len(args.replay_sha256) != 64
            or any(c not in "0123456789abcdef" for c in args.replay_sha256)
        ):
            raise ValueError("Replay download requires the frozen file SHA256")
    for item in pins.values():
        check_revision(item["revision"])
    if args.dataset_revision:
        check_revision(args.dataset_revision)
    if args.dry_run:
        print(
            json.dumps(
                {
                    "asset_root": str(args.asset_root),
                    "models": pins,
                    "replay": None
                    if not args.replay_repo
                    else {
                        "repo_id": args.replay_repo,
                        "revision": args.replay_revision,
                        "file_sha256": args.replay_sha256,
                    },
                    "dataset": None
                    if args.models_only or args.replay_only
                    else {"repo_id": args.dataset_repo, "revision": args.dataset_revision},
                },
                indent=2,
            )
        )
        return
    from huggingface_hub import HfApi, snapshot_download

    api = HfApi()
    root = args.asset_root.expanduser().resolve()
    root.mkdir(parents=True, exist_ok=True)
    manifest_path = root / "assets.json"
    assets = json.loads(manifest_path.read_text()) if manifest_path.exists() else {}
    for role, item in () if args.replay_only else pins.items():
        target = root / "models" / item["directory"]
        source = {"repo_id": item["repo_id"], "revision": item["revision"]}
        reserve_destination(target, source)
        info = api.model_info(item["repo_id"], revision=item["revision"], files_metadata=True)
        files = [
            entry
            for entry in info.siblings
            if any(fnmatch.fnmatch(entry.rfilename, pattern) for pattern in PATTERNS)
        ]
        pending_bytes = sum(entry.size or 0 for entry in files if not (target / entry.rfilename).exists())
        # Keep headroom for installation leftovers and one FP32 student HF export.
        if shutil.disk_usage(root).free < pending_bytes + 16 * 1024**3:
            raise ValueError(
                "Insufficient free disk for the pending model download plus 16 GiB smoke headroom"
            )
        print(f"Downloading {role}: {item['repo_id']}@{item['revision']}", flush=True)
        snapshot_download(
            item["repo_id"], revision=item["revision"], local_dir=target, allow_patterns=PATTERNS
        )
        hashes = {}
        for entry in files:
            path = target / entry.rfilename
            actual = sha256(path)
            if entry.size is not None and path.stat().st_size != entry.size:
                raise ValueError(f"Model file size mismatch: {path}")
            if entry.lfs and actual != entry.lfs.sha256:
                raise ValueError(f"Model file checksum mismatch: {path}")
            hashes[entry.rfilename] = actual
        assets[role] = {**source, "path": str(target), "sha256": hashes}
    if not args.models_only and not args.replay_only:
        target = root / "datasets/OT3"
        source = {"repo_id": args.dataset_repo, "revision": args.dataset_revision}
        reserve_destination(target, source)
        snapshot_download(
            args.dataset_repo,
            repo_type="dataset",
            revision=args.dataset_revision,
            local_dir=target,
            allow_patterns=[
                "manifest.json",
                "train.parquet",
                "val.parquet",
                "test.parquet",
                "SOURCE_README.md",
            ],
        )
        manifest = json.loads((target / "manifest.json").read_text())
        for name, entry in manifest["files"].items():
            if Path(name).name != name:
                raise ValueError("Dataset manifest contains an unexpected nested artifact path")
            path = target / name
            if path.stat().st_size != entry["bytes"] or sha256(path) != entry["sha256"]:
                raise ValueError(f"Dataset file checksum mismatch: {name}")
        assets["dataset"] = {
            **source,
            "path": str(target),
            "manifest_sha256": sha256(target / "manifest.json"),
        }
    if args.replay_repo:
        from opd_verl.replay import load_replay

        target = root / "datasets/no_robots/frozen"
        source = {"repo_id": args.replay_repo, "revision": args.replay_revision}
        reserve_destination(target, source)
        snapshot_download(
            args.replay_repo,
            repo_type="dataset",
            revision=args.replay_revision,
            local_dir=target,
            allow_patterns=["manifest.json", "replay.jsonl"],
        )
        metadata = json.loads((target / "manifest.json").read_text())
        if metadata["file_sha256"] != args.replay_sha256:
            raise ValueError("HF Replay manifest differs from the expected frozen SHA256")
        generated = metadata["source_generation"]
        if generated.get("status") != "completed" or any(
            generated.get("source_model", {}).get(k) != pins["student"][k] for k in ("repo_id", "revision")
        ):
            raise ValueError("Replay must come from the pinned original student")
        if metadata["tokenizer_sha256"] != generated["tokenizer_sha256"]:
            raise ValueError("Replay tokenizer fingerprint differs from generation")
        rows = load_replay(target / "replay.jsonl", expected_sha256=args.replay_sha256, max_length=3072)
        if len(rows) != metadata["count"] or not 0 < len(rows) <= 200:
            raise ValueError("Replay sample count differs from the frozen pilot manifest")
        assets["replay"] = {
            **source,
            "path": str(target),
            "file_sha256": args.replay_sha256,
            "tokenizer_sha256": metadata["tokenizer_sha256"],
        }
        for key, value in {
            "OPD_REPLAY_FILE": str(target / "replay.jsonl"),
            "OPD_REPLAY_SHA256": args.replay_sha256,
            "OPD_REPLAY_TOKENIZER_SHA256": metadata["tokenizer_sha256"],
        }.items():
            print(f"export {key}={shlex.quote(value)}")
    manifest_path.write_text(json.dumps(assets, indent=2) + "\n")
    print(f"Verified assets recorded in {manifest_path}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--asset-root",
        type=Path,
        default=Path(os.environ.get("OPD_ASSET_ROOT", Path.home() / ".local/share/opd")),
    )
    parser.add_argument(
        "--models-only", action="store_true", help="Prepare public models for synthetic smoke without OT3"
    )
    parser.add_argument("--replay-only", action="store_true", help="Only fetch the frozen HF Replay files")
    parser.add_argument("--replay-repo", default=os.environ.get("OPD_REPLAY_REPO"))
    parser.add_argument("--replay-revision", default=os.environ.get("OPD_REPLAY_REVISION"))
    parser.add_argument("--replay-sha256", default=os.environ.get("OPD_REPLAY_SHA256"))
    parser.add_argument("--dataset-repo")
    parser.add_argument("--dataset-revision")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    if args.models_only and args.replay_only:
        parser.error("Choose --models-only or --replay-only")
    if bool(args.replay_repo) != bool(args.replay_revision):
        parser.error("Provide both --replay-repo and --replay-revision")
    if args.replay_only and not args.replay_repo:
        parser.error("--replay-only requires a Replay repository, commit and frozen SHA256")
    if not args.models_only and not args.replay_only and not (args.dataset_repo and args.dataset_revision):
        parser.error("Provide --dataset-repo and --dataset-revision, or use --models-only")
    if (args.models_only or args.replay_only) and (args.dataset_repo or args.dataset_revision):
        parser.error("--models-only cannot be combined with dataset arguments")
    download(args)


if __name__ == "__main__":
    main()
