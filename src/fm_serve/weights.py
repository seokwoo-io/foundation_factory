"""Weight store: fetches weights from external storage into ``settings.weights_dir``.

Layout:  <weights_dir>/<model_id>/<weight name>/...   plus  <weight name>.<spec hash>.lock.json

The lock file records what was fetched (resolved commit, files); its presence
is what "downloaded" means. ``source: local`` (NAS) is used in place, never copied.
"""
from __future__ import annotations

import hashlib
import json
import os
import shutil
import tarfile
import zipfile
from datetime import datetime, timezone
from fnmatch import fnmatch
from pathlib import Path
from typing import Any

from .manifest import ResolvedModel, WeightSpec
from .settings import Settings


class WeightsError(RuntimeError):
    pass


class WeightStore:
    def __init__(self, settings: Settings) -> None:
        self.settings = settings

    # -- paths -------------------------------------------------------------
    def path(self, model_id: str, spec: WeightSpec) -> Path:
        if spec.source == "local":
            # NAS path used in place; '{weights_dir}' lets a manifest stay host-independent
            return Path(spec.uri.replace("{weights_dir}", str(self.settings.weights_dir))).expanduser()  # type: ignore[union-attr]
        return self.settings.weights_dir / model_id / spec.name

    @staticmethod
    def _fingerprint(spec: WeightSpec) -> str:
        blob = json.dumps(spec.model_dump(exclude={"optional", "gated"}), sort_keys=True)
        return hashlib.sha256(blob.encode()).hexdigest()[:16]

    def _lock_path(self, model_id: str, spec: WeightSpec) -> Path:
        # One lock per distinct spec: variants of a model may share a weight
        # name (and directory) while selecting different files of one repo.
        return self.settings.weights_dir / model_id / f"{spec.name}.{self._fingerprint(spec)}.lock.json"

    def is_present(self, model_id: str, spec: WeightSpec) -> bool:
        if spec.source == "local":
            path = self.path(model_id, spec)
            return path.is_file() or (path.is_dir() and any(path.iterdir()))  # an empty directory is not a checkpoint
        return self._lock_path(model_id, spec).is_file() and self.path(model_id, spec).exists()

    def status(self, model: ResolvedModel) -> dict[str, Any]:
        mid = model.manifest.id
        return {
            w.name: {
                "source": w.source,
                "location": w.repo_id or w.url or w.uri,
                "present": self.is_present(mid, w),
                "path": str(self.path(mid, w)),
                "gated": w.gated,
            }
            for w in model.weights
        }

    def resolve(self, model: ResolvedModel) -> dict[str, Path]:
        """Local paths of all weights; raises if a required one is missing."""
        mid = model.manifest.id
        out: dict[str, Path] = {}
        for w in model.weights:
            if self.is_present(mid, w):
                out[w.name] = self.path(mid, w)
            elif not w.optional:
                raise WeightsError(
                    f"weights '{w.name}' for {model.key} are not downloaded; run: fm-serve download {mid}"
                    + (f" --variant {model.variant}" if model.variant else "")
                )
        return out

    # -- fetching ----------------------------------------------------------
    def ensure(self, model: ResolvedModel, force: bool = False, dry_run: bool = False) -> dict[str, Path]:
        mid = model.manifest.id
        out: dict[str, Path] = {}
        for w in model.weights:
            if force or not self.is_present(mid, w):
                try:
                    self._fetch(mid, w, dry_run=dry_run)
                except Exception as exc:
                    if w.optional:
                        print(f"[weights] optional '{w.name}' for {mid} skipped: {exc}")
                        continue
                    raise WeightsError(f"{mid}/{w.name}: {exc}") from exc
            if not dry_run:
                out[w.name] = self.path(mid, w)
        return out

    def _fetch(self, model_id: str, spec: WeightSpec, dry_run: bool) -> None:
        dest = self.path(model_id, spec)
        if spec.source == "local":
            if not dest.exists():
                raise WeightsError(f"local path does not exist: {dest}")
            return
        fetch = {"huggingface": self._fetch_hf, "url": self._fetch_url, "s3": self._fetch_s3}[spec.source]
        info = fetch(spec, dest, dry_run)
        if dry_run:
            return
        lock = {
            "model_id": model_id,
            "fingerprint": self._fingerprint(spec),
            "fetched_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            **info,
        }
        self._lock_path(model_id, spec).write_text(json.dumps(lock, indent=2) + "\n")

    def _fetch_hf(self, spec: WeightSpec, dest: Path, dry_run: bool) -> dict[str, Any]:
        from huggingface_hub import HfApi, snapshot_download
        from huggingface_hub.errors import GatedRepoError, RepositoryNotFoundError

        token = os.environ.get("HF_TOKEN") or None
        try:
            info = HfApi(token=token).repo_info(
                spec.repo_id, repo_type=spec.repo_type, revision=spec.revision, files_metadata=True
            )
        except (GatedRepoError, RepositoryNotFoundError) as exc:
            raise WeightsError(
                f"cannot access {spec.repo_id} ({type(exc).__name__}). "
                + ("This repo is gated: accept its terms on huggingface.co and set HF_TOKEN in .env." if spec.gated else "")
            ) from exc
        sizes = {s.rfilename: (s.size or 0) for s in info.siblings or []}
        selected = [
            f
            for f in sizes
            if (not spec.allow_patterns or any(fnmatch(f, p) for p in spec.allow_patterns))
            and not any(fnmatch(f, p) for p in spec.ignore_patterns or [])
        ]
        if not selected:
            raise WeightsError(f"no files in {spec.repo_id} match allow_patterns={spec.allow_patterns}")
        total = sum(sizes[f] for f in selected)
        print(f"[weights] {spec.repo_id}@{info.sha[:12]}: {len(selected)} files, {total / 1e9:.2f} GB -> {dest}")
        if dry_run:
            for f in sorted(selected):
                print(f"    {f}  ({sizes[f] / 1e6:.1f} MB)")
            return {}
        try:
            snapshot_download(
                repo_id=spec.repo_id,
                repo_type=spec.repo_type,
                revision=info.sha,  # pin to the resolved commit
                local_dir=dest,
                allow_patterns=spec.allow_patterns,
                ignore_patterns=spec.ignore_patterns,
                token=token,
            )
        except GatedRepoError as exc:
            raise WeightsError(
                f"{spec.repo_id} is gated: accept its terms on huggingface.co and set HF_TOKEN in .env."
            ) from exc
        return {"source": "huggingface", "repo_id": spec.repo_id, "revision": info.sha,
                "files": {f: sizes[f] for f in sorted(selected)}}

    def _fetch_url(self, spec: WeightSpec, dest: Path, dry_run: bool) -> dict[str, Any]:
        import httpx

        filename = spec.filename or spec.url.rstrip("/").split("/")[-1]  # type: ignore[union-attr]
        print(f"[weights] {spec.url} -> {dest / filename}")
        if dry_run:
            return {}
        dest.mkdir(parents=True, exist_ok=True)
        target, tmp = dest / filename, dest / (filename + ".part")
        digest = hashlib.sha256()
        # GET only: some stores (Dataverse) reject HEAD on presigned redirects.
        with httpx.stream("GET", spec.url, follow_redirects=True, timeout=httpx.Timeout(60, read=600)) as r:
            r.raise_for_status()
            if "text/html" in r.headers.get("content-type", ""):
                raise WeightsError(f"{spec.url} returned an HTML page, not a file")
            with tmp.open("wb") as fh:
                for chunk in r.iter_bytes(1 << 20):
                    fh.write(chunk)
                    digest.update(chunk)
        if spec.sha256 and digest.hexdigest() != spec.sha256:
            tmp.unlink()
            raise WeightsError(f"sha256 mismatch for {spec.url}: got {digest.hexdigest()}")
        tmp.replace(target)
        if spec.extract:
            if zipfile.is_zipfile(target):
                with zipfile.ZipFile(target) as zf:
                    zf.extractall(dest)
            elif tarfile.is_tarfile(target):
                with tarfile.open(target) as tf:
                    tf.extractall(dest, filter="data")
            else:
                raise WeightsError(f"extract=true but {target.name} is not a zip/tar archive")
            target.unlink()
        return {"source": "url", "url": spec.url, "sha256": digest.hexdigest(),
                "files": sorted(str(p.relative_to(dest)) for p in dest.rglob("*") if p.is_file())}

    def _fetch_s3(self, spec: WeightSpec, dest: Path, dry_run: bool) -> dict[str, Any]:
        try:
            import boto3
        except ImportError as exc:
            raise WeightsError("source=s3 needs boto3: pip install 'fm-serve[s3]'") from exc
        bucket, _, prefix = spec.uri.removeprefix("s3://").partition("/")  # type: ignore[union-attr]
        client = boto3.client("s3", endpoint_url=os.environ.get("FM_SERVE_S3_ENDPOINT") or None)
        keys = [
            obj["Key"]
            for page in client.get_paginator("list_objects_v2").paginate(Bucket=bucket, Prefix=prefix)
            for obj in page.get("Contents", [])
            if not obj["Key"].endswith("/")
        ]
        if not keys:
            raise WeightsError(f"nothing under {spec.uri}")
        print(f"[weights] {spec.uri}: {len(keys)} objects -> {dest}")
        if dry_run:
            return {}
        for key in keys:
            rel = key[len(prefix):].lstrip("/") or Path(key).name
            (dest / rel).parent.mkdir(parents=True, exist_ok=True)
            client.download_file(bucket, key, str(dest / rel))
        return {"source": "s3", "uri": spec.uri, "files": keys}

    def import_files(self, model: ResolvedModel, name: str, src: Path, move: bool = False) -> Path:
        """Register weight files obtained outside fm-serve (e.g. a gated repo downloaded by hand).

        For Hugging Face weights every file the manifest selects must be in ``src``
        with the size the Hub reports for the pinned revision (repo metadata is
        public even for gated repos). Files are copied, or moved, into the store.
        """
        spec = next((w for w in model.weights if w.name == name), None)
        if spec is None:
            raise WeightsError(f"{model.key} has no weight '{name}'; have {[w.name for w in model.weights]}")
        if spec.source != "huggingface":
            raise WeightsError(f"import supports huggingface weights; '{name}' is source={spec.source}")
        from huggingface_hub import HfApi

        info = HfApi(token=os.environ.get("HF_TOKEN") or None).repo_info(
            spec.repo_id, repo_type=spec.repo_type, revision=spec.revision, files_metadata=True
        )
        sizes = {s.rfilename: (s.size or 0) for s in info.siblings or []}
        selected = sorted(
            f for f in sizes
            if (not spec.allow_patterns or any(fnmatch(f, p) for p in spec.allow_patterns))
            and not any(fnmatch(f, p) for p in spec.ignore_patterns or [])
        )
        problems = []
        for f in selected:
            path = src / f
            if not path.is_file():
                problems.append(f"{f}: missing in {src}")
            elif path.stat().st_size != sizes[f]:
                problems.append(f"{f}: {path.stat().st_size} bytes, the Hub has {sizes[f]} (incomplete download?)")
        if problems:
            raise WeightsError(f"cannot import {model.key}/{name}: " + "; ".join(problems))
        dest = self.path(model.manifest.id, spec)
        for f in selected:
            (dest / f).parent.mkdir(parents=True, exist_ok=True)
            tmp = dest / (f + ".part")
            shutil.copyfile(src / f, tmp)
            if tmp.stat().st_size != sizes[f]:
                tmp.unlink()
                raise WeightsError(f"{f}: copy is truncated")
            tmp.replace(dest / f)
        if move:
            for f in selected:
                (src / f).unlink()
        self._lock_path(model.manifest.id, spec).write_text(json.dumps({
            "model_id": model.manifest.id, "fingerprint": self._fingerprint(spec),
            "fetched_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "source": "imported", "imported_from": str(src), "repo_id": spec.repo_id, "revision": info.sha,
            "files": {f: sizes[f] for f in selected},
        }, indent=2) + "\n")
        return dest

    def remove(self, model: ResolvedModel) -> None:
        for w in model.weights:
            if w.source == "local":
                continue
            shutil.rmtree(self.path(model.manifest.id, w), ignore_errors=True)
            for lock in (self.settings.weights_dir / model.manifest.id).glob(f"{w.name}.*.lock.json"):
                lock.unlink()  # the directory is shared, so every variant's lock goes with it
