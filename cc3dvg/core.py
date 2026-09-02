"""Hard-gated baseline and CC-3DVG reproduction entry point."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import platform
import random
import sys
from pathlib import Path
from typing import Any

import numpy as np
import torch

from cc3dvg.model import CC3DVG


PROJECT_ROOT = Path(__file__).resolve().parents[1]


class ReproductionError(RuntimeError):
    pass


def read_json(path: Path) -> dict[str, Any]:
    with path.open(encoding="utf-8") as stream:
        return json.load(stream)


def sha256_file(path: Path, block_size: int = 8 * 1024 * 1024) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        while block := stream.read(block_size):
            digest.update(block)
    return digest.hexdigest()


def canonical_hash(*objects: Any) -> str:
    encoded = json.dumps(objects, sort_keys=True, separators=(",", ":")).encode()
    return hashlib.sha256(encoded).hexdigest()


def resolve_paths(config: dict[str, Any], artifact_root: Path | None) -> dict[str, Path]:
    paths = {}
    for name, value in config["paths"].items():
        relative = Path(value)
        if artifact_root is not None and relative.parts and relative.parts[0] == "artifacts":
            paths[name] = artifact_root.joinpath(*relative.parts[1:]).resolve()
        else:
            paths[name] = (PROJECT_ROOT / relative).resolve()
    return paths


def source_files(cache_root: Path) -> list[Path]:
    directory = cache_root / "validation"
    files = sorted(directory.glob("rank_00_val_batch_*.pth"))
    expected = [f"rank_00_val_batch_{index:06d}.pth" for index in range(len(files))]
    if not files or [path.name for path in files] != expected:
        raise ReproductionError(f"validation cache batches are missing or non-contiguous: {directory}")
    return files


def cache_fingerprint(cache_root: Path) -> str:
    manifest_path = cache_root / "validation/manifest.json"
    if not manifest_path.is_file():
        raise ReproductionError(f"missing prediction-cache manifest: {manifest_path}")
    manifest = read_json(manifest_path)
    # Exclude machine-local paths/timestamps while binding all semantic fields.
    semantic_manifest = {
        key: value for key, value in manifest.items()
        if key not in {"checkpoint_path", "data_root", "checkpoint_mtime_ns"}
    }
    inventory = [(path.name, path.stat().st_size) for path in source_files(cache_root)]
    return canonical_hash(semantic_manifest, inventory)


def validate_config(config: dict[str, Any], reference: dict[str, Any]) -> None:
    required = {"schema_version", "experiment", "dataset", "split", "seed",
                "num_predictions", "hypothesis_iou_threshold",
                "minimum_hypothesis_size", "evaluation_thresholds", "paths",
                "backbone", "cc3dvg"}
    missing = required - set(config)
    if missing:
        raise ReproductionError(f"configuration fields missing: {sorted(missing)}")
    if config["schema_version"] != 1 or reference.get("schema_version") != 1:
        raise ReproductionError("unsupported configuration/reference schema")
    if config["dataset"] != "scanrefer" or config["split"] != "val":
        raise ReproductionError("public reproduction supports ScanRefer val only")
    if config["num_predictions"] != 256:
        raise ReproductionError("prediction_count must be exactly 256")
    if config["hypothesis_iou_threshold"] != 0.8:
        raise ReproductionError("hypothesis IoU threshold must be exactly 0.8")
    if config["minimum_hypothesis_size"] != 2:
        raise ReproductionError("minimum hypothesis size must be exactly 2")
    if config["experiment"] not in reference:
        raise ReproductionError("reference metrics do not contain this experiment")


def validate_checkpoint(path: Path, expected_hash: str,
                        expected_size: int | None = None) -> str:
    if not path.is_file():
        raise ReproductionError(f"checkpoint does not exist: {path}")
    if expected_size is not None and path.stat().st_size != expected_size:
        raise ReproductionError(
            f"checkpoint size mismatch: expected {expected_size}, got {path.stat().st_size}")
    actual_hash = sha256_file(path)
    if actual_hash != expected_hash:
        raise ReproductionError(
            "checkpoint SHA-256 mismatch\n"
            f"Expected: {expected_hash}\nReproduced: {actual_hash}")
    return actual_hash


def make_cc_batch(selector: dict[str, Any], localizer: dict[str, Any],
                  sample_ids: list[int], device: torch.device) -> dict[str, Any]:
    counts = [int(selector["cluster_offsets"][i + 1] - selector["cluster_offsets"][i])
              for i in sample_ids]
    total = sum(counts)
    member_counts = []
    cluster_ids = []
    for sample_id in sample_ids:
        cs, ce = int(selector["cluster_offsets"][sample_id]), int(selector["cluster_offsets"][sample_id + 1])
        for cluster in range(cs, ce):
            member_counts.append(int(selector["member_offsets"][cluster + 1]
                                     - selector["member_offsets"][cluster]))
            cluster_ids.append(cluster)
    maximum = max(member_counts + [1])
    maximum_text = max([int(selector["text_offsets"][i + 1] - selector["text_offsets"][i])
                        for i in sample_ids] + [1])
    members = torch.zeros(total, maximum, 288, device=device)
    scalars = torch.zeros(total, maximum, 12, device=device)
    member_iou = torch.zeros(total, maximum, device=device)
    member_mask = torch.zeros(total, maximum, dtype=torch.bool, device=device)
    population = torch.zeros(total, 9, device=device)
    quality = torch.zeros(total, device=device)
    texts = torch.zeros(len(sample_ids), maximum_text, 288, device=device)
    text_padding = torch.ones(len(sample_ids), maximum_text, dtype=torch.bool, device=device)
    for flat, cluster in enumerate(cluster_ids):
        ms, me = int(selector["member_offsets"][cluster]), int(selector["member_offsets"][cluster + 1])
        count = me - ms
        members[flat, :count] = selector["member_queries"][ms:me].float().to(device)
        scalars[flat, :count] = localizer["member_scalars"][ms:me].float().to(device)
        member_iou[flat, :count] = localizer["member_gt_iou"][ms:me].float().to(device)
        member_mask[flat, :count] = True
        population[flat] = selector["scalars"][cluster].float().to(device)
        quality[flat] = selector["quality"][cluster].float().to(device)
    for row, sample_id in enumerate(sample_ids):
        ts, te = int(selector["text_offsets"][sample_id]), int(selector["text_offsets"][sample_id + 1])
        if te > ts:
            texts[row, :te-ts] = selector["text_features"][ts:te].float().to(device)
            text_padding[row, :te-ts] = False
    return {
        "counts": counts, "members": members, "member_scalars": scalars,
        "member_iou": member_iou, "member_mask": member_mask,
        "population": population, "quality": quality,
        "text": texts, "text_padding": text_padding,
    }


