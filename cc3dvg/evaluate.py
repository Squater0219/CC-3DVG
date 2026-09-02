"""Direct CC-3DVG evaluation without a numerical baseline reproduction gate."""

from __future__ import annotations

import argparse
import csv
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
from cc3dvg.core import (
    ReproductionError,
    canonical_hash,
    make_cc_batch,
    read_json,
    resolve_paths,
    source_files,
    validate_checkpoint,
    validate_config,
)


PROJECT_ROOT = Path(__file__).resolve().parents[1]


def load_caches(config: dict[str, Any], paths: dict[str, Path]) -> tuple[dict[str, Any], dict[str, Any]]:
    for name in ("selector_cache", "localizer_cache"):
        if not paths[name].is_file():
            raise ReproductionError(f"missing CC-3DVG cache: {paths[name]}")
    selector = torch.load(
        paths["selector_cache"], map_location="cpu", weights_only=False, mmap=True)
    localizer = torch.load(
        paths["localizer_cache"], map_location="cpu", weights_only=False, mmap=True)
    expected = config["cc3dvg"]
    observed = {
        "samples": int(selector.get("samples", -1)),
        "hypotheses": int(selector.get("clusters", -1)),
        "members": int(selector["member_offsets"][-1]),
        "localizer_members": int(localizer.get("members", -1)),
    }
    required = {
        "samples": expected["expected_samples"],
        "hypotheses": expected["expected_hypotheses"],
        "members": expected["expected_members"],
        "localizer_members": expected["expected_members"],
    }
    if observed != required:
        raise ReproductionError(
            f"CC cache cardinality mismatch: expected={required}, got={observed}")
    if not torch.equal(
            selector["member_offsets"].long(), localizer["member_offsets"].long()):
        raise ReproductionError("selector/localizer hypothesis memberships do not align")
    if selector.get("upstream_detached") is not True:
        raise ReproductionError("selector cache is not marked frozen/detached")
    return selector, localizer


def load_unique_labels(cache_root: Path, expected_samples: int) -> torch.Tensor:
    parts = []
    for path in source_files(cache_root):
        payload = torch.load(path, map_location="cpu", weights_only=False, mmap=True)
        parts.append(torch.as_tensor(payload["is_unique"], dtype=torch.bool))
    unique = torch.cat(parts)
    if unique.numel() != expected_samples:
        raise ReproductionError(
            f"validation ordering length mismatch: {unique.numel()} != {expected_samples}")
    return unique


@torch.inference_mode()
def evaluate(config: dict[str, Any], paths: dict[str, Path],
             device: torch.device) -> dict[str, Any]:
    selector, localizer = load_caches(config, paths)
    unique = load_unique_labels(
        paths["backbone_prediction_cache"], config["cc3dvg"]["expected_samples"])
    validate_checkpoint(
        paths["cc3dvg_checkpoint"], config["cc3dvg"]["checkpoint_sha256"])
    checkpoint = torch.load(
        paths["cc3dvg_checkpoint"], map_location="cpu", weights_only=False)
    model = CC3DVG(checkpoint["scalar_mean"], checkpoint["scalar_std"]).to(device)
    model.load_state_dict(checkpoint["model"], strict=True)
    model.eval()
    parameter_count = sum(parameter.numel() for parameter in model.parameters())
    if parameter_count != 1_159_620:
        raise ReproductionError(
            f"CC-3DVG parameter count mismatch: {parameter_count} != 1159620")

    records = []
    samples = int(selector["samples"])
    for begin in range(0, samples, 128):
        sample_ids = list(range(begin, min(begin + 128, samples)))
        batch = make_cc_batch(selector, localizer, sample_ids, device)
        cluster_logits = model.selector(
            batch["members"], batch["member_mask"], batch["member_scalars"],
            batch["population"], batch["counts"], batch["text"],
            batch["text_padding"])
        member_logits = model.localizer(
            batch["members"], batch["member_scalars"], batch["member_mask"])
        offset = 0
        for sample_id, count in zip(sample_ids, batch["counts"]):
            if not count:
                records.append(
                    (sample_id, -1, -1, 0.0, 0.0, bool(unique[sample_id])))
                continue
            selected_cluster = int(cluster_logits[offset:offset + count].argmax())
            flat = offset + selected_cluster
            selected_member = int(member_logits[flat].argmax())
            records.append((
                sample_id, selected_cluster, selected_member,
                float(batch["quality"][flat]),
                float(batch["member_iou"][flat, selected_member]),
                bool(unique[sample_id]),
            ))
            offset += count

    final = torch.tensor([row[4] for row in records])
    oracle = torch.tensor([row[3] for row in records])
    unique_mask = torch.tensor([row[5] for row in records], dtype=torch.bool)
    metrics: dict[str, Any] = {
        "samples": len(records),
        "cluster_oracle_025": float((oracle > 0.25).float().mean()),
        "cluster_oracle_050": float((oracle > 0.50).float().mean()),
        "acc_025": float((final > 0.25).float().mean()),
        "acc_050": float((final > 0.50).float().mean()),
        "mean_iou": float(final.mean()),
        "parameter_count": parameter_count,
    }
    for name, mask in (("unique", unique_mask), ("multiple", ~unique_mask)):
        metrics[f"{name}_count"] = int(mask.sum())
        metrics[f"{name}_acc_025"] = float((final[mask] > 0.25).float().mean())
        metrics[f"{name}_acc_050"] = float((final[mask] > 0.50).float().mean())

    output = paths["output_dir"]
    output.mkdir(parents=True, exist_ok=True)
    (output / "cc3dvg_metrics.json").write_text(
        json.dumps(metrics, indent=2) + "\n", encoding="utf-8")
    with (output / "cc3dvg_predictions.csv").open(
            "w", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream)
        writer.writerow(("sample_id", "selected_cluster", "selected_member_local",
                         "cluster_oracle_iou", "final_iou", "is_unique"))
        writer.writerows(records)
    return metrics


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--config", type=Path,
        default=PROJECT_ROOT / "configs/cc3dvg/scanrefer_pv_single.json")
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--artifact-root", type=Path)
    args = parser.parse_args()
    config = read_json(args.config.resolve())
    paths = resolve_paths(config, args.artifact_root)
    reference = read_json(paths["reference_metrics"])
    validate_config(config, reference)
    seed = int(config["seed"])
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    device = torch.device(args.device)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise ReproductionError("CUDA device requested but CUDA is unavailable")
    print("[Runtime]")
    print(f"Python: {platform.python_version()}")
    print(f"PyTorch: {torch.__version__}")
    print(f"CUDA runtime: {torch.version.cuda}")
    print(f"Device: {torch.cuda.get_device_name(device) if device.type == 'cuda' else 'CPU'}")
    print(f"Dataset: {config['dataset']} / {config['split']}")
    print(f"Config: {args.config.resolve()}")
    print(f"Seed: {seed}")
    metrics = evaluate(config, paths, device)
    print("\n[CC-3DVG Evaluation]")
    print(f"Acc@0.25: {metrics['acc_025']:.6f}")
    print(f"Acc@0.50: {metrics['acc_050']:.6f}")
    print(f"mIoU: {metrics['mean_iou']:.6f}")
    print(f"Cluster Oracle @0.25/@0.50: "
          f"{metrics['cluster_oracle_025']:.6f} / {metrics['cluster_oracle_050']:.6f}")
    print(f"Unique @0.25/@0.50: "
          f"{metrics['unique_acc_025']:.6f} / {metrics['unique_acc_050']:.6f}")
    print(f"Multiple @0.25/@0.50: "
          f"{metrics['multiple_acc_025']:.6f} / {metrics['multiple_acc_050']:.6f}")


if __name__ == "__main__":
    try:
        main()
    except ReproductionError as error:
        print(f"ERROR: {error}", file=sys.stderr)
        raise SystemExit(2)

