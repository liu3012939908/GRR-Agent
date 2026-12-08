#!/usr/bin/env python3
"""扫描 SAM3-代理的输出结果，查找空掩码以及多对象重叠程度过高的情况"""

from __future__ import annotations

import argparse
import json
import sys
from itertools import combinations
from pathlib import Path
from typing import Any

if __package__ in {None, ""}:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
try:
    import pycocotools.mask as mask_utils
except ModuleNotFoundError as exc:
    if exc.name not in {"pycocotools", "pycocotools.mask"}:
        raise
    mask_utils = None

from stage2.run_sam3_agent_from_batch_result import safe_name
from datasets import DATASET_CONFIGS
from stage3.dataset_config import batch_group_identity, iter_batch_results, resolve_stage3_paths, video_id_aliases


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Scan one SAM3-agent output root and flag badcases: missing summaries, "
            "missing/empty masks, and IoU>threshold for multi-object same-frame cases."
        )
    )
    parser.add_argument("--dataset", default="mevis", choices=sorted(DATASET_CONFIGS))
    parser.add_argument("--dataset-root", default=None, help="Override the selected dataset frame root")
    parser.add_argument("--meta-json", default=None, help="Override the selected dataset metadata")
    parser.add_argument("--output-root", default=None, help="Override the selected dataset output root")
    parser.add_argument("--model", default=None, help="Agent model used to derive the default agent root")
    parser.add_argument(
        "--batch-root",
        default=None,
        help="Source batch result root used to determine expected tasks and objects",
    )
    parser.add_argument(
        "--agent-root",
        default=None,
        help="Agent root like agent_output/sam3_agent/<model>",
    )
    parser.add_argument(
        "--output-json",
        default=None,
        help="Where to save the scan report JSON",
    )
    parser.add_argument(
        "--iou-threshold",
        type=float,
        default=0.7,
        help="Flag pairwise IoU greater than this threshold as badcase",
    )
    parser.add_argument(
        "--only-video-id",
        action="append",
        help="Optional filter; may be passed multiple times",
    )
    parser.add_argument(
        "--only-json-id",
        action="append",
        help="Optional filter; may be passed multiple times",
    )
    return parser.parse_args()


def decode_pred_union(pred_json: dict[str, Any]) -> np.ndarray:
    h = int(pred_json.get("orig_img_h") or 0)
    w = int(pred_json.get("orig_img_w") or 0)
    pred_masks = pred_json.get("pred_masks") or []
    # Empty agent responses can omit image dimensions. They are still valid
    # empty-mask badcases rather than a reason to abort the entire scan.
    if not pred_masks:
        return np.zeros((max(h, 0), max(w, 0)), dtype=np.uint8)
    if mask_utils is None:
        raise ModuleNotFoundError("Install pycocotools to decode nonempty agent masks")
    if h <= 0 or w <= 0:
        first_rle = next((mask for mask in pred_masks if isinstance(mask, dict)), {})
        size = first_rle.get("size")
        if size and len(size) == 2:
            h, w = map(int, size)
    if h <= 0 or w <= 0:
        raise ValueError("Nonempty pred_masks require valid image dimensions")
    merged = np.zeros((h, w), dtype=np.uint8)
    for counts in pred_masks:
        if not counts:
            continue
        rle = counts if isinstance(counts, dict) else {"size": [h, w], "counts": counts}
        decoded = mask_utils.decode(rle)
        if decoded.ndim == 3:
            decoded = np.any(decoded > 0, axis=2)
        if decoded.shape != merged.shape:
            raise ValueError(f"Prediction mask shape {decoded.shape} differs from {(h, w)}")
        merged[decoded > 0] = 1
    return merged


def iou(mask_a: np.ndarray, mask_b: np.ndarray) -> float:
    inter = np.logical_and(mask_a > 0, mask_b > 0).sum()
    union = np.logical_or(mask_a > 0, mask_b > 0).sum()
    if union == 0:
        return 0.0
    return float(inter / union)


def list_batch_tasks(batch_root: Path, only_video_ids: set[str] | None, only_json_ids: set[str] | None, *, valid_results_only: bool = False) -> list[Path]:
    tasks = []
    candidates = iter_batch_results(batch_root) if valid_results_only else sorted(batch_root.rglob("*.json"))
    for path in candidates:
        relative = path.relative_to(batch_root)
        if "_errors" in relative.parts or path.name in {"run_summary.json", "summary.json", "stage1_tokens.json", "stage2_tokens.json"} or len(relative.parts) < 2:
            continue
        if only_video_ids:
            try:
                source = json.loads(path.read_text(encoding="utf-8"))
            except (OSError, ValueError):
                source = {}
            if not isinstance(source, dict):
                source = {}
            aliases = video_id_aliases(relative.parent.as_posix(), source)
            if not aliases & only_video_ids:
                continue
        if only_json_ids and path.stem not in only_json_ids:
            continue
        tasks.append(path)
    return tasks


def main() -> int:
    args = parse_args()
    dataset = getattr(args, "dataset", "mevis")
    paths = resolve_stage3_paths(
        dataset, batch_root=args.batch_root, dataset_root=getattr(args, "dataset_root", None),
        meta_json=getattr(args, "meta_json", None), output_root=getattr(args, "output_root", None),
        agent_root=args.agent_root, model=getattr(args, "model", None),
    )
    batch_root = paths.batch_root
    agent_root = paths.agent_root
    output_json = Path(args.output_json) if args.output_json else paths.scan_json
    if not batch_root.is_dir():
        raise FileNotFoundError(f"Batch root does not exist: {batch_root}")
    only_video_ids = {str(value).replace("\\", "/") for value in (args.only_video_id or [])}
    only_json_ids = set(args.only_json_id or [])

    group_badcases: list[dict[str, Any]] = []
    object_badcases: list[dict[str, Any]] = []
    overlap_badcases: list[dict[str, Any]] = []
    good_groups: list[dict[str, str]] = []
    terminal_empty_groups: list[dict[str, Any]] = []

    total_groups = 0
    for batch_json_path in list_batch_tasks(batch_root, only_video_ids or None, only_json_ids or None, valid_results_only=True):
        total_groups += 1
        source = json.loads(batch_json_path.read_text(encoding="utf-8"))
        identity = batch_group_identity(dataset, batch_root, batch_json_path, source)
        video_id = identity["video_id"]
        json_id = identity["json_id"]
        results = source.get("results", [])
        group_dir = agent_root / video_id / json_id
        summary_path = group_dir / "summary.json"

        reasons: list[str] = []
        issue_objects: list[dict[str, Any]] = []
        issue_pairs: list[dict[str, Any]] = []

        if not results:
            terminal_empty_groups.append(
                {
                    "video_id": video_id,
                    "source_video_id": identity["source_video_id"],
                    "vid_id": source.get("vid_id"),
                    "json_id": json_id,
                    "target_event": source.get("target_event"),
                    "batch_json_path": str(batch_json_path),
                }
            )
            continue

        if not summary_path.exists():
            reasons.append("missing_summary")

        valid_entries: list[dict[str, Any]] = []
        for idx, item in enumerate(results, start=1):
            object_name = item.get("object_name") or f"object_{idx}"
            obj_dir = group_dir / f"{safe_name(object_name)}_obj_{idx}"
            pred_path = obj_dir / "pred.json"
            if not pred_path.exists():
                reasons.append("missing_pred")
                bad = {
                    "reason": "missing_pred",
                    "video_id": video_id,
                    "json_id": json_id,
                    "object_index": idx,
                    "object_name": object_name,
                    "batch_json_path": str(batch_json_path),
                    "expected_pred_path": str(pred_path),
                }
                object_badcases.append(bad)
                issue_objects.append(bad)
                continue

            try:
                pred_json = json.loads(pred_path.read_text(encoding="utf-8"))
                union_mask = decode_pred_union(pred_json)
            except (KeyError, TypeError, ValueError, OSError) as exc:
                reasons.append("invalid_pred")
                bad = {
                    "reason": "invalid_pred", "video_id": video_id, "json_id": json_id,
                    "object_index": idx, "object_name": object_name,
                    "batch_json_path": str(batch_json_path), "pred_path": str(pred_path),
                    "error": f"{type(exc).__name__}: {exc}",
                }
                object_badcases.append(bad)
                issue_objects.append(bad)
                continue
            area = int((union_mask > 0).sum())
            frame_filename = (
                pred_json.get("source_result_item", {}) or {}
            ).get("actual_frame_filename") or item.get("actual_frame_filename")
            if not frame_filename:
                frame_index = (pred_json.get("source_result_item") or {}).get("actual_frame_index", item.get("actual_frame_index"))
                if frame_index is not None:
                    frame_filename = f"index:{int(frame_index)}"
            entry = {
                "object_index": idx,
                "object_name": object_name,
                "pred_path": str(pred_path),
                "frame_filename": frame_filename,
                "area": area,
                "mask": union_mask,
            }
            valid_entries.append(entry)
            if area == 0:
                reasons.append("empty_mask")
                bad = {
                    "reason": "empty_mask",
                    "video_id": video_id,
                    "source_video_id": identity["source_video_id"],
                    "vid_id": source.get("vid_id"),
                    "json_id": json_id,
                    "object_index": idx,
                    "object_name": object_name,
                    "batch_json_path": str(batch_json_path),
                    "pred_path": str(pred_path),
                    "frame_filename": frame_filename,
                }
                object_badcases.append(bad)
                issue_objects.append(bad)

        by_frame: dict[str, list[dict[str, Any]]] = {}
        for entry in valid_entries:
            if entry["area"] == 0 or not entry["frame_filename"]:
                continue
            by_frame.setdefault(entry["frame_filename"], []).append(entry)

        for frame_filename, entries in by_frame.items():
            if len(entries) < 2:
                continue
            for a, b in combinations(entries, 2):
                pair_iou = iou(a["mask"], b["mask"])
                if pair_iou > args.iou_threshold:
                    reasons.append("high_iou")
                    bad = {
                        "reason": "high_iou",
                        "video_id": video_id,
                        "source_video_id": identity["source_video_id"],
                        "vid_id": source.get("vid_id"),
                        "json_id": json_id,
                        "frame_filename": frame_filename,
                        "object_a_index": a["object_index"],
                        "object_a_name": a["object_name"],
                        "object_b_index": b["object_index"],
                        "object_b_name": b["object_name"],
                        "iou": pair_iou,
                        "pred_a_path": a["pred_path"],
                        "pred_b_path": b["pred_path"],
                    }
                    overlap_badcases.append(bad)
                    issue_pairs.append(bad)

        reasons = sorted(set(reasons))
        if reasons:
            group_badcases.append(
                {
                    "video_id": video_id,
                    "source_video_id": identity["source_video_id"],
                    "vid_id": source.get("vid_id"),
                    "json_id": json_id,
                    "target_event": source.get("target_event"),
                    "batch_json_path": str(batch_json_path),
                    "agent_group_dir": str(group_dir),
                    "reasons": reasons,
                    "object_issues": issue_objects,
                    "pair_issues": issue_pairs,
                    "num_results": len(results),
                }
            )
        else:
            good_groups.append({"video_id": video_id, "json_id": json_id, "source_video_id": identity["source_video_id"]})

    report = {
        "dataset": dataset,
        "batch_root": str(batch_root.resolve()),
        "agent_root": str(agent_root.resolve()),
        "iou_threshold": args.iou_threshold,
        "total_groups": total_groups,
        "bad_group_count": len(group_badcases),
        "good_group_count": len(good_groups),
        "terminal_empty_group_count": len(terminal_empty_groups),
        "object_badcase_count": len(object_badcases),
        "overlap_badcase_count": len(overlap_badcases),
        "group_badcases": group_badcases,
        "object_badcases": object_badcases,
        "overlap_badcases": overlap_badcases,
        "good_groups": good_groups,
        "terminal_empty_groups": terminal_empty_groups,
    }
    output_json.parent.mkdir(parents=True, exist_ok=True)
    output_json.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({k: report[k] for k in ["total_groups", "bad_group_count", "good_group_count", "terminal_empty_group_count", "object_badcase_count", "overlap_badcase_count"]}, ensure_ascii=False, indent=2))
    print(f"saved_scan: {output_json}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
