#!/usr/bin/env python3
"""Propagate SAM3-agent seed masks through videos with the official SAM3 tracker."""

from __future__ import annotations

import argparse
import json
import os
from collections import defaultdict
from multiprocessing import get_context
from pathlib import Path
from typing import Any

import numpy as np
import pycocotools.mask as mask_utils
import torch
from PIL import Image
import warnings

warnings.filterwarnings("ignore", category=UserWarning)

from datasets import get_dataset_config, resolve_meta_json_path
from stage2.run_sam3_agent_from_batch_result import DEFAULT_MODEL, safe_name
from stage2.generate_sam3_masks_from_bbox import (
    DEFAULT_CHECKPOINT,
    OBJ_SUFFIX_RE,
    build_video_tracker,
    import_sam3_builders,
    propagate_object_masks,
    propagate_object_masks_with_scores,
    save_binary_mask,
    sorted_frame_files,
)

AGENT_DATASET_PATHS = {
    "mevis": "mevis/valid",
    "mevis_u": "mevis/valid_u",
    "long-rvos": "long-rvos",
    "ref-davis": "ref-davis",
    "reasonvos": "reasonvos",
    "revos": "revos",
    "ref-youtube-vos": "ref-youtube-vos",
    "a2d": "a2d",
    "jhmdb": "jhmdb",
}
DATASET_ROOTS = {
    "mevis": "../../../dataset/RVOS/mevis/valid",
    "mevis_u": "../../../dataset/RVOS/mevis/valid_u",
    "long-rvos": "../../../dataset/RVOS/long-rvos/test",
    "ref-davis": "../../../dataset/RVOS/ref-davis/valid",
    "reasonvos": "../../../dataset/RVOS/reasonvos",
    "revos": "../../../dataset/RVOS/revos",
    "ref-youtube-vos": "../../../dataset/RVOS/ref-youtube-vos/valid",
    "a2d": "../../../dataset/RVOS/a2d_sentences",
    "jhmdb": "../../../dataset/RVOS/jhmdb_sentences",
}
MASK_ROOTS = {
    "mevis": "./outputs/mevis/valid",
    "mevis_u": "./outputs/mevis/valid_u",
    "long-rvos": "./outputs/long-rvos",
    "ref-davis": "./outputs/ref-davis",
    "reasonvos": "./outputs/reasonvos",
    "revos": "./outputs/revos",
    "ref-youtube-vos": "./outputs/ref-youtube-vos",
    "a2d": "./outputs/a2d",
    "jhmdb": "./outputs/jhmdb",
}
SCORE_METHOD = "sam3_eff_iou_score_area_weighted"

def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Read SAM3-agent pred.json files, decode their selected seed masks, "
            "and propagate them through the full video with the official SAM3 tracker."
        )
    )
    parser.add_argument("--dataset", default="mevis", choices=sorted(DATASET_ROOTS.keys()))
    parser.add_argument("--agent-root", default=None)
    parser.add_argument("--dataset-root", default=None)
    parser.add_argument("--meta-json", default=None, help="Override dataset evaluation annotations")
    parser.add_argument("--mask-root", default=None)
    parser.add_argument("--exp-name", default="mask_output")
    parser.add_argument("--sam3-official-root", default="sam3_official")
    parser.add_argument("--checkpoint", default=DEFAULT_CHECKPOINT)
    parser.add_argument(
        "--device",
        default=None,
        help="Comma-separated devices, e.g. cuda:0,cuda:4. Empty means auto-detect CUDA GPUs.",
    )
    parser.add_argument("--score-thresh", type=float, default=0.0)
    parser.add_argument("--only-video-id", action="append")
    parser.add_argument("--only-json-id", action="append")
    parser.add_argument("--limit-groups", type=int)
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument(
        "--num-workers",
        type=int,
        default=0,
        help="0 auto-detects CUDA count, 1 forces single-worker, >1 enables multi-worker parallelism",
    )
    return parser.parse_args()


def parse_object_order(name: str) -> tuple[int, str]:
    match = OBJ_SUFFIX_RE.search(name)
    if match:
        return int(match.group(1)), name
    return 10**9, name


def _maybe_int(value: Any) -> int | None:
    if isinstance(value, bool):
        return None
    if isinstance(value, int):
        return value
    if isinstance(value, float) and value.is_integer():
        return int(value)
    return None


def _sorted_unique_ints(values: Any) -> list[int]:
    if not isinstance(values, (list, tuple, set)):
        return []
    result: list[int] = []
    seen: set[int] = set()
    for value in values:
        item = _maybe_int(value)
        if item is None or item in seen:
            continue
        seen.add(item)
        result.append(item)
    result.sort()
    return result


def _normalize_a2d_name(name: str) -> str:
    return " ".join(str(name).lower().split())


def _decode_rle_to_mask(rle: dict[str, Any]) -> np.ndarray:
    decoded = mask_utils.decode(rle)
    if decoded.ndim == 3:
        decoded = decoded[..., 0]
    return decoded.astype(np.uint8)


def _mask_to_rle(mask: np.ndarray) -> dict[str, Any]:
    rle = mask_utils.encode(np.asfortranarray(mask.astype(np.uint8)))
    rle["counts"] = rle["counts"].decode("ascii")
    return rle


def _build_a2d_image_id(video_id: str, frame_idx_1_based: int, expr_id: int) -> str:
    return f"v_{video_id}_f_{int(frame_idx_1_based)}_i_{int(expr_id)}"


def _build_a2d_merge_image_id(video_id: str, frame_idx_1_based: int, expr_id: int) -> str:
    return f"v_{video_id}_f_{int(frame_idx_1_based)}_i_{int(expr_id)}"


def _build_jhmdb_image_id(video_id: str, frame_idx_1_based: int) -> str:
    return f"v_{video_id}_f_{int(frame_idx_1_based)}"


def _load_jhmdb_annotation_map(dataset_root: Path, annotation_path: Path | None = None) -> dict[tuple[str, str], list[int]]:
    ann_file = annotation_path or dataset_root / "jhmdb_sentences_samples_metadata.json"
    if not ann_file.exists():
        raise FileNotFoundError(f"JHMDB annotation file not found: {ann_file}")

    annotations = json.loads(ann_file.read_text(encoding="utf-8"))
    grouped: dict[tuple[str, str], set[int]] = defaultdict(set)
    for entry in annotations:
        if not isinstance(entry, (list, tuple)) or len(entry) < 2:
            continue
        video_id = str(entry[0])
        frame_path = str(entry[1]).replace("\\", "/")
        frame_idx = _frame_name_to_index_1_based(Path(frame_path).name)
        if frame_idx is None:
            continue
        aliases = {video_id, video_id.replace("\\", "/")}
        parts = Path(frame_path).parts
        if "Rename_Images" in parts:
            aliases.add("/".join(parts[parts.index("Rename_Images") + 1:-1]))
        for alias in aliases:
            grouped[(alias, _normalize_a2d_name(alias))].add(frame_idx)
    return {key: sorted(value) for key, value in grouped.items()}


def _frame_name_to_index_1_based(frame_filename: str | None) -> int | None:
    if not frame_filename:
        return None
    stem = Path(frame_filename).stem
    if stem.isdigit():
        return int(stem)
    return None


def _sorted_frame_files(video_dir: Path) -> list[str]:
    files = [p.name for p in video_dir.iterdir() if p.is_file() and p.suffix.lower() in {".jpg", ".jpeg", ".png", ".bmp", ".webp"}]
    files.sort(key=lambda name: (0, int(Path(name).stem)) if Path(name).stem.isdigit() else (1, Path(name).stem))
    return files



def _load_a2d_annotation_map(dataset_root: Path, annotation_path: Path | None = None) -> dict[tuple[str, int], list[int]]:
    ann_file = annotation_path or dataset_root / "a2d_sentences_single_frame_test_annotations.json"
    if not ann_file.exists():
        raise FileNotFoundError(f"A2D annotation file not found: {ann_file}")

    annotations = json.loads(ann_file.read_text(encoding="utf-8"))
    grouped_by_video_expr: dict[tuple[str, int], set[int]] = defaultdict(set)

    for entry in annotations:
        video_id: Any | None = None
        frame_idx: Any | None = None
        expr_id: Any | None = None

        if isinstance(entry, dict):
            video_id = entry.get("video_id") or entry.get("video")
            frame_idx = next((entry[key] for key in ("frame_idx", "frame_index", "frame") if entry.get(key) is not None), None)
            expr_id = next((entry[key] for key in ("expression_id", "expr_id", "json_id") if entry.get(key) is not None), None)
        elif isinstance(entry, (list, tuple)) and len(entry) >= 4:
            _, video_id, frame_idx, expr_id = entry[:4]
        else:
            continue

        if video_id is None or frame_idx is None or expr_id is None:
            continue

        grouped_by_video_expr[(str(video_id), int(expr_id))].add(int(frame_idx))

    return {key: sorted(value) for key, value in grouped_by_video_expr.items()}


def _read_a2d_video_frames(video_path: Path) -> list[np.ndarray]:
    try:
        import cv2
    except ImportError as exc:
        raise RuntimeError("opencv-python is required for A2D mp4 processing") from exc

    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise RuntimeError(f"Cannot open A2D video: {video_path}")

    frames: list[np.ndarray] = []
    try:
        while True:
            ok, frame = cap.read()
            if not ok or frame is None:
                break
            frames.append(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
    finally:
        cap.release()

    if not frames:
        raise RuntimeError(f"No frames decoded from A2D video: {video_path}")
    return frames


def list_agent_groups(agent_root: Path, only_video_ids: set[str] | None, only_json_ids: set[str] | None, *, dataset_key: str | None = None) -> list[dict[str, Any]]:
    groups: dict[tuple[str, str], dict[str, Any]] = {}
    for pred_path in sorted(agent_root.rglob("pred.json")):
        parts = pred_path.relative_to(agent_root).parts
        if len(parts) < 4:
            continue
        video_id = parts[-4]
        json_id = parts[-3]
        rel_task_dir = Path(*parts[:-3])
        effective_video_id = video_id if dataset_key == "a2d" else rel_task_dir.as_posix()
        if only_video_ids and effective_video_id not in only_video_ids and not (dataset_key == "jhmdb" and video_id in only_video_ids):
            continue
        if only_json_ids and json_id not in only_json_ids:
            continue

        group = groups.setdefault(
            (effective_video_id, json_id),
            {"video_id": effective_video_id, "json_id": json_id, "pred_paths": [], "rel_task_dir": rel_task_dir if rel_task_dir.parts else None},
        )
        group["pred_paths"].append(pred_path)
        if rel_task_dir.parts and group.get("rel_task_dir") is None:
            group["rel_task_dir"] = rel_task_dir

    result = []
    for group in sorted(groups.values(), key=lambda item: (item["video_id"], item["json_id"])):
        group["pred_paths"].sort(key=lambda p: parse_object_order(p.parent.name))
        result.append(group)
    return result


def decode_agent_masks(pred_json: dict[str, Any]) -> np.ndarray:
    orig_h = int(pred_json["orig_img_h"])
    orig_w = int(pred_json["orig_img_w"])
    rles = pred_json.get("pred_masks", [])
    if not rles:
        raise ValueError("Agent pred.json contains no pred_masks")
    merged = np.zeros((orig_h, orig_w), dtype=np.uint8)
    for counts in rles:
        rle = {"size": [orig_h, orig_w], "counts": counts}
        decoded = mask_utils.decode(rle)
        if decoded.ndim == 3:
            decoded = decoded[..., 0]
        merged[decoded > 0] = 1
    return merged


def load_agent_seed(pred_path: Path) -> dict[str, Any]:
    pred_json = json.loads(pred_path.read_text(encoding="utf-8"))
    source_item = pred_json.get("source_result_item") or {}
    frame_filename = source_item.get("actual_frame_filename")
    if frame_filename and Path(frame_filename).suffix.lower() == ".mp4":
        frame_index = source_item.get("actual_frame_index")
        if isinstance(frame_index, int) and not isinstance(frame_index, bool) and frame_index >= 0:
            frame_filename = f"{frame_index + 1:05d}.jpg"
    expr_id = next((value for value in (pred_json.get("expr_id"), pred_json.get("json_id"), source_item.get("expr_id"), source_item.get("json_id")) if value is not None), None)
    if not frame_filename:
        input_meta_path = pred_path.parent / "input_meta.json"
        if input_meta_path.exists():
            input_meta = json.loads(input_meta_path.read_text(encoding="utf-8"))
            frame_filename = input_meta.get("frame_filename")
            if expr_id is None:
                expr_id = next((input_meta[key] for key in ("expr_id", "json_id") if input_meta.get(key) is not None), None)
    if not frame_filename:
        raise ValueError(f"Could not determine seed frame filename from {pred_path}")
    if expr_id is None:
        expr_id = 0
    return {
        "frame_filename": frame_filename,
        "expr_id": int(expr_id),
        "mask": decode_agent_masks(pred_json),
        "object_name": pred_path.parent.name,
        "prompt": pred_json.get("input_prompt") or source_item.get("text_prompt") or source_item.get("prompt"),
        "pred_path": pred_path,
    }


def _resolve_video_dir(dataset_root: Path, dataset_key: str, video_id: str, rel_task_dir: Path | None = None) -> tuple[Path, str]:
    if dataset_key == "revos" and rel_task_dir is not None:
        candidate = dataset_root / rel_task_dir
        if candidate.exists():
            return candidate, str(rel_task_dir)

    if dataset_key == "jhmdb":
        rename_root = dataset_root / "Rename_Images"
        canonical = rename_root / Path(video_id.replace("\\", "/"))
        if canonical.is_dir():
            return canonical, canonical.name
        if rel_task_dir is not None and rel_task_dir.parts:
            candidate = rename_root / rel_task_dir
            if candidate.exists():
                return candidate, candidate.name
        if rename_root.exists():
            candidates = [p for p in rename_root.rglob(video_id) if p.is_dir()]
            if candidates:
                candidates.sort(key=lambda p: len(p.parts))
                return candidates[0], candidates[0].name
            if rel_task_dir is not None and rel_task_dir.parts:
                candidates = [p for p in rename_root.rglob(rel_task_dir.name) if p.is_dir()]
                if candidates:
                    candidates.sort(key=lambda p: len(p.parts))
                    return candidates[0], candidates[0].name
        return rename_root / video_id, video_id

    video_dir = dataset_root / "JPEGImages" / video_id
    if video_dir.exists():
        return video_dir, video_id

    if dataset_key == "reasonvos":
        first_sep = video_id.find("_")
        last_sep = video_id.rfind("_")
        if first_sep != -1 and last_sep != -1 and first_sep < last_sep:
            resolved_video_id = video_id[first_sep + 1:last_sep]
            resolved_video_dir = dataset_root / "JPEGImages" / resolved_video_id
            if resolved_video_dir.exists():
                return resolved_video_dir, resolved_video_id

    return video_dir, video_id


def process_group_generic(group: dict[str, Any], *, dataset_key: str, dataset_root: Path, output_root: Path, tracker, score_thresh: float, overwrite: bool) -> dict[str, Any]:
    video_id = group["video_id"]
    json_id = group["json_id"]
    rel_task_dir = group.get("rel_task_dir")
    video_dir, resolved_video_id = _resolve_video_dir(dataset_root, dataset_key, video_id, rel_task_dir)
    frame_files = sorted_frame_files(video_dir)
    frame_name_to_index = {name: idx for idx, name in enumerate(frame_files)}
    if not frame_files:
        raise FileNotFoundError(f"No JPEG frames found in {video_dir}")

    output_video_id = video_id if dataset_key in {"reasonvos", "jhmdb"} else resolved_video_id
    if dataset_key == "revos" and rel_task_dir is not None:
        group_output_root = output_root / rel_task_dir / json_id
    else:
        group_output_root = output_root / output_video_id / json_id
    merge_dir = group_output_root / "merge_mask"

    object_specs = []
    for pred_path in group["pred_paths"]:
        object_dir = group_output_root / pred_path.parent.name
        # Directory name under agent output is the object name; always keep it on the
        # skip path so later code never KeyError on missing object_name.
        object_name = pred_path.parent.name
        cache_complete = all((object_dir / f"{Path(name).stem}.png").is_file() for name in frame_files)
        if cache_complete and not overwrite:
            object_specs.append(
                {
                    "skip": True,
                    "pred_path": pred_path,
                    "object_dir": object_dir,
                    "object_name": object_name,
                }
            )
            continue
        seed = load_agent_seed(pred_path)
        frame_filename = seed["frame_filename"]
        if frame_filename not in frame_name_to_index:
            raise ValueError(f"Frame {frame_filename} from {pred_path} not found in {video_dir}")
        object_specs.append(
            {
                "skip": False,
                "pred_path": pred_path,
                "object_dir": object_dir,
                "frame_filename": frame_filename,
                "frame_idx": frame_name_to_index[frame_filename],
                "init_mask": seed["mask"],
                "object_name": seed.get("object_name") or object_name,
                "prompt": seed["prompt"],
            }
        )

    per_object_outputs: list[dict[str, Any]] = []
    for obj_idx, spec in enumerate(object_specs, start=1):
        object_name = f"{spec.get('object_name') or spec['pred_path'].parent.name}_obj_{obj_idx}"
        if spec.get("skip"):
            per_object_outputs.append({"object_name": object_name, "label_id": obj_idx, "mask_dir": spec["object_dir"], "outputs": None, "skipped": True})
            continue
        outputs = propagate_object_masks(tracker, video_dir=video_dir, init_frame_idx=spec["frame_idx"], init_mask=spec["init_mask"], score_thresh=score_thresh)
        for frame_idx, frame_file in enumerate(frame_files):
            frame_stem = Path(frame_file).stem
            mask = outputs.get(frame_idx)
            if mask is None:
                mask = np.zeros_like(spec["init_mask"], dtype=np.uint8)
            save_binary_mask(spec["object_dir"] / f"{frame_stem}.png", mask)
        meta = {"video_id": video_id, "json_id": json_id, "object_name": object_name, "seed_frame_filename": spec["frame_filename"], "seed_frame_index": spec["frame_idx"], "prompt": spec["prompt"], "source_pred_json": str(spec["pred_path"]), "num_frames": len(frame_files)}
        (spec["object_dir"] / "propagation_meta.json").write_text(json.dumps(meta, ensure_ascii=False, indent=2))
        per_object_outputs.append({"object_name": object_name, "label_id": obj_idx, "mask_dir": spec["object_dir"], "outputs": outputs, "skipped": False})

    for frame_idx, frame_file in enumerate(frame_files):
        frame_stem = Path(frame_file).stem
        merged = None
        for obj in per_object_outputs:
            mask_path = obj["mask_dir"] / f"{frame_stem}.png"
            if obj["outputs"] is None and mask_path.is_file():
                mask = (np.array(Image.open(mask_path)) > 0).astype(np.uint8)
            elif obj["outputs"] is not None:
                mask = obj["outputs"].get(frame_idx)
                if mask is None:
                    continue
            else:
                continue
            if merged is None:
                merged = np.zeros_like(mask, dtype=np.uint8)
            merged[mask > 0] = np.uint8(1)
        if merged is None:
            sample_image = Image.open(video_dir / frame_file)
            merged = np.zeros((sample_image.height, sample_image.width), dtype=np.uint8)
        save_binary_mask(merge_dir / f"{frame_stem}.png", merged)

    summary = {"video_id": output_video_id, "json_id": json_id, "num_objects": len(per_object_outputs), "num_frames": len(frame_files), "output_root": str(group_output_root), "source_agent_root": str(group["pred_paths"][0].parents[3]) if len(group["pred_paths"][0].parents) >= 4 else str(group["pred_paths"][0].parent)}
    (group_output_root / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2))
    return summary


def _a2d_object_output_dir(output_root: Path, video_id: str, expr_id: str, object_name: str) -> Path:
    return output_root / video_id / expr_id / object_name


def _a2d_merge_output_dir(output_root: Path, video_id: str, expr_id: str) -> Path:
    return output_root / video_id / expr_id / "merge_mask"


def _jhmdb_object_output_dir(output_root: Path, action_name: str, video_id: str, object_name: str, json_id: str = "0") -> Path:
    return output_root / action_name / video_id / json_id / object_name


def _jhmdb_merge_output_dir(output_root: Path, action_name: str, video_id: str, json_id: str = "0") -> Path:
    return output_root / action_name / video_id / json_id / "merge_mask"


def _resolve_a2d_video_path(dataset_root: Path, video_id: str) -> Path:
    candidates = [
        dataset_root / "Release" / "clips320H" / f"{video_id}.mp4",
        dataset_root / f"{video_id}.mp4",
        dataset_root / "clips320H" / f"{video_id}.mp4",
    ]
    for candidate in candidates:
        if candidate.exists():
            return candidate
    return candidates[0]


def _save_a2d_prediction_json(path: Path, *, image_id: str, mask: np.ndarray, score: float, category_id: int = 1) -> None:
    payload = {
        "image_id": image_id,
        "category_id": category_id,
        "segmentation": _mask_to_rle(mask),
        "score": float(score),
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")


def _load_a2d_prediction_json(path: Path) -> dict[str, Any]:
    data = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(data, dict):
        raise ValueError(f"Invalid A2D prediction json: {path}")
    return data


def _load_a2d_prediction_mask(path: Path) -> tuple[np.ndarray, float]:
    data = _load_a2d_prediction_json(path)
    segmentation = data.get("segmentation")
    if not isinstance(segmentation, dict):
        raise ValueError(f"Invalid segmentation in A2D prediction json: {path}")
    mask = _decode_rle_to_mask(segmentation)
    score = float(data.get("score", 0.0))
    return mask, score


def _scored_cache_is_current(group_root: Path) -> bool:
    try:
        summary = json.loads((group_root / "summary.json").read_text(encoding="utf-8"))
        return summary.get("score_method") == SCORE_METHOD
    except (OSError, ValueError, TypeError):
        return False


def _load_scored_cache(object_dir: Path, target_frames: list[int], *, current: bool) -> dict[int, dict[str, Any]] | None:
    if not current or not target_frames:
        return None
    outputs = {}
    try:
        for frame in target_frames:
            image_path = object_dir / f"{frame:05d}.png"
            json_path = object_dir / f"{frame:05d}.json"
            prediction = _load_a2d_prediction_json(json_path)
            score = float(prediction["score"])
            if not np.isfinite(score) or not 0.0 <= score <= 1.0:
                return None
            with Image.open(image_path) as image:
                mask = (np.asarray(image.convert("L")) > 0).astype(np.uint8)
            outputs[frame] = {"mask": mask, "score": score}
    except (OSError, ValueError, TypeError, KeyError):
        return None
    return outputs


def _merge_scored_masks(frame_outputs: list[dict[str, Any]], base_mask: np.ndarray) -> tuple[np.ndarray, float]:
    merged = np.zeros_like(base_mask, dtype=np.uint8)
    weighted_score_sum = 0.0
    foreground_area_sum = 0
    for output in frame_outputs:
        mask = np.asarray(output["mask"], dtype=np.uint8)
        merged[mask > 0] = 1
        area = int(np.count_nonzero(mask))
        weighted_score_sum += area * float(output["score"])
        foreground_area_sum += area
    return merged, weighted_score_sum / foreground_area_sum if foreground_area_sum else 0.0


def _propagate_a2d_object_masks(
    tracker,
    *,
    video_path: Path,
    init_frame_idx: int,
    init_mask: np.ndarray,
    score_thresh: float,
    target_frame_indices: list[int] | None = None,
) -> dict[int, dict[str, Any]]:
    return propagate_object_masks_with_scores(
        tracker, video_dir=video_path, init_frame_idx=init_frame_idx,
        init_mask=init_mask, score_thresh=score_thresh,
        target_frame_indices=target_frame_indices,
    )


def process_group_a2d(group: dict[str, Any], *, dataset_root: Path, output_root: Path, tracker, score_thresh: float, overwrite: bool, annotation_path: Path | None = None) -> dict[str, Any]:
    video_id = str(group["video_id"])
    json_id = str(group["json_id"])
    annotation_map_by_video_expr = _load_a2d_annotation_map(dataset_root, annotation_path)
    video_path = _resolve_a2d_video_path(dataset_root, video_id)
    if not video_path.exists() and "\\" in video_id:
        video_path = _resolve_a2d_video_path(dataset_root, video_id.split("\\")[-1])
    if not video_path.exists() and "/" in video_id:
        video_path = _resolve_a2d_video_path(dataset_root, video_id.split("/")[-1])
    if not video_path.exists():
        raise FileNotFoundError(f"A2D video not found: {video_path}")

    object_infos: list[dict[str, Any]] = []
    for pred_path in group["pred_paths"]:
        seed = load_agent_seed(pred_path)
        frame_idx_1_based = _frame_name_to_index_1_based(seed["frame_filename"])
        if frame_idx_1_based is None or frame_idx_1_based < 1:
            raise ValueError(f"Unsupported A2D seed frame filename: {seed['frame_filename']}")
        expr_id = int(json_id)
        target_frames = _sorted_unique_ints(annotation_map_by_video_expr.get((video_id, expr_id), []))
        if not target_frames:
            raise ValueError(f"No A2D evaluation frames for {video_id}/{expr_id}")
        if any(frame < 1 for frame in target_frames):
            raise ValueError(f"A2D evaluation frames must be one-based: {target_frames}")
        object_infos.append({"pred_path": pred_path, "object_name": seed["object_name"], "prompt": seed["prompt"], "expr_id": expr_id, "seed_frame_idx": frame_idx_1_based - 1, "seed_frame_1_based": frame_idx_1_based, "target_frames": target_frames, "init_mask": seed["mask"]})

    if not object_infos:
        raise ValueError(f"No A2D objects found for group {video_id}/{json_id}")

    output_group_root = output_root / video_id / json_id
    cache_current = _scored_cache_is_current(output_group_root)
    object_outputs_by_frame: dict[int, list[dict[str, Any]]] = defaultdict(list)
    expression_frames = sorted({frame_idx for info in object_infos for frame_idx in info["target_frames"] if int(frame_idx) > 0})
    summary_items: list[dict[str, Any]] = []

    for obj_idx, info in enumerate(object_infos, start=1):
        object_name = info['object_name']
        object_dir = _a2d_object_output_dir(output_root, video_id, json_id, object_name)
        object_dir.mkdir(parents=True, exist_ok=True)
        requested_frames = [int(frame_idx) for frame_idx in info["target_frames"] if int(frame_idx) > 0]
        frame_outputs = _load_scored_cache(object_dir, requested_frames, current=cache_current and not overwrite)
        existing_outputs = frame_outputs is not None
        if frame_outputs is None:
            frame_outputs = {}
            propagated = _propagate_a2d_object_masks(tracker, video_path=video_path, init_frame_idx=info["seed_frame_idx"], init_mask=info["init_mask"], score_thresh=score_thresh, target_frame_indices=[frame - 1 for frame in requested_frames])
            for target_frame_1_based in requested_frames:
                frame_result = propagated.get(target_frame_1_based - 1)
                mask = np.asarray(frame_result["mask"], dtype=np.uint8) if frame_result is not None else np.zeros_like(info["init_mask"], dtype=np.uint8)
                confidence = float(frame_result["score"]) if frame_result is not None else 0.0
                frame_outputs[target_frame_1_based] = {"mask": mask, "score": confidence}
                frame_base = f"{target_frame_1_based:05d}"
                save_binary_mask(object_dir / f"{frame_base}.png", mask)
                _save_a2d_prediction_json(object_dir / f"{frame_base}.json", image_id=_build_a2d_image_id(video_id, target_frame_1_based, info["expr_id"]), mask=mask, score=confidence)

        for target_frame_1_based, frame_output in frame_outputs.items():
            object_outputs_by_frame[int(target_frame_1_based)].append(frame_output)
        summary_items.append({"object_index": obj_idx, "object_name": object_name, "status": "cached" if existing_outputs else "saved", "output_dir": str(object_dir), "num_frames": len(requested_frames)})

    merge_dir = _a2d_merge_output_dir(output_root, video_id, json_id)
    merge_dir.mkdir(parents=True, exist_ok=True)
    base_mask = object_infos[0]["init_mask"]
    for target_frame_1_based in expression_frames:
        frame_objects = object_outputs_by_frame.get(int(target_frame_1_based), [])
        merge_mask, merge_score = _merge_scored_masks(frame_objects, base_mask)
        frame_base = f"{target_frame_1_based:05d}"
        save_binary_mask(merge_dir / f"{frame_base}.png", merge_mask)
        _save_a2d_prediction_json(merge_dir / f"{frame_base}.json", image_id=_build_a2d_merge_image_id(video_id, target_frame_1_based, expr_id), mask=merge_mask, score=merge_score)

    summary = {"video_id": video_id, "json_id": json_id, "num_objects": len(object_infos), "output_root": str(output_group_root), "video_path": str(video_path), "requested_frames": expression_frames, "score_method": SCORE_METHOD, "items": summary_items}
    output_group_root.mkdir(parents=True, exist_ok=True)
    (output_group_root / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    return summary


def _parse_devices(device_arg: str | None) -> list[str]:
    if device_arg:
        devices = [d.strip() for d in device_arg.split(",") if d.strip()]
        if devices:
            return devices
    if torch.cuda.is_available():
        return [f"cuda:{idx}" for idx in range(torch.cuda.device_count())]
    return ["cpu"]


def _resolve_num_workers(requested: int, device_count: int) -> int:
    if requested > 0:
        return requested
    if torch.cuda.is_available():
        return max(device_count, 1)
    return 1


def _chunk_groups(groups: list[dict[str, Any]], num_chunks: int) -> list[list[dict[str, Any]]]:
    chunks: list[list[dict[str, Any]]] = [[] for _ in range(num_chunks)]
    for idx, group in enumerate(groups):
        chunks[idx % num_chunks].append(group)
    return chunks


def process_group_jhmdb(group: dict[str, Any], *, dataset_root: Path, output_root: Path, tracker, score_thresh: float, overwrite: bool, annotation_path: Path | None = None) -> dict[str, Any]:
    video_id = str(group["video_id"])
    json_id = str(group["json_id"])
    video_dir, resolved_video_id = _resolve_video_dir(dataset_root, "jhmdb", video_id, group.get("rel_task_dir"))
    action_name = video_dir.parent.name
    frame_files = _sorted_frame_files(video_dir)
    frame_name_to_index = {name: idx for idx, name in enumerate(frame_files)}
    if not frame_files:
        raise FileNotFoundError(f"No image frames found in {video_dir}")

    annotation_map = _load_jhmdb_annotation_map(dataset_root, annotation_path)
    target_frames = annotation_map.get((video_id, _normalize_a2d_name(video_id)), [])
    if not target_frames:
        target_frames = annotation_map.get((resolved_video_id, _normalize_a2d_name(resolved_video_id)), [])
    if not target_frames:
        raise ValueError(f"No JHMDB evaluation frames for {video_id}")
    frame_number_to_index = {_frame_name_to_index_1_based(name): index for index, name in enumerate(frame_files)}
    if any(frame not in frame_number_to_index or frame < 1 for frame in target_frames):
        raise ValueError(f"JHMDB evaluation frames not found in {video_dir}: {target_frames}")

    object_infos = []
    for pred_path in group["pred_paths"]:
        seed = load_agent_seed(pred_path)
        frame_idx_1_based = _frame_name_to_index_1_based(seed["frame_filename"])
        if frame_idx_1_based is None or seed["frame_filename"] not in frame_name_to_index:
            raise ValueError(f"Unsupported JHMDB seed frame filename: {seed['frame_filename']}")
        object_infos.append({"pred_path": pred_path, "object_name": pred_path.parent.name, "frame_idx": frame_name_to_index[seed["frame_filename"]], "frame_1_based": frame_idx_1_based, "init_mask": seed["mask"]})

    group_output_root = output_root / action_name / resolved_video_id / json_id
    merge_dir = _jhmdb_merge_output_dir(output_root, action_name, resolved_video_id, json_id)
    cache_current = _scored_cache_is_current(group_output_root)
    summary_items = []
    object_outputs_by_frame: dict[int, list[dict[str, Any]]] = defaultdict(list)
    if not object_infos:
        raise ValueError(f"No JHMDB objects found for group {video_id}/{json_id}")

    for obj_idx, info in enumerate(object_infos, start=1):
        object_dir = _jhmdb_object_output_dir(output_root, action_name, resolved_video_id, info["object_name"], json_id)
        object_dir.mkdir(parents=True, exist_ok=True)
        cached = _load_scored_cache(object_dir, target_frames, current=cache_current and not overwrite)
        if cached is not None:
            for frame, result in cached.items():
                object_outputs_by_frame[frame].append(result)
            summary_items.append({"object_index": obj_idx, "object_name": info["object_name"], "status": "cached", "output_dir": str(object_dir)})
            continue
        propagated = propagate_object_masks_with_scores(tracker, video_dir=video_dir, init_frame_idx=info["frame_idx"], init_mask=info["init_mask"], score_thresh=score_thresh, target_frame_indices=[frame_number_to_index[frame] for frame in target_frames])
        for frame in target_frames:
            frame_result = propagated.get(frame_number_to_index[frame])
            if frame_result is None:
                mask = np.zeros_like(info["init_mask"], dtype=np.uint8)
                confidence = 0.0
            else:
                mask = np.asarray(frame_result["mask"], dtype=np.uint8)
                confidence = float(frame_result["score"])
            frame_stem = f"{frame:05d}"
            save_binary_mask(object_dir / f"{frame_stem}.png", mask)
            _save_a2d_prediction_json(object_dir / f"{frame_stem}.json", image_id=_build_jhmdb_image_id(resolved_video_id, frame), mask=mask, score=confidence)
            object_outputs_by_frame[frame].append({"mask": mask, "score": confidence})
        summary_items.append({"object_index": obj_idx, "object_name": info["object_name"], "status": "saved", "output_dir": str(object_dir), "requested_frames": target_frames})

    merge_dir.mkdir(parents=True, exist_ok=True)
    for frame_idx_1_based in target_frames:
        merged, merge_score = _merge_scored_masks(object_outputs_by_frame.get(int(frame_idx_1_based), []), object_infos[0]["init_mask"])
        frame_stem = f"{frame_idx_1_based:05d}"
        save_binary_mask(merge_dir / f"{frame_stem}.png", merged)
        _save_a2d_prediction_json(merge_dir / f"{frame_stem}.json", image_id=_build_jhmdb_image_id(resolved_video_id, frame_idx_1_based), mask=merged, score=merge_score)

    summary = {"video_id": resolved_video_id, "json_id": json_id, "num_objects": len(object_infos), "output_root": str(group_output_root), "requested_frames": target_frames, "score_method": SCORE_METHOD, "items": summary_items}
    group_output_root.mkdir(parents=True, exist_ok=True)
    (group_output_root / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    return summary


def _worker_main(worker_id: int, device: str, groups: list[dict[str, Any]], *, dataset_key: str, dataset_root: str, output_root: str, sam3_official_root: str, checkpoint: str, score_thresh: float, overwrite: bool, progress_queue, annotation_path: str | None = None) -> dict[str, int]:
    if device.startswith("cuda:"):
        os.environ["CUDA_DEVICE_ORDER"] = "PCI_BUS_ID"
        os.environ["CUDA_VISIBLE_DEVICES"] = device.split(":", 1)[1]
        device_name = "cuda"
        device_tag = device
    elif device == "cuda":
        os.environ.setdefault("CUDA_DEVICE_ORDER", "PCI_BUS_ID")
        device_name = "cuda"
        device_tag = "cuda"
    else:
        device_name = "cpu"
        device_tag = "cpu"

    _, build_sam3_video_model = import_sam3_builders(Path(sam3_official_root))
    tracker = build_video_tracker(build_sam3_video_model, checkpoint, device_name)

    success_count = 0
    error_count = 0
    for group in groups:
        prefix = f"{group['video_id']}/{group['json_id']}"
        try:
            if dataset_key == "a2d":
                summary = process_group_a2d(group, dataset_root=Path(dataset_root), output_root=Path(output_root), tracker=tracker, score_thresh=score_thresh, overwrite=overwrite, annotation_path=Path(annotation_path) if annotation_path else None)
            elif dataset_key == "jhmdb":
                summary = process_group_jhmdb(group, dataset_root=Path(dataset_root), output_root=Path(output_root), tracker=tracker, score_thresh=score_thresh, overwrite=overwrite, annotation_path=Path(annotation_path) if annotation_path else None)
            else:
                summary = process_group_generic(group, dataset_key=dataset_key, dataset_root=Path(dataset_root), output_root=Path(output_root), tracker=tracker, score_thresh=score_thresh, overwrite=overwrite)
            success_count += 1
            saved_prefix = f"{summary['video_id']}/{group['json_id']}"
            print(f"saved {saved_prefix} -> {summary['output_root']} [{device_tag}]")
            progress_queue.put(True)
        except Exception as exc:
            error_count += 1
            print(f"error {prefix}: {type(exc).__name__}: {exc}")
            progress_queue.put(False)
    return {"success_count": success_count, "error_count": error_count}


def _run_single_worker(groups: list[dict[str, Any]], dataset_root: Path, output_root: Path, args: argparse.Namespace, dataset_key: str) -> tuple[int, int]:
    _, build_sam3_video_model = import_sam3_builders(Path(args.sam3_official_root))
    tracker = build_video_tracker(build_sam3_video_model, args.checkpoint, args.device)
    success_count = 0
    error_count = 0
    for group in groups:
        prefix = f"{group['video_id']}/{group['json_id']}"
        try:
            if dataset_key == "a2d":
                summary = process_group_a2d(group, dataset_root=dataset_root, output_root=output_root, tracker=tracker, score_thresh=args.score_thresh, overwrite=args.overwrite, annotation_path=resolve_meta_json_path(dataset_key, dataset_root, args.meta_json))
            elif dataset_key == "jhmdb":
                summary = process_group_jhmdb(group, dataset_root=dataset_root, output_root=output_root, tracker=tracker, score_thresh=args.score_thresh, overwrite=args.overwrite, annotation_path=resolve_meta_json_path(dataset_key, dataset_root, args.meta_json))
            else:
                summary = process_group_generic(group, dataset_key=dataset_key, dataset_root=dataset_root, output_root=output_root, tracker=tracker, score_thresh=args.score_thresh, overwrite=args.overwrite)
            success_count += 1
            saved_prefix = f"{summary['video_id']}/{group['json_id']}"
            print(f"saved {saved_prefix} -> {summary['output_root']} [{args.device or 'auto'}]")
            print(f"progress: {success_count}/{len(groups)}")
        except Exception as exc:
            error_count += 1
            print(f"error {prefix}: {exc}")
    return success_count, error_count


def _run_multi_worker(groups: list[dict[str, Any]], dataset_root: Path, args: argparse.Namespace, num_workers: int, output_root: Path, dataset_key: str) -> tuple[int, int]:
    if not torch.cuda.is_available():
        return _run_single_worker(groups, dataset_root, output_root, args, dataset_key)

    devices = _parse_devices(args.device)

    worker_count = min(max(num_workers, 1), len(devices), max(len(groups), 1))
    devices = devices[:worker_count]
    chunks = _chunk_groups(groups, worker_count)

    ctx = get_context("spawn")
    manager = ctx.Manager()
    progress_queue = manager.Queue()
    processes = []
    for worker_id, chunk in enumerate(chunks):
        if not chunk:
            continue
        p = ctx.Process(
            target=_worker_main,
            args=(worker_id, devices[worker_id], chunk),
            kwargs={
                "dataset_key": dataset_key,
                "dataset_root": str(dataset_root),
                "annotation_path": str(resolve_meta_json_path(dataset_key, dataset_root, args.meta_json)) if dataset_key in {"a2d", "jhmdb"} else None,
                "output_root": str(output_root),
                "sam3_official_root": args.sam3_official_root,
                "checkpoint": args.checkpoint,
                "score_thresh": args.score_thresh,
                "overwrite": args.overwrite,
                "progress_queue": progress_queue,
            },
        )
        p.start()
        processes.append(p)

    success_count = 0
    error_count = 0
    completed = 0
    total = len(groups)
    while any(p.is_alive() for p in processes) or not progress_queue.empty():
        try:
            succeeded = progress_queue.get(timeout=0.2)
            completed += 1
            success_count += int(succeeded)
            error_count += int(not succeeded)
            print(f"progress: {completed}/{total}")
        except Exception:
            pass

    for p in processes:
        p.join()
    # A crashed worker may never report its pending groups.
    error_count += max(total - completed, 0)
    manager.shutdown()
    return success_count, error_count


def main() -> int:
    args = parse_args()
    dataset_key = args.dataset.strip().lower()
    cfg = get_dataset_config(dataset_key)
    agent_dataset_path = AGENT_DATASET_PATHS[dataset_key]
    model_name = safe_name(os.environ.get("SAM3_AGENT_MODEL", DEFAULT_MODEL))
    agent_root = Path(args.agent_root or f"./outputs/{agent_dataset_path}/sam3_agent/{model_name}")
    dataset_root = Path(args.dataset_root or cfg.dataset_root)
    output_root = Path(args.mask_root or MASK_ROOTS[dataset_key]) / args.exp_name
    if not agent_root.is_dir():
        raise FileNotFoundError(f"Agent output root not found: {agent_root}; pass --agent-root for a custom model")

    only_video_ids = set(args.only_video_id or [])
    only_json_ids = set(args.only_json_id or [])
    groups = list_agent_groups(agent_root, only_video_ids or None, only_json_ids or None, dataset_key=dataset_key)
    if args.limit_groups is not None:
        groups = groups[: args.limit_groups]

    print(f"planned_groups: {len(groups)}")
    print(f"output_root: {output_root}")
    if groups:
        first = groups[0]
        print(f"first_group: video_id={first['video_id']} json_id={first['json_id']} num_objects={len(first['pred_paths'])}")
    if args.dry_run:
        return 0

    devices = _parse_devices(args.device)
    num_workers = _resolve_num_workers(args.num_workers, len(devices))
    if num_workers <= 1 or len(devices) <= 1 or not torch.cuda.is_available():
        if args.device and args.device.startswith("cuda:"):
            args.device = args.device.split(",")[0].strip()
        success_count, error_count = _run_single_worker(groups, dataset_root, output_root, args, dataset_key)
    else:
        success_count, error_count = _run_multi_worker(groups, dataset_root, args, num_workers, output_root, dataset_key)

    print(json.dumps({"planned_groups": len(groups), "success_count": success_count, "error_count": error_count, "output_root": str(output_root.resolve())}, ensure_ascii=False, indent=2))
    return 0 if error_count == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
