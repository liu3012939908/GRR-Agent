#!/usr/bin/env python3

from __future__ import annotations

import argparse
import json
import shutil
import sys
import zipfile
from pathlib import Path

if __package__ in {None, ""}:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
try:
    import pycocotools.mask as mask_utils
except ModuleNotFoundError as exc:
    if exc.name not in {"pycocotools", "pycocotools.mask"}:
        raise
    mask_utils = None
from PIL import Image

from datasets import DATASET_CONFIGS, extract_video_frame_to_jpeg, get_dataset_config, get_video_dir, list_frames, load_tasks_from_meta, resolve_meta_json_path
from stage3.dataset_config import dataset_output_root, resolve_stage3_paths

SUPPORTED_DATASETS = frozenset(DATASET_CONFIGS)
DATASET_OUTPUT_ROOTS = {key: dataset_output_root(key).as_posix() for key in SUPPORTED_DATASETS}
DATASET_BATCH_PATHS = {key: (dataset_output_root(key) / "batch_ark_video_qa_iterative").as_posix() for key in SUPPORTED_DATASETS}
REPORT_JSON_NAMES = {"run_summary.json", "stage1_tokens.json", "stage2_tokens.json", "summary.json", "_build_summary.json"}

REF_DAVIS_ANNO_DIRS = [f"anno_{idx}" for idx in range(4)]
A2D_JHMDB_JSON_OUTPUTS = {
    "a2d": "a2d.json",
    "jhmdb": "jhmdb.json",
}


def save_black_mask(mask_path: Path, size_hw: tuple[int, int]) -> None:
    """Save a full-black mask with the expected image size."""
    h, w = size_hw
    mask_path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(np.zeros((h, w), dtype=np.uint8)).save(mask_path)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Create submission_text-style folders: <video>/<json_id>/*.png from "
            "final merged masks, filling missing groups/frames with black masks."
        )
    )
    parser.add_argument(
        "--dataset",
        default="mevis",
        choices=sorted(SUPPORTED_DATASETS),
        help="Dataset name used to auto-resolve batch, dataset and mask roots",
    )
    parser.add_argument("--batch-root", default=None, help="Override the dataset batch root")
    parser.add_argument("--dataset-root", default=None, help="Override the dataset frame root")
    parser.add_argument("--meta-json", default=None, help="Override the annotation metadata independently of the frame root")
    parser.add_argument("--final-mask-root", default=None, help="Override the final merged mask root")
    parser.add_argument(
        "--output-dir",
        default=None,
        help="Directory where submission_text_final/ and submission.zip will be created",
    )
    parser.add_argument(
        "--submission-dir",
        default="Annotations",
        help="Folder name or path for generated submission masks",
    )
    parser.add_argument(
        "--submission-zip",
        default="Annotations.zip",
        help="Path for the generated zip file",
    )
    parser.add_argument(
        "--make-zip",
        action="store_true",
        help="Generate the final zip archive after building the submission directory",
    )
    parser.add_argument("--overwrite", action="store_true")
    return parser.parse_args()


def list_expected_groups(batch_root: Path) -> list[tuple[str, str]]:
    groups = []
    for path in sorted(batch_root.glob("*/*.json")):
        if path.parent.name == "_errors" or path.name in REPORT_JSON_NAMES:
            continue
        groups.append((path.parent.name, path.stem))
    return groups


def list_expected_groups_a2d_jhmdb(batch_root: Path, dataset_key: str) -> list[tuple[str, ...]]:
    groups: list[tuple[str, ...]] = []
    if dataset_key == "jhmdb":
        for path in sorted(batch_root.glob("*/*/*.json")):
            if path.parent.name == "_errors" or path.name == "run_summary.json":
                continue
            action_name = path.parent.parent.name
            video_id = path.parent.name
            groups.append((action_name, video_id, path.stem))
    else:
        for path in sorted(batch_root.glob("*/*.json")):
            if path.parent.name == "_errors" or path.name == "run_summary.json":
                continue
            groups.append((path.parent.name, path.stem))
    seen: set[tuple[str, ...]] = set()
    deduped: list[tuple[str, ...]] = []
    for group in groups:
        if group not in seen:
            seen.add(group)
            deduped.append(group)
    return deduped


def list_expected_groups_revos(batch_root: Path) -> tuple[list[tuple[str, ...]], dict[str, int]]:
    """
    List all expected groups for REVOS dataset with nested structure.
    Mirrors the MEVIS-style batch scan, but keeps all nested folders.
    Returns the valid path hierarchy tuples plus scan statistics.
    Format: (..., video_id, json_id)
    Example: ('OVIS', 'train', '0b02886a', '0')
    """
    groups = []
    stats = {
        "all_json": 0,
        "excluded_errors": 0,
        "excluded_run_summary": 0,
        "valid_group_json": 0,
    }
    for path in sorted(batch_root.glob("**/*.json")):
        stats["all_json"] += 1
        if "_errors" in path.parts:
            stats["excluded_errors"] += 1
            continue
        if path.name in REPORT_JSON_NAMES or len(path.relative_to(batch_root).parts) < 2:
            stats["excluded_run_summary"] += 1
            continue

        relative = path.relative_to(batch_root)
        stats["valid_group_json"] += 1
        parts = relative.parts[:-1] + (path.stem,)
        groups.append(parts)
    return groups, stats


def numeric_key(name: str):
    stem = Path(name).stem
    try:
        return (0, int(stem))
    except ValueError:
        return (1, stem)


def expected_frame_files(video_path: Path) -> list[str]:
    if video_path.is_file() and video_path.suffix.lower() == ".mp4":
        try:
            import cv2
        except ImportError as exc:
            raise RuntimeError("opencv-python is required for mp4 datasets like A2D") from exc
        cap = cv2.VideoCapture(str(video_path))
        if not cap.isOpened():
            raise RuntimeError(f"Cannot open video file: {video_path}")
        total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
        cap.release()
        if total <= 0:
            raise RuntimeError(f"No frames found in video file: {video_path}")
        return [f"{idx + 1:05d}.jpg" for idx in range(total)]
    frames = list_frames(video_path)
    return [p.name for p in frames]


def resolve_video_dir(dataset_root: Path, dataset_key: str, video_id: str) -> tuple[Path, str]:
    """Resolve the directory that stores RGB frames for a video.

    ReasonVOS batch ids can be composite strings like ``burst_0LHWF_3``:
    the prefix before the first underscore is the source name, the suffix
    after the last underscore is the target/object id, and the middle part is
    the actual frame folder name.
    """

    candidate = dataset_root / "JPEGImages" / video_id
    if candidate.exists():
        return candidate, video_id

    if dataset_key == "reasonvos":
        first_sep = video_id.find("_")
        last_sep = video_id.rfind("_")
        if first_sep != -1 and last_sep != -1 and first_sep < last_sep:
            base_video_id = video_id[first_sep + 1:last_sep]
            fallback = dataset_root / "JPEGImages" / base_video_id
            if fallback.exists():
                print(f"[WARN] Resolved ReasonVOS video id {video_id} -> {base_video_id}")
                return fallback, base_video_id

    return candidate, video_id


def resolve_dataset_paths(dataset: str, batch_root: str | None, dataset_root: str | None, final_mask_root: str | None, output_dir: str | None) -> tuple[Path, Path, Path, Path]:
    paths = resolve_stage3_paths(dataset, batch_root=batch_root, dataset_root=dataset_root)
    final_masks = Path(final_mask_root).resolve() if final_mask_root else paths.final_mask_root
    output = Path(output_dir).resolve() if output_dir else paths.output_root
    return paths.batch_root, paths.dataset_root, final_masks, output


def get_project_root() -> Path:
    script_dir = Path(__file__).parent.resolve()
    return script_dir.parent


def build_black_entry(image_id: str, size_hw: tuple[int, int], score: float = 0.0) -> dict[str, object]:
    if mask_utils is None:
        raise ModuleNotFoundError("Install pycocotools to encode A2D/JHMDB predictions")
    h, w = size_hw
    mask = np.zeros((h, w), dtype=np.uint8)
    rle = mask_utils.encode(np.asfortranarray(mask))
    rle["counts"] = rle["counts"].decode("ascii")
    return {
        "image_id": image_id,
        "category_id": 1,
        "segmentation": {"size": [h, w], "counts": rle["counts"]},
        "score": score,
    }


def load_merge_mask_entries(merge_dir: Path) -> list[dict]:
    entries: list[dict] = []
    for json_path in sorted(merge_dir.glob("*.json")):
        if json_path.name == "_build_summary.json":
            continue
        if not json_path.is_file():
            continue
        entries.append(json.loads(json_path.read_text(encoding="utf-8")))
    return entries


def build_mask_entry(image_id: str, mask_path: Path, score: float = 0.0) -> dict[str, object]:
    """Recover a PNG-only legacy mask without inventing a confidence value."""
    if mask_utils is None:
        raise ModuleNotFoundError("Install pycocotools to encode A2D/JHMDB predictions")
    with Image.open(mask_path) as image:
        mask = (np.asarray(image.convert("L")) > 0).astype(np.uint8)
    rle = mask_utils.encode(np.asfortranarray(mask))
    return {
        "image_id": image_id,
        "category_id": 1,
        "segmentation": {"size": list(mask.shape), "counts": rle["counts"].decode("ascii")},
        "score": float(score),
    }


def _find_frame_dir(dataset_root: Path, video_id: str, dataset_key: str, *, action_name: str | None = None, log: bool = False) -> Path | None:
    if dataset_key == "a2d":
        candidate = dataset_root / "Release" / "clips320H" / f"{video_id}.mp4"
        return candidate if candidate.exists() else None
    if dataset_key == "jhmdb" and action_name:
        candidate = dataset_root / "Rename_Images" / action_name / video_id
        return candidate if candidate.exists() else None

    candidates = [dataset_root / "JPEGImages" / video_id, dataset_root / video_id]
    for candidate in candidates:
        if candidate.exists():
            return candidate
    return None


def _normalize_string(value: object) -> str:
    return " ".join(str(value).strip().lower().split())


def _maybe_int(value: object) -> int | None:
    if isinstance(value, bool):
        return None
    if isinstance(value, int):
        return value
    if isinstance(value, float) and value.is_integer():
        return int(value)
    if isinstance(value, str) and value.strip().isdigit():
        return int(value.strip())
    return None


def _frame_idx_to_1_based(value: object) -> int | None:
    item = _maybe_int(value)
    if item is None:
        return None
    return item if item > 0 else None


def _load_a2d_annotation_map(meta_path: Path) -> dict[tuple[str, str], list[int]]:
    data = json.loads(meta_path.read_text(encoding="utf-8"))
    grouped: dict[tuple[str, str], set[int]] = {}

    if isinstance(data, list):
        for entry in data:
            if isinstance(entry, dict):
                video_id = entry.get("video_id") or entry.get("video") or entry.get("vid")
                expr_id = next((entry[k] for k in ("expression_id", "expr_id", "json_id") if entry.get(k) is not None), 0)
                frame_idx = next((entry[k] for k in ("frame_idx", "frame_index", "frame") if entry.get(k) is not None), None)
            elif isinstance(entry, (list, tuple)) and len(entry) >= 4:
                # A2D test annotations: [text_query, video_id, frame_idx, expr_id]
                _, video_id, frame_idx, expr_id = entry[:4]
            elif isinstance(entry, (list, tuple)) and len(entry) >= 3:
                video_id, frame_idx, expr_id = entry[:3]
            else:
                continue
            if video_id is None or frame_idx is None:
                continue
            normalized = _frame_idx_to_1_based(frame_idx)
            if normalized is None:
                continue
            grouped.setdefault((str(video_id), str(expr_id)), set()).add(normalized)
        print(f"[DEBUG] A2D annotation groups loaded: {len(grouped)}")
        return {k: sorted(v) for k, v in grouped.items()}

    raise ValueError(f"Unexpected A2D annotation schema in {meta_path}: expected a list of records")


def _load_jhmdb_annotation_map(meta_path: Path) -> dict[tuple[str, str, str], list[int]]:
    data = json.loads(meta_path.read_text(encoding="utf-8"))
    grouped: dict[tuple[str, str, str], set[int]] = {}

    if isinstance(data, list):
        for entry in data:
            if isinstance(entry, dict):
                action = entry.get("action_name") or entry.get("action") or entry.get("class_name")
                video_id = entry.get("video_id") or entry.get("video")
                frame_idx = next((entry[k] for k in ("frame_idx", "frame_index", "frame") if entry.get(k) is not None), None)
                expr_id = next((entry[k] for k in ("expression_id", "json_id") if entry.get(k) is not None), 0)
            elif isinstance(entry, (list, tuple)) and len(entry) >= 5:
                video_id, chosen_frame_path, _video_masks_path, _video_total_frames, _text_query = entry[:5]
                frame_path = Path(str(chosen_frame_path).replace("\\", "/"))
                parts = frame_path.parts
                try:
                    action = parts[parts.index("Rename_Images") + 1]
                except (ValueError, IndexError):
                    action = parts[-3] if len(parts) >= 3 else None
                frame_idx = frame_path.stem
                expr_id = 0
            else:
                continue
            if action is None or video_id is None or frame_idx is None:
                continue
            normalized = _frame_idx_to_1_based(frame_idx)
            if normalized is None:
                continue
            grouped.setdefault((_normalize_string(action), str(video_id), str(expr_id)), set()).add(normalized)
        print(f"[DEBUG] JHMDB annotation groups loaded: {len(grouped)}")
        return {k: sorted(v) for k, v in grouped.items()}

    raise ValueError(f"Unexpected JHMDB annotation schema in {meta_path}: expected a list of records")


def aggregate_a2d_jhmdb_submission(dataset_key: str, batch_root: Path, dataset_root: Path, final_mask_root: Path, meta_path: Path | None = None) -> dict:
    aggregated: list[dict] = []
    used_black_groups: list[dict] = []
    completed_groups: list[dict] = []

    meta_path = meta_path or resolve_meta_json_path(dataset_key, dataset_root, None)
    a2d_ann_map = _load_a2d_annotation_map(meta_path) if dataset_key == "a2d" else {}
    jhmdb_ann_map = _load_jhmdb_annotation_map(meta_path) if dataset_key == "jhmdb" else {}
    # Failed Stage1 tasks must still receive zero-score black predictions.
    expected_groups = sorted(a2d_ann_map if dataset_key == "a2d" else jhmdb_ann_map)
    missing_score_image_ids: list[str] = []

    for group in expected_groups:
        if dataset_key == "jhmdb":
            action_name, video_id, json_id = group
        else:
            video_id, json_id = group
            action_name = None
        video_path = _find_frame_dir(dataset_root, video_id, dataset_key, action_name=action_name)
        if video_path is None:
            raise FileNotFoundError(f"Missing video for action={action_name}, video_id={video_id}, dataset_root={dataset_root}")
        frame_files = expected_frame_files(video_path)
        if not frame_files:
            print(f"[WARN] No frames found for {video_id}")
            continue
        if video_path.is_file() and video_path.suffix.lower() == ".mp4":
            import cv2
            cap = cv2.VideoCapture(str(video_path))
            first_ok, first_image = cap.read()
            cap.release()
            if not first_ok or first_image is None:
                raise RuntimeError(f"Failed to read first frame from video file: {video_path}")
            size_hw = (first_image.shape[0], first_image.shape[1])
        else:
            with Image.open(video_path / frame_files[0]) as first_image:
                size_hw = (first_image.height, first_image.width)

        if dataset_key == "jhmdb":
            src_merge_dir = final_mask_root / action_name / video_id / json_id / "merge_mask"
            ann_key = (_normalize_string(action_name), str(video_id), str(json_id))
            annotated_frame_indices = jhmdb_ann_map.get(ann_key, [])
        else:
            src_merge_dir = final_mask_root / video_id / json_id / "merge_mask"
            ann_key = (str(video_id), str(json_id))
            annotated_frame_indices = a2d_ann_map.get(ann_key, [])

        entries = load_merge_mask_entries(src_merge_dir)
        entries_by_frame = {entry.get("image_id"): entry for entry in entries if isinstance(entry, dict)}
        frame_file_by_number = {int(Path(name).stem): name for name in frame_files if Path(name).stem.isdigit()}
        used_black = False
        for frame_1 in annotated_frame_indices:
            if frame_1 not in frame_file_by_number:
                raise ValueError(f"Annotation frame {frame_1} is absent from {video_path}")
            frame_file = frame_file_by_number[frame_1]
            frame_stem = Path(frame_file).stem
            png_name = f"{frame_stem}.png"
            if dataset_key == "a2d":
                image_id = f"v_{video_id}_f_{int(frame_stem)}_i_{json_id}" if frame_stem.isdigit() else f"v_{video_id}_f_{frame_stem}_i_{json_id}"
            else:
                image_id = f"v_{video_id}_f_{int(frame_stem)}" if frame_stem.isdigit() else f"v_{video_id}_f_{frame_stem}"
            src_mask = src_merge_dir / png_name
            entry = entries_by_frame.get(image_id)
            if entry is not None:
                aggregated.append(entry)
            elif src_mask.exists():
                aggregated.append(build_mask_entry(image_id, src_mask))
                missing_score_image_ids.append(image_id)
            else:
                used_black = True
                aggregated.append(build_black_entry(image_id, size_hw))
        item = {"video_id": video_id, "json_id": json_id, "annotated_frame_indices": annotated_frame_indices}
        if dataset_key == "jhmdb":
            item["action_name"] = action_name
        (used_black_groups if used_black else completed_groups).append(item)

    return {
        "merged_json": str((final_mask_root.parent / A2D_JHMDB_JSON_OUTPUTS[dataset_key]).resolve()),
        "total_groups": len(expected_groups),
        "groups_using_any_black_mask": len(used_black_groups),
        "fully_from_final_masks": len(completed_groups),
        "used_black_groups": used_black_groups,
        "num_merged_entries": len(aggregated),
        "meta_json": str(meta_path.resolve()),
        "missing_score_image_ids": missing_score_image_ids,
        "merged_entries": aggregated,
    }


def _expected_group_records(batch_root: Path, dataset_key: str, meta_path: Path | None) -> list[dict]:
    """Describe expected output keys independently of successful earlier stages."""
    if meta_path is None:
        if dataset_key == "revos":
            groups, _ = list_expected_groups_revos(batch_root)
            return [{"video_id": Path(*group[:-1]).as_posix(), "json_id": group[-1], "frame_video_id": Path(*group[:-1]).as_posix(), "video_info": {}} for group in groups]
        return [{"video_id": video_id, "json_id": json_id, "frame_video_id": video_id, "video_info": {}} for video_id, json_id in list_expected_groups(batch_root)]
    metadata = json.loads(meta_path.read_text(encoding="utf-8"))
    videos = metadata.get("videos") if isinstance(metadata, dict) else None
    if not isinstance(videos, dict):
        raise ValueError(f"Expected videos mapping in {meta_path}")
    records = []
    for task in load_tasks_from_meta(meta_path):
        physical_video_id = str(task["video_id"])
        output_video_id = str(task.get("vid_id") or physical_video_id) if dataset_key == "reasonvos" else physical_video_id
        records.append({"video_id": output_video_id, "json_id": str(task["expression_id"]), "frame_video_id": physical_video_id, "video_info": videos[physical_video_id]})
    return records


def _submission_frames_and_size(dataset_root: Path, dataset_key: str, record: dict) -> tuple[list[str], tuple[int, int]]:
    info = record["video_info"]
    declared_frames = info.get("frames")
    video_id = record["frame_video_id"]
    video_dir = get_video_dir(dataset_key, dataset_root, video_id)
    if dataset_key == "reasonvos" and not video_dir.is_dir():
        video_dir, _ = resolve_video_dir(dataset_root, dataset_key, video_id)
    disk_frames = None
    if isinstance(declared_frames, list) and declared_frames:
        png_names = [f"{Path(str(name)).stem}.png" for name in declared_frames]
    else:
        disk_frames = expected_frame_files(video_dir)
        png_names = [f"{Path(name).stem}.png" for name in disk_frames]
    if not png_names or len(png_names) != len(set(png_names)):
        raise ValueError(f"Invalid or duplicate frame names for {video_id}")
    height, width = _maybe_int(info.get("height")), _maybe_int(info.get("width"))
    if height and height > 0 and width and width > 0:
        return png_names, (height, width)
    disk_frames = disk_frames if disk_frames is not None else expected_frame_files(video_dir)
    first = next((name for name in disk_frames if Path(name).stem == Path(png_names[0]).stem), None)
    if first is None:
        raise FileNotFoundError(f"First metadata frame {png_names[0]} absent from {video_dir}")
    with Image.open(video_dir / first) as image:
        return png_names, (image.height, image.width)


def process_generic_dataset(batch_root: Path, dataset_root: Path, final_mask_root: Path, submission_dir: Path, *, dataset_key: str, meta_path: Path | None = None) -> dict:
    expected = _expected_group_records(batch_root, dataset_key, meta_path)
    used_black, complete = [], []
    missing_frame_count = 0
    for record in expected:
        video_id, json_id = record["video_id"], record["json_id"]
        png_names, size_hw = _submission_frames_and_size(dataset_root, dataset_key, record)
        source = final_mask_root / video_id / json_id / "merge_mask"
        destination = submission_dir / video_id / json_id
        destination.mkdir(parents=True, exist_ok=True)
        missing = []
        for name in png_names:
            src_mask, dst_mask = source / name, destination / name
            if src_mask.is_file():
                with Image.open(src_mask) as image:
                    if image.size != (size_hw[1], size_hw[0]):
                        raise ValueError(f"Mask size {image.size} disagrees with RGB size {(size_hw[1], size_hw[0])}: {src_mask}")
                shutil.copy2(src_mask, dst_mask)
            else:
                save_black_mask(dst_mask, size_hw)
                missing.append(name)
        item = {"video_id": video_id, "json_id": json_id}
        if missing:
            missing_frame_count += len(missing)
            used_black.append({**item, "missing_frame_count": len(missing), "all_frames_black": len(missing) == len(png_names)})
        else:
            complete.append(item)
    return {"status": "success", "submission_dir": str(submission_dir.resolve()), "total_groups": len(expected), "video_count": len({item["video_id"] for item in expected}), "groups_using_any_black_mask": len(used_black), "fully_from_final_masks": len(complete), "missing_frame_count": missing_frame_count, "used_black_groups": used_black}


def process_revos_dataset(batch_root: Path, dataset_root: Path, final_mask_root: Path, submission_dir: Path, meta_path: Path | None = None) -> dict:
    return process_generic_dataset(batch_root, dataset_root, final_mask_root, submission_dir, dataset_key="revos", meta_path=meta_path)


def process_ref_davis_dataset(batch_root: Path, dataset_root: Path, final_mask_root: Path, submission_dir: Path, meta_path: Path | None = None) -> dict:
    records = _expected_group_records(batch_root, "ref-davis", meta_path)
    by_video: dict[str, list[dict]] = {}
    for record in records:
        by_video.setdefault(record["video_id"], []).append(record)
    palette = get_voc_palette()
    missing_counts: dict[tuple[str, str], int] = {}
    for video_id, video_records in sorted(by_video.items()):
        png_names, (height, width) = _submission_frames_and_size(dataset_root, "ref-davis", video_records[0])
        expressions = video_records[0]["video_info"].get("expressions", {})
        objects: dict[int, dict[int, str]] = {}
        for record in video_records:
            exp_id = record["json_id"]
            if not exp_id.isdigit():
                raise ValueError(f"Ref-DAVIS expression id must be numeric: {video_id}/{exp_id}")
            exp_info = expressions.get(exp_id, {}) if isinstance(expressions, dict) else {}
            label = _maybe_int(exp_info.get("obj_id"))
            label = int(exp_id) // 4 + 1 if label is None else label
            if not 1 <= label <= 255:
                raise ValueError(f"Invalid Ref-DAVIS object label: {video_id}/{exp_id}: {label}")
            annotation = int(exp_id) % 4
            slots = objects.setdefault(label, {})
            if annotation in slots:
                raise ValueError(f"Duplicate Ref-DAVIS object/annotator: {video_id}/{label}/{annotation}")
            slots[annotation] = exp_id
        for annotation, anno_dir in enumerate(REF_DAVIS_ANNO_DIRS):
            destination = submission_dir / anno_dir / video_id
            destination.mkdir(parents=True, exist_ok=True)
            for name in png_names:
                merged = np.zeros((height, width), dtype=np.uint8)
                for label, slots in sorted(objects.items()):
                    exp_id = slots.get(annotation)
                    src_mask = final_mask_root / video_id / exp_id / "merge_mask" / name if exp_id is not None else None
                    if src_mask is None or not src_mask.is_file():
                        key = (video_id, exp_id if exp_id is not None else f"object_{label}/anno_{annotation}")
                        missing_counts[key] = missing_counts.get(key, 0) + 1
                        continue
                    with Image.open(src_mask) as image:
                        mask = np.asarray(image.convert("L"))
                    if mask.shape != (height, width):
                        raise ValueError(f"Wrong Ref-DAVIS mask shape {mask.shape}: {src_mask}")
                    # Deterministic overlap resolution agrees with the old argmax:
                    # the first object label wins a tie between binary masks.
                    merged[(mask > 0) & (merged == 0)] = label
                image = Image.fromarray(merged)
                image.putpalette(palette)
                image.save(destination / name)
    return {"status": "success", "submission_dir": str(submission_dir.resolve()), "total_processed_groups": len(by_video) * 4, "total_input_expressions": len(records), "video_count": len(by_video), "missing_frame_count": sum(missing_counts.values()), "missing_expressions": [{"video_id": video_id, "expression_id": exp_id, "missing_frame_count": count} for (video_id, exp_id), count in sorted(missing_counts.items())]}


def get_voc_palette() -> list[int]:
    """生成经典的 PASCAL VOC 调色板"""
    palette = [0] * (256 * 3)
    for j in range(256):
        lab = j
        r, g, b = 0, 0, 0
        i = 0
        while lab > 0:
            r |= (((lab >> 0) & 1) << (7 - i))
            g |= (((lab >> 1) & 1) << (7 - i))
            b |= (((lab >> 2) & 1) << (7 - i))
            i += 1
            lab >>= 3
        palette[j * 3] = r
        palette[j * 3 + 1] = g
        palette[j * 3 + 2] = b
    return palette


def main() -> int:
    args = parse_args()
    dataset_key = args.dataset.strip().lower()
    batch_root, dataset_root, final_mask_root, output_dir = resolve_dataset_paths(
        dataset_key,
        args.batch_root,
        args.dataset_root,
        args.final_mask_root,
        args.output_dir,
    )
    # =================  DEBUG  =================
    print(f"[DEBUG] Project root: {get_project_root()}")
    print(f"[DEBUG] Dataset: {dataset_key}")
    print(f"[DEBUG] Batch root: {batch_root}")
    print(f"[DEBUG] Batch root exists: {batch_root.exists()}")
    if batch_root.exists():
        json_count = sum(1 for p in batch_root.glob("**/*.json") if "_errors" not in p.parts and p.name != "run_summary.json")
        print(f"[DEBUG] JSON files in batch_root (excluding run_summary/_errors): {json_count}")
    print(f"[DEBUG] Dataset root: {dataset_root}")
    print(f"[DEBUG] Dataset root exists: {dataset_root.exists()}")
    print(f"[DEBUG] Final mask root: {final_mask_root}")
    print(f"[DEBUG] Final mask root exists: {final_mask_root.exists()}")
    print(f"[DEBUG] Output dir: {output_dir}")
    
    submission_dir = Path(args.submission_dir)
    if not submission_dir.is_absolute():
        submission_dir = output_dir / submission_dir
    submission_zip = Path(args.submission_zip)
    if not submission_zip.is_absolute():
        submission_zip = output_dir / submission_zip
    meta_path = resolve_stage3_paths(dataset_key, dataset_root=dataset_root, meta_json=args.meta_json).meta_json

    if dataset_key in {"a2d", "jhmdb"}:
        summary = aggregate_a2d_jhmdb_submission(dataset_key, batch_root, dataset_root, final_mask_root, meta_path)
        if summary["missing_score_image_ids"]:
            print("[WARN] PNG-only legacy predictions have no saved confidence; assigned score 0. Rerun Stage2 propagation to save SAM3 scores.")
        merged_json_path = output_dir / A2D_JHMDB_JSON_OUTPUTS[dataset_key]
        merged_json_path.parent.mkdir(parents=True, exist_ok=True)
        merged_json_path.write_text(json.dumps(summary["merged_entries"], ensure_ascii=False, indent=2), encoding="utf-8")
        print(f"[INFO] Saved merged json to {merged_json_path}")
        summary_log = {k: v for k, v in summary.items() if k != "merged_entries"}
        summary_log["merged_json"] = str(merged_json_path.resolve())
        print(json.dumps(summary_log, ensure_ascii=False, indent=2))
        return 0

    if submission_dir.exists() and args.overwrite:
        shutil.rmtree(submission_dir)
    submission_dir.mkdir(parents=True, exist_ok=True)
    output_dir.mkdir(parents=True, exist_ok=True)

    if dataset_key == "revos":
        summary = process_revos_dataset(batch_root, dataset_root, final_mask_root, submission_dir, meta_path)
    elif dataset_key == "ref-davis":
        summary = process_ref_davis_dataset(batch_root, dataset_root, final_mask_root, submission_dir, meta_path)
    else:
        summary = process_generic_dataset(batch_root, dataset_root, final_mask_root, submission_dir, dataset_key=dataset_key, meta_path=meta_path)

    (submission_dir / "_build_summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")

    if args.make_zip:
        if submission_zip.exists() and args.overwrite:
            submission_zip.unlink()
        with zipfile.ZipFile(submission_zip, "w", compression=zipfile.ZIP_DEFLATED) as zf:
            for path in sorted(submission_dir.rglob("*")):
                if path.name == "_build_summary.json":
                    continue
                if path.is_file():
                    zf.write(path, arcname=str(path.relative_to(submission_dir)))
        print(f"saved_zip: {submission_zip.resolve()}")

    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
