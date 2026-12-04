from __future__ import annotations

import base64
import json
import mimetypes
import os
import re
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Any


@dataclass(frozen=True)
class DatasetConfig:
    name: str
    dataset_root: str
    meta_json: str
    frame_layout: str  # "jpegimages" | "video_id_path"


DATASET_CONFIGS: dict[str, DatasetConfig] = {
    # Note: meta files are in repo ./dataset/*, but frame roots may be external; override with --dataset-root when needed.
    "mevis": DatasetConfig("mevis", "../../../dataset/RVOS/mevis/valid", "../../../dataset/RVOS/mevis/valid/meta_expressions.json", "jpegimages"),
    "mevis_u": DatasetConfig("mevis_u", "../../../dataset/RVOS/mevis/valid_u", "../../../dataset/RVOS/mevis/valid_u/meta_expressions.json", "jpegimages"),
    "reasonvos": DatasetConfig("reasonvos", "../../../dataset/RVOS/reasonvos", "../../../dataset/RVOS/reasonvos/meta_expressions.json", "jpegimages"),
    "long-rvos": DatasetConfig("long-rvos", "../../../dataset/RVOS/long-rvos/test", "../../../dataset/RVOS/long-rvos/test/meta_expressions.json", "jpegimages"),
    "ref-davis": DatasetConfig("ref-davis", "../../../dataset/RVOS/ref-davis/valid", "../../../dataset/RVOS/ref-davis/meta_expressions/valid/meta_expressions.json", "jpegimages"),
    "ref-youtube-vos": DatasetConfig("ref-youtube-vos", "../../../dataset/RVOS/ref-youtube-vos/valid", "../../../dataset/RVOS/ref-youtube-vos/meta_expressions/valid/meta_expressions_valid.json", "jpegimages"),
    "revos": DatasetConfig("revos", "../../../dataset/RVOS/revos", "../../../dataset/RVOS/revos/meta_expressions_valid_.json", "video_id_path"),
    "a2d": DatasetConfig("a2d", "../../../dataset/RVOS/a2d_sentences", "../../../dataset/RVOS/a2d_sentences/a2d_sentences_single_frame_test_annotations.json", "video_id_path"),
    "jhmdb": DatasetConfig("jhmdb", "../../../dataset/RVOS/jhmdb_sentences", "../../../dataset/RVOS/jhmdb_sentences/jhmdb_sentences_samples_metadata.json", "video_id_path"),
}


def get_dataset_config(dataset_name: str) -> DatasetConfig:
    key = dataset_name.strip().lower()
    if key not in DATASET_CONFIGS:
        raise ValueError(f"Unsupported dataset: {dataset_name}. Available: {sorted(DATASET_CONFIGS.keys())}")
    return DATASET_CONFIGS[key]


def resolve_dataset_root_and_meta(dataset_name: str, dataset_root: str | None, meta_json: str | None) -> tuple[str, str]:
    cfg = get_dataset_config(dataset_name)
    root = dataset_root if dataset_root else cfg.dataset_root
    meta = resolve_meta_json_path(dataset_name, root, meta_json)
    return root, str(meta)


def resolve_meta_json_path(
    dataset_name: str,
    dataset_root: str | Path | None,
    meta_json: str | Path | None,
) -> Path:
    """Match metadata selection across stages, independently of frame storage."""
    cfg = get_dataset_config(dataset_name)
    return Path(meta_json) if meta_json else Path(cfg.meta_json)


def get_video_dir(dataset_name: str, dataset_root: str | Path, video_id: str) -> Path:
    cfg = get_dataset_config(dataset_name)
    root = Path(dataset_root)
    key = dataset_name.strip().lower()
    if cfg.frame_layout == "jpegimages":
        return root / "JPEGImages" / video_id
    if cfg.frame_layout == "video_id_path":
        if key == "a2d":
            # A2D stores videos as mp4 files in Release/clips320H
            return root / "Release" / "clips320H" / f"{video_id}.mp4"
        if key == "jhmdb":
            # JHMDB frame dir is: Rename_Images/<action>/<video_id>
            # If video_id already carries subdir (action/video_id), use it directly.
            if "/" in video_id or "\\" in video_id:
                normalized = video_id.replace("\\", "/")
                return root / "Rename_Images" / Path(normalized)

            candidates = list((root / "Rename_Images").glob(f"*/{video_id}"))
            if candidates:
                return candidates[0]
            # no legacy fallback; keep canonical two-level structure
            return root / "Rename_Images" / "__NOT_FOUND__" / video_id
        return root / video_id
    raise ValueError(f"Unknown frame_layout: {cfg.frame_layout}")


def list_frames(video_path: Path) -> list[Path]:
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
        return [video_path] * total

    def frame_sort_key(p: Path) -> tuple[int, int | str, str]:
        stem = p.stem
        if stem.isdigit():
            return (0, int(stem), stem)
        m = re.search(r"(\d+)$", stem)
        if m:
            return (1, int(m.group(1)), stem)
        return (2, stem, stem)

    frame_patterns = ("*.jpg", "*.jpeg", "*.png", "*.bmp", "*.webp")
    frames: list[Path] = []
    for pattern in frame_patterns:
        frames.extend(video_path.glob(pattern))
    frames = sorted(frames, key=frame_sort_key)

    if not frames:
        raise FileNotFoundError(f"No image frames found in {video_path} (supported: {', '.join(frame_patterns)})")
    return frames


def extract_video_frame_to_jpeg(video_path: Path, frame_index: int) -> Path:
    try:
        import cv2
    except ImportError as exc:
        raise RuntimeError("opencv-python is required for mp4 datasets like A2D") from exc

    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise RuntimeError(f"Cannot open video file: {video_path}")
    cap.set(cv2.CAP_PROP_POS_FRAMES, max(0, int(frame_index)))
    ok, frame = cap.read()
    cap.release()
    if not ok or frame is None:
        raise RuntimeError(f"Failed to read frame {frame_index} from {video_path}")

    fd, temp_name = tempfile.mkstemp(suffix=".jpg", prefix="a2d_frame_")
    # Close the handle before OpenCV overwrites the file (required on Windows).
    os.close(fd)
    temp_path = Path(temp_name)

    # OpenCV's Windows imwrite cannot reliably open Unicode paths.
    ok, encoded_frame = cv2.imencode(".jpg", frame)
    if not ok:
        temp_path.unlink(missing_ok=True)
        raise RuntimeError(f"Failed to write temporary frame image: {temp_path}")
    try:
        temp_path.write_bytes(encoded_frame.tobytes())
    except Exception:
        temp_path.unlink(missing_ok=True)
        raise
    return temp_path


def frame_to_data_url(frame_path: Path, frame_index: int | None = None) -> str:
    if frame_path.suffix.lower() == ".mp4":
        if frame_index is None:
            raise ValueError("frame_index is required when frame_path is an mp4 file")
        extracted = extract_video_frame_to_jpeg(frame_path, frame_index)
        try:
            encoded = extracted.read_bytes()
        finally:
            extracted.unlink(missing_ok=True)
        return f"data:image/jpeg;base64,{base64.b64encode(encoded).decode('ascii')}"

    mime_type, _ = mimetypes.guess_type(frame_path.name)
    mime_type = mime_type or "image/jpeg"
    encoded = frame_path.read_bytes()
    return f"data:{mime_type};base64,{base64.b64encode(encoded).decode('ascii')}"


def load_tasks_from_meta(meta_json_path: Path, only_video_ids: set[str] | None = None) -> list[dict[str, Any]]:
    meta = json.loads(meta_json_path.read_text())
    tasks: list[dict[str, Any]] = []

    # Format A: {"videos": {...}} (MeViS/ReasonVOS/ReVOS-like)
    if isinstance(meta, dict) and "videos" in meta and isinstance(meta["videos"], dict):
        for video_id, video_info in meta["videos"].items():
            if only_video_ids and video_id not in only_video_ids:
                continue

            expressions = video_info["expressions"]

            # A1 (MeViS-like): expressions is dict
            if isinstance(expressions, dict):
                for expression_id, expression_info in sorted(expressions.items(), key=lambda item: int(item[0])):
                    tasks.append(
                        {
                            "video_id": video_id,
                            "expression_id": str(expression_id),
                            "target_event": expression_info["exp"],
                            "vid_id": video_info.get("vid_id"),
                        }
                    )
                continue

            # A2 (ReasonVOS/ReVOS-like): expressions is list
            if isinstance(expressions, list):
                for idx, expression_info in enumerate(expressions):
                    if not isinstance(expression_info, dict):
                        continue
                    exp_id = expression_info.get("exp_id", idx)
                    obj_id = expression_info.get("obj_id")
                    target_event = expression_info.get("exp_text") or expression_info.get("exp")
                    if not target_event:
                        continue

                    tasks.append(
                        {
                            "video_id": video_id,
                            "expression_id": str(exp_id),
                            "target_event": target_event,
                            "vid_id": f"{video_info.get('source', 'reasonvos')}_{video_id}_{obj_id}",
                            "obj_id": str(obj_id) if obj_id is not None else None,
                        }
                    )
                continue

            raise TypeError(f"Unsupported expressions type for video {video_id}: {type(expressions).__name__}")

        return tasks

    # Format B: list annotations (A2D/JHMDB)
    if isinstance(meta, list):
        grouped: dict[tuple[str, str], dict[str, Any]] = {}

        for row in meta:
            if not isinstance(row, list):
                continue

            # A2D row: [text_query, video_id, frame_idx, expression_id]
            if len(row) == 4:
                text_query, video_id, frame_idx, expression_id = row
                if not isinstance(video_id, str) or not isinstance(text_query, str):
                    continue
                if only_video_ids and video_id not in only_video_ids:
                    continue
                expr_id_str = str(expression_id)
                key = (video_id, expr_id_str)
                item = grouped.setdefault(
                    key,
                    {
                        "video_id": video_id,
                        "expression_id": expr_id_str,
                        "target_event": text_query.strip(),
                        "frame_indices": set(),
                    },
                )
                frame_1 = int(frame_idx)
                if frame_1 < 1:
                    raise ValueError(f"A2D annotation frame must be 1-based: {frame_idx}")
                item["frame_indices"].add(frame_1)
                continue

            # JHMDB row: [video_id, chosen_frame_path, video_masks_path, video_total_frames, text_query]
            if len(row) == 5:
                video_id, chosen_frame_path, _video_masks_path, _video_total_frames, text_query = row
                if not isinstance(video_id, str) or not isinstance(text_query, str) or not isinstance(chosen_frame_path, str):
                    continue
                normalized_path = Path(chosen_frame_path.replace("\\", "/"))
                frame_name = normalized_path.stem
                frame_idx = int(frame_name)
                if frame_idx < 1:
                    raise ValueError(f"JHMDB annotation frame must be 1-based: {frame_name}")

                parts = normalized_path.parts
                try:
                    rename_idx = parts.index("Rename_Images")
                    rel_video_dir = "/".join(parts[rename_idx + 1 : -1])
                except (ValueError, IndexError):
                    rel_video_dir = video_id

                if only_video_ids and not ({video_id, rel_video_dir} & only_video_ids):
                    continue

                # JHMDB evaluates one expression per video; use the same ID in
                # Stage1, propagation paths and the final COCO result.
                key = (rel_video_dir, "0")
                item = grouped.setdefault(
                    key,
                    {
                        "video_id": rel_video_dir,
                        "expression_id": "0",
                        "target_event": text_query.strip(),
                        "frame_indices": set(),
                    },
                )
                item["frame_indices"].add(frame_idx)
                continue

        for (video_id, expr_id), item in grouped.items():
            task: dict[str, Any] = {
                "video_id": item.get("video_id", video_id),
                "expression_id": str(item.get("expression_id", expr_id)),
                "target_event": item["target_event"],
            }
            frame_indices = sorted(item.get("frame_indices", []))
            if frame_indices:
                task["eval_frame_indices"] = frame_indices
            tasks.append(task)

        return tasks

    raise TypeError(f"Unsupported meta format at {meta_json_path}")
