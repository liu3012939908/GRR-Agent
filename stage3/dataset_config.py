"""Dataset registration, paths and task identities shared by Stage3 commands."""
from __future__ import annotations

import json
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from datasets import DATASET_CONFIGS, get_dataset_config, resolve_meta_json_path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SUPPORTED_DATASETS = frozenset(DATASET_CONFIGS)


def dataset_output_root(dataset: str) -> Path:
    key = get_dataset_config(dataset).name
    if key == "mevis":
        return Path("outputs/mevis/valid")
    if key == "mevis_u":
        return Path("outputs/mevis/valid_u")
    return Path("outputs") / key


def _resolve(default: str | Path, override: str | Path | None = None) -> Path:
    if override is not None:
        return Path(override).expanduser().resolve()
    value = Path(default).expanduser()
    return value.resolve() if value.is_absolute() else (PROJECT_ROOT / value).resolve()


@dataclass(frozen=True)
class Stage3Paths:
    dataset: str
    dataset_root: Path
    meta_json: Path
    batch_root: Path
    output_root: Path
    agent_root: Path
    scan_json: Path
    refine_batch_root: Path
    refine_agent_root: Path
    refine_scan_json: Path
    final_mask_root: Path


def resolve_stage3_paths(
    dataset: str,
    *,
    batch_root: str | Path | None = None,
    dataset_root: str | Path | None = None,
    meta_json: str | Path | None = None,
    output_root: str | Path | None = None,
    agent_root: str | Path | None = None,
    model: str | None = None,
) -> Stage3Paths:
    cfg = get_dataset_config(dataset)
    # This module is lightweight: resolving paths must not load SAM3 or torch.
    from stage2.run_sam3_agent_from_batch_result import DEFAULT_MODEL, safe_name

    output = _resolve(dataset_output_root(cfg.name), output_root)
    model_name = safe_name(model or os.environ.get("SAM3_AGENT_MODEL") or DEFAULT_MODEL)
    return Stage3Paths(
        dataset=cfg.name,
        dataset_root=_resolve(cfg.dataset_root, dataset_root),
        meta_json=_resolve(resolve_meta_json_path(cfg.name, dataset_root, None), meta_json),
        batch_root=_resolve(output / "batch_ark_video_qa_iterative", batch_root),
        output_root=output,
        agent_root=_resolve(output / "sam3_agent" / model_name, agent_root),
        scan_json=output / "scan_initial.json",
        refine_batch_root=output / "batch_ark_video_qa_refine1",
        refine_agent_root=output / "refine1" / "sam3_agent" / model_name,
        refine_scan_json=output / "scan_refine1.json",
        final_mask_root=output / "mask_output",
    )


def iter_batch_results(batch_root: Path) -> list[Path]:
    """Read task JSON files without interpreting summaries/logs as expressions."""
    paths = []
    ignored_names = {"run_summary.json", "summary.json", "stage1_tokens.json", "stage2_tokens.json", "_build_summary.json"}
    for path in sorted(batch_root.rglob("*.json")):
        relative = path.relative_to(batch_root)
        if len(relative.parts) < 2 or any(part.startswith("_") for part in relative.parts[:-1]) or path.name in ignored_names:
            continue
        try:
            payload = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, ValueError) as exc:
            raise ValueError(f"Cannot read Stage1 task JSON: {path}") from exc
        if isinstance(payload, dict) and isinstance(payload.get("results"), list):
            paths.append(path)
    return paths


def batch_group_identity(
    dataset: str,
    batch_root: Path,
    batch_json_path: Path,
    source: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Match Stage2's on-disk group key, including composite/nested video IDs."""
    key = get_dataset_config(dataset).name
    source = source if source is not None else json.loads(batch_json_path.read_text(encoding="utf-8"))
    relative_dir = batch_json_path.relative_to(batch_root).parent
    return {
        "video_id": relative_dir.as_posix(),
        "json_id": batch_json_path.stem,
        "source_video_id": str(source.get("video_id") or relative_dir.as_posix()).replace("\\", "/"),
        "vid_id": source.get("vid_id"),
        "rel_task_dir": relative_dir if key in {"revos", "jhmdb"} else None,
        "batch_json_path": batch_json_path,
    }


def video_id_aliases(video_id: str, source: dict[str, Any] | None = None) -> set[str]:
    """Use the same physical/composite video filters throughout Stage3."""
    canonical = str(video_id).replace("\\", "/")
    aliases = {canonical, Path(canonical).name}
    for key in ("video_id", "source_video_id", "vid_id"):
        value = (source or {}).get(key)
        if value is not None and str(value):
            aliases.add(str(value).replace("\\", "/"))
    return aliases
