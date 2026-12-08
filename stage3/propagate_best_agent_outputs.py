#!/usr/bin/env python3
"""选择最佳可用级输出并传播相应的掩码"""

from __future__ import annotations

import argparse
import json
import os
import sys
from multiprocessing import get_context
from pathlib import Path
from typing import Any

if __package__ in {None, ""}:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

try:
    import torch
except ImportError:
    torch = None

from datasets import DATASET_CONFIGS
from stage3.dataset_config import batch_group_identity, iter_batch_results, resolve_stage3_paths, video_id_aliases

DEFAULT_CHECKPOINT = os.environ.get("SAM3_CHECKPOINT", "checkpoints/sam3.pt")


def process_group_a2d(*args, **kwargs):
    from stage2.generate_sam3_masks_from_agent import process_group_a2d as run
    return run(*args, **kwargs)


def process_group_jhmdb(*args, **kwargs):
    from stage2.generate_sam3_masks_from_agent import process_group_jhmdb as run
    return run(*args, **kwargs)


def process_group_generic(*args, **kwargs):
    from stage2.generate_sam3_masks_from_agent import process_group_generic as run
    return run(*args, **kwargs)


def import_sam3_builders(*args, **kwargs):
    from stage2.generate_sam3_masks_from_bbox import import_sam3_builders as run
    return run(*args, **kwargs)


def build_video_tracker(*args, **kwargs):
    from stage2.generate_sam3_masks_from_bbox import build_video_tracker as run
    return run(*args, **kwargs)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Choose the best available agent stage per group (initial, refine1, fallback) "
            "according to scan reports and propagate masks with the official SAM3 tracker."
        )
    )
    parser.add_argument("--base-batch-root", default=None)
    parser.add_argument("--initial-agent-root", default=None)
    parser.add_argument("--initial-scan-json", default=None)
    parser.add_argument("--refine1-agent-root", default=None)
    parser.add_argument("--refine1-scan-json", default=None)
    parser.add_argument("--dataset", default="mevis", choices=sorted(DATASET_CONFIGS))
    parser.add_argument("--dataset-root", default=None)
    parser.add_argument("--meta-json", default=None)
    parser.add_argument("--output-root", default=None, help="Dataset artifact root; defaults follow --dataset")
    parser.add_argument("--model", default=None, help="Agent model directory; defaults to SAM3_AGENT_MODEL/Stage2 default")
    parser.add_argument("--mask-root", default=None)
    parser.add_argument("--exp-name", default="mask_output")
    parser.add_argument("--sam3-official-root", default="sam3_official")
    parser.add_argument("--checkpoint", default=DEFAULT_CHECKPOINT)
    parser.add_argument("--device", default=None, help="CUDA device(s), e.g. cuda:0,cuda:1; cpu is valid for --dry-run only")
    parser.add_argument("--score-thresh", type=float, default=0.0)
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--only-video-id", action="append")
    parser.add_argument("--only-json-id", action="append")
    parser.add_argument("--limit-groups", type=int)
    parser.add_argument("--dry-run", action="store_true", help="Inspect selection and paths without loading the model")
    parser.add_argument(
        "--num-workers",
        type=int,
        default=0,
        help="0 auto-detects CUDA count, 1 forces single-worker, >1 enables multi-worker parallelism",
    )
    return parser.parse_args()


def load_bad_group_set(path: Path) -> set[tuple[str, str]]:
    data = json.loads(path.read_text(encoding="utf-8"))
    return {(str(item["video_id"]).replace("\\", "/"), str(item["json_id"])) for item in data.get("group_badcases", [])}


def load_terminal_empty_group_set(path: Path) -> set[tuple[str, str]]:
    data = json.loads(path.read_text(encoding="utf-8"))
    return {(str(item["video_id"]).replace("\\", "/"), str(item["json_id"])) for item in data.get("terminal_empty_groups", [])}


def list_base_groups(batch_root: Path) -> list[tuple[str, str]]:
    return [(path.relative_to(batch_root).parent.as_posix(), path.stem)
            for path in iter_batch_results(batch_root)]


def process_group(group: dict[str, Any], *, dataset_key: str, annotation_path: Path | None = None, **kwargs) -> dict[str, Any]:
    if dataset_key == "a2d":
        return process_group_a2d(group, annotation_path=annotation_path, **kwargs)
    if dataset_key == "jhmdb":
        return process_group_jhmdb(group, annotation_path=annotation_path, **kwargs)
    return process_group_generic(group, dataset_key=dataset_key, **kwargs)


def pred_paths_for_group(agent_root: Path, video_id: str, json_id: str) -> list[Path]:
    return sorted((agent_root / video_id / json_id).glob("*_obj_*/pred.json"))


def _resolve_num_workers(requested: int) -> int:
    if requested > 0:
        return requested
    if torch is not None and torch.cuda.is_available():
        return max(torch.cuda.device_count(), 1)
    return 1


def _parse_devices(device: str | None) -> list[str]:
    if device:
        devices = [value.strip() for value in device.split(",") if value.strip()]
        if not devices or any(value != "cpu" and value != "cuda" and not (value.startswith("cuda:") and value[5:].isdigit()) for value in devices):
            raise ValueError(f"Invalid device selection: {device}")
        if "cpu" in devices and len(devices) > 1:
            raise ValueError("CPU cannot be mixed with CUDA devices")
        devices = ["cuda:0" if value == "cuda" else value for value in devices]
        if len(devices) != len(set(devices)):
            raise ValueError("Each CUDA device must be listed once")
        return devices
    if torch is not None and torch.cuda.is_available():
        return [f"cuda:{index}" for index in range(torch.cuda.device_count())]
    return ["cpu"]


def _validate_runtime_devices(devices: list[str]) -> None:
    if torch is None:
        raise RuntimeError("PyTorch with CUDA is required for propagation; --dry-run can inspect paths and selection without it")
    if "cpu" in devices or not torch.cuda.is_available():
        raise RuntimeError("The official SAM3 tracker requires CUDA for propagation; use --dry-run to inspect the pipeline on CPU")
    count = torch.cuda.device_count()
    for device in devices:
        if int(device.split(":")[1]) >= count:
            raise ValueError(f"CUDA device {device} is unavailable; {count} logical CUDA device(s) are visible")


def _chunk_groups(groups: list[dict[str, Any]], num_chunks: int) -> list[list[dict[str, Any]]]:
    chunks: list[list[dict[str, Any]]] = [[] for _ in range(num_chunks)]
    for idx, group in enumerate(groups):
        chunks[idx % num_chunks].append(group)
    return chunks


def _worker_main(
    worker_id: int,
    device: str,
    groups: list[dict[str, Any]],
    *,
    dataset_key: str,
    dataset_root: str,
    annotation_path: str | None,
    output_root: str,
    sam3_official_root: str,
    checkpoint: str,
    score_thresh: float,
    overwrite: bool,
) -> tuple[int, int, list[dict[str, str]]]:
    if device.startswith("cuda"):
        torch.cuda.set_device(device)

    _, build_sam3_video_model = import_sam3_builders(Path(sam3_official_root))
    tracker = build_video_tracker(build_sam3_video_model, checkpoint, device)

    success_count = 0
    error_count = 0
    selection_summary: list[dict[str, str]] = []
    for group in groups:
        prefix = f"{group['video_id']}/{group['json_id']}"
        try:
            summary = process_group(
                group,
                dataset_key=dataset_key,
                dataset_root=Path(dataset_root),
                annotation_path=Path(annotation_path) if annotation_path else None,
                output_root=Path(output_root),
                tracker=tracker,
                score_thresh=score_thresh,
                overwrite=overwrite,
            )
            success_count += 1
            selection_summary.append(
                {
                    "video_id": group["video_id"],
                    "json_id": group["json_id"],
                    "selected_stage": group["selected_stage"],
                    "output_root": summary["output_root"],
                }
            )
            print(f"saved {prefix} ({group['selected_stage']}) -> {summary['output_root']} [worker {worker_id}]")
        except Exception as exc:
            error_count += 1
            print(f"error {prefix}: {type(exc).__name__}: {exc}")
    return success_count, error_count, selection_summary


def _run_single_worker(selected_groups: list[dict[str, Any]], args: argparse.Namespace, output_root: Path) -> tuple[int, int, list[dict[str, str]]]:
    # SAM3 uses .cuda() internally, so its current device must match the model.
    torch.cuda.set_device(args.device)
    _, build_sam3_video_model = import_sam3_builders(Path(args.sam3_official_root))
    tracker = build_video_tracker(build_sam3_video_model, args.checkpoint, args.device)

    success_count = 0
    error_count = 0
    selection_summary: list[dict[str, str]] = []
    for group in selected_groups:
        prefix = f"{group['video_id']}/{group['json_id']}"
        try:
            summary = process_group(
                group,
                dataset_key=args.dataset.strip().lower(),
                dataset_root=Path(args.dataset_root),
                annotation_path=Path(args.meta_json) if args.meta_json else None,
                output_root=output_root,
                tracker=tracker,
                score_thresh=args.score_thresh,
                overwrite=args.overwrite,
            )
            success_count += 1
            selection_summary.append(
                {
                    "video_id": group["video_id"],
                    "json_id": group["json_id"],
                    "selected_stage": group["selected_stage"],
                    "output_root": summary["output_root"],
                }
            )
            print(f"saved {prefix} ({group['selected_stage']}) -> {summary['output_root']}")
        except Exception as exc:
            error_count += 1
            print(f"error {prefix}: {type(exc).__name__}: {exc}")
    return success_count, error_count, selection_summary


def _worker_entry(worker_id, device, groups, result_connection, kwargs) -> None:
    try:
        result_connection.send(_worker_main(worker_id, device, groups, **kwargs))
    except Exception as exc:
        print(f"worker {worker_id} failed: {type(exc).__name__}: {exc}")
        result_connection.send((0, len(groups), []))
    finally:
        result_connection.close()


def _run_multi_worker(selected_groups: list[dict[str, Any]], args: argparse.Namespace, num_workers: int, output_root: Path) -> tuple[int, int, list[dict[str, str]]]:
    if torch is None or not torch.cuda.is_available():
        return _run_single_worker(selected_groups, args, output_root)

    devices = getattr(args, "worker_devices", None) or _parse_devices(args.device)
    worker_count = min(max(num_workers, 1), len(devices), max(len(selected_groups), 1))
    chunks = _chunk_groups(selected_groups, worker_count)

    ctx = get_context("spawn")
    processes = []
    result_connections = []
    for worker_id, chunk in enumerate(chunks):
        if not chunk:
            continue
        receive_result, send_result = ctx.Pipe(duplex=False)
        worker_kwargs = {
                "dataset_key": args.dataset.strip().lower(),
                "dataset_root": str(args.dataset_root),
                "annotation_path": args.meta_json,
                "output_root": str(output_root),
                "sam3_official_root": args.sam3_official_root,
                "checkpoint": args.checkpoint,
                "score_thresh": args.score_thresh,
                "overwrite": args.overwrite,
            }
        p = ctx.Process(
            target=_worker_entry,
            args=(worker_id, devices[worker_id], chunk, send_result, worker_kwargs),
        )
        p.start()
        send_result.close()
        processes.append(p)
        result_connections.append((receive_result, len(chunk)))

    success_count = 0
    error_count = 0
    selection_summary: list[dict[str, str]] = []
    for p, (connection, group_count) in zip(processes, result_connections):
        try:
            successes, errors, summaries = connection.recv()
        except EOFError:
            successes, errors, summaries = 0, group_count, []
        finally:
            connection.close()
        p.join()
        success_count += successes
        error_count += errors
        selection_summary.extend(summaries)
    return success_count, error_count, selection_summary


def main() -> int:
    args = parse_args()
    paths = resolve_stage3_paths(
        args.dataset, batch_root=args.base_batch_root, dataset_root=args.dataset_root,
        meta_json=args.meta_json, output_root=getattr(args, "output_root", None),
        agent_root=args.initial_agent_root, model=getattr(args, "model", None),
    )
    args.dataset = paths.dataset
    args.dataset_root, args.meta_json = str(paths.dataset_root), str(paths.meta_json)
    args.base_batch_root = str(paths.batch_root)
    args.initial_agent_root = str(paths.agent_root)
    args.refine1_agent_root = str(Path(args.refine1_agent_root).resolve() if args.refine1_agent_root else paths.refine_agent_root)
    if not paths.batch_root.is_dir():
        raise FileNotFoundError(f"Stage1 batch root not found: {paths.batch_root}")
    if not paths.agent_root.is_dir() and not Path(args.refine1_agent_root).is_dir():
        raise FileNotFoundError(f"No agent output root found: {paths.agent_root}; pass --initial-agent-root for custom outputs")
    base_groups = list_base_groups(paths.batch_root)
    only_videos = {str(value).replace("\\", "/") for value in (getattr(args, "only_video_id", None) or [])}
    only_expressions = set(getattr(args, "only_json_id", None) or [])
    filtered_groups = []
    for video, expression in base_groups:
        if only_expressions and expression not in only_expressions:
            continue
        if only_videos:
            source = json.loads((paths.batch_root / video / f"{expression}.json").read_text(encoding="utf-8"))
            if not video_id_aliases(video, source) & only_videos:
                continue
        filtered_groups.append((video, expression))
    base_groups = filtered_groups
    limit = getattr(args, "limit_groups", None)
    if limit is not None:
        if limit < 0:
            raise ValueError("--limit-groups must be non-negative")
        base_groups = base_groups[:limit]

    initial_scan = Path(args.initial_scan_json).resolve() if args.initial_scan_json else paths.scan_json
    refine_scan = Path(args.refine1_scan_json).resolve() if args.refine1_scan_json else paths.refine_scan_json
    for explicit, path in ((args.initial_scan_json, initial_scan), (args.refine1_scan_json, refine_scan)):
        if explicit and not path.is_file():
            raise FileNotFoundError(f"Explicit scan report not found: {path}")
    initial_bad = load_bad_group_set(initial_scan) if initial_scan.is_file() else set()
    initial_terminal_empty = load_terminal_empty_group_set(initial_scan) if initial_scan.is_file() else set()
    # Unreviewed refinement is a fallback; it must not replace reviewed initial seeds.
    refine1_bad = load_bad_group_set(refine_scan) if refine_scan.is_file() else set(base_groups)

    selected_groups: list[dict[str, Any]] = []
    last_list: list[dict[str, str]] = []
    terminal_empty_groups: list[dict[str, str]] = []
    for video_id, json_id in base_groups:
        source_path = paths.batch_root / video_id / f"{json_id}.json"
        source = json.loads(source_path.read_text(encoding="utf-8"))
        identity = batch_group_identity(args.dataset, paths.batch_root, source_path, source)
        key = (video_id, json_id)
        if key in initial_terminal_empty or source.get("results") == []:
            terminal_empty_groups.append({"video_id": video_id, "json_id": json_id})
            continue

        initial_paths = pred_paths_for_group(Path(args.initial_agent_root), video_id, json_id)
        refine1_paths = pred_paths_for_group(Path(args.refine1_agent_root), video_id, json_id)
        if not initial_paths and not refine1_paths:
            last_list.append({"video_id": video_id, "json_id": json_id})
            continue

        if refine1_paths and key not in refine1_bad:
            chosen_stage = "refine1"
            chosen_root = Path(args.refine1_agent_root)
        elif initial_paths and key not in initial_bad:
            chosen_stage = "initial"
            chosen_root = Path(args.initial_agent_root)
        elif refine1_paths or initial_paths:
            chosen_stage = "fallback"
            chosen_root = Path(args.refine1_agent_root) if refine1_paths else Path(args.initial_agent_root)
        else:
            last_list.append({"video_id": video_id, "json_id": json_id})
            continue

        pred_paths = pred_paths_for_group(chosen_root, video_id, json_id)
        if not pred_paths:
            last_list.append({"video_id": video_id, "json_id": json_id})
            continue
        selected_groups.append(
            {
                "video_id": video_id,
                "json_id": json_id,
                "pred_paths": pred_paths,
                "rel_task_dir": identity["rel_task_dir"],
                "source_video_id": identity["source_video_id"],
                "selected_stage": chosen_stage,
            }
        )

    output_root = (Path(args.mask_root).resolve() if args.mask_root else paths.output_root) / args.exp_name
    args.worker_devices = _parse_devices(getattr(args, "device", None))
    args.device = args.worker_devices[0]
    num_workers = min(_resolve_num_workers(args.num_workers), len(args.worker_devices))
    dry_run = bool(getattr(args, "dry_run", False))
    if args.num_workers < 0:
        raise ValueError("--num-workers must be non-negative")
    if dry_run or not selected_groups:
        success_count, error_count, selection_summary = 0, 0, []
    else:
        _validate_runtime_devices(args.worker_devices)
        if num_workers <= 1:
            success_count, error_count, selection_summary = _run_single_worker(selected_groups, args, output_root)
        else:
            success_count, error_count, selection_summary = _run_multi_worker(selected_groups, args, num_workers, output_root)

    final_summary = {
        "selected_group_count": len(selected_groups),
        "last_list_count": len(last_list),
        "terminal_empty_group_count": len(terminal_empty_groups),
        "success_count": success_count,
        "error_count": error_count,
        "output_root": str(output_root.resolve()),
        "selection_summary": selection_summary,
        "last_list": last_list,
        "terminal_empty_groups": terminal_empty_groups,
        "dataset": args.dataset,
        "dataset_root": args.dataset_root,
        "meta_json": args.meta_json,
        "initial_scan_available": initial_scan.is_file(),
        "refine_scan_available": refine_scan.is_file(),
        "dry_run": dry_run,
    }
    if dry_run:
        final_summary["planned_groups"] = [
            {"video_id": group["video_id"], "json_id": group["json_id"],
             "selected_stage": group["selected_stage"], "pred_paths": [str(path) for path in group["pred_paths"]]}
            for group in selected_groups
        ]
        print(json.dumps(final_summary, ensure_ascii=False, indent=2))
        return 0
    summary_path = output_root / "_selection_summary.json"
    summary_path.parent.mkdir(parents=True, exist_ok=True)
    summary_path.write_text(json.dumps(final_summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"saved_selection_summary: {summary_path}")
    return 0 if error_count == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
