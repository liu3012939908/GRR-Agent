#!/usr/bin/env python3
"""Run iterative Ark video QA in batch for every event in meta_expressions.json."""

from __future__ import annotations

import argparse
import json
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from datasets import extract_video_frame_to_jpeg, get_video_dir, load_tasks_from_meta, resolve_dataset_root_and_meta

from stage1.run_ark_video_qa_iterative import (
    DEFAULT_BASE_URL,
    DEFAULT_MODEL,
    RequestBundle,
    build_prompt_text,
    build_result_payload,
    iterative_inference,
    list_frames,
    normalize_result_records,
    prepare_request,
    save_json,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Run one iterative inference per video/event pair from meta_expressions.json "
            "and save one JSON result file per pair."
        )
    )
    parser.add_argument("--dataset", default="mevis", help="Dataset key, e.g. mevis, revos, reasonvos")
    parser.add_argument("--meta-json", default=None, help="Override meta_expressions json path")
    parser.add_argument("--dataset-root", default=None, help="Override dataset root path")
    parser.add_argument("--error-dir", default="outputs/batch_ark_video_qa_iterative/_errors")
    parser.add_argument("--output-dir", default="outputs/batch_ark_video_qa_iterative")
    parser.add_argument("--response-format", choices=("json", "text"), default="json")
    parser.add_argument("--model", default=DEFAULT_MODEL)
    parser.add_argument("--base-url", default=DEFAULT_BASE_URL)
    parser.add_argument("--sample-count", type=int)

    parser.add_argument("--max-turn", type=int, default=3)
    parser.add_argument("--empty-answer-confirm-turns", type=int, default=1)
    parser.add_argument("--coarse-samples", type=int, default=10)
    parser.add_argument("--medium-samples", type=int, default=15)
    parser.add_argument("--fine-samples", type=int, default=25)

    parser.add_argument("--parallel", type=int, default=1)
    parser.add_argument("--limit", type=int)
    parser.add_argument("--only-video-id", action="append")
    parser.add_argument("--retry-errors-only", action="store_true")
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    return parser.parse_args()


def load_error_tasks(error_dir: Path, only_video_ids: set[str] | None = None) -> list[dict[str, Any]]:
    tasks: list[dict[str, Any]] = []
    if not error_dir.exists():
        return tasks
    for error_path in sorted(error_dir.rglob("*.json")):
        error_info = json.loads(error_path.read_text())
        video_id = error_info["video_id"]
        if only_video_ids and video_id not in only_video_ids:
            continue
        tasks.append(
            {
                "video_id": video_id,
                "expression_id": str(error_info["expression_id"]),
                "target_event": error_info["target_event"],
                "vid_id": error_info.get("vid_id"),
                "obj_id": error_info.get("obj_id"),
                "error_path": error_path,
            }
        )
    return tasks


def output_path_for_task(output_dir: Path, video_id: str, expression_id: str, *, dataset: str, vid_id: str | None = None) -> Path:
    dataset_key = dataset.strip().lower()
    if dataset_key == "jhmdb":
        return output_dir / video_id / "0.json"
    if dataset_key == "reasonvos" and vid_id:
        return output_dir / vid_id / f"{expression_id}.json"
    return output_dir / video_id / f"{expression_id}.json"


def error_path_for_task(output_dir: Path, video_id: str, expression_id: str, *, dataset: str, vid_id: str | None = None) -> Path:
    dataset_key = dataset.strip().lower()
    if dataset_key == "jhmdb":
        return output_dir / "_errors" / f"{video_id}__0.json"
    if dataset_key == "reasonvos" and vid_id:
        return output_dir / "_errors" / vid_id / f"{expression_id}.json"
    return output_dir / "_errors" / f"{video_id}__{expression_id}.json"


def resolve_retry_result_paths(output_dir: Path, video_id: str, expression_id: str, *, dataset: str, vid_id: str | None = None) -> list[Path]:
    candidates = [
        output_path_for_task(output_dir, video_id, expression_id, dataset=dataset, vid_id=vid_id),
        output_dir / video_id / "test" / f"{expression_id}.json",
        output_dir / video_id / "test" / video_id / f"{expression_id}.json",
        output_dir / video_id / expression_id / f"{expression_id}.json",
    ]
    if dataset.strip().lower() == "jhmdb":
        candidates = [output_path_for_task(output_dir, video_id, expression_id, dataset=dataset, vid_id=vid_id)]
    unique: list[Path] = []
    seen: set[Path] = set()
    for path in candidates:
        if path not in seen:
            unique.append(path)
            seen.add(path)
    return unique


def resolve_retry_error_paths(output_dir: Path, video_id: str, expression_id: str, *, dataset: str, vid_id: str | None = None) -> list[Path]:
    candidates = [
        error_path_for_task(output_dir, video_id, expression_id, dataset=dataset, vid_id=vid_id),
        output_dir / "_errors" / f"{video_id}__{expression_id}.json",
        output_dir / "_errors" / video_id / "test" / f"{expression_id}.json",
        output_dir / "_errors" / video_id / "test" / f"{video_id}__{expression_id}.json",
        output_dir / "_errors" / video_id / f"{expression_id}.json",
    ]
    if dataset.strip().lower() == "jhmdb":
        candidates = [error_path_for_task(output_dir, video_id, expression_id, dataset=dataset, vid_id=vid_id)]
    unique: list[Path] = []
    seen: set[Path] = set()
    for path in candidates:
        if path not in seen:
            unique.append(path)
            seen.add(path)
    return unique


def resolve_video_lookup_id(dataset: str, video_id: str, vid_id: str | None) -> str:
    dataset_key = dataset.strip().lower()
    if dataset_key == "reasonvos" and vid_id:
        parts = vid_id.split("_", 2)
        if len(parts) >= 3 and parts[1] and parts[2]:
            return parts[1]
    return video_id


def build_summary(args: argparse.Namespace, total_tasks: int) -> dict[str, Any]:
    return {
        "started_at": datetime.now(timezone.utc).isoformat(),
        "meta_json": str(Path(args.meta_json).resolve()) if args.meta_json else None,
        "dataset_root": str(Path(args.dataset_root).resolve()) if args.dataset_root else None,
        "output_dir": str(Path(args.output_dir).resolve()),
        "model": args.model,
        "response_format": args.response_format,
        "parallel": args.parallel,
        "total_tasks": total_tasks,
        "dry_run": args.dry_run,
        "max_turn": args.max_turn,
        "empty_answer_confirm_turns": args.empty_answer_confirm_turns,
    }


def _save_best_frames_for_results(
    *,
    dataset: str,
    frames: list[Path],
    result_payload: dict[str, Any],
    result_path: Path,
    expression_id: str,
) -> None:
    if dataset.strip().lower() != "a2d":
        return
    results = result_payload.get("results")
    if not isinstance(results, list):
        return

    for record in results:
        if not isinstance(record, dict):
            continue
        frame_idx = record.get("actual_frame_index")
        if not isinstance(frame_idx, int) or frame_idx < 0 or frame_idx >= len(frames):
            continue

        # Decode using a zero-based video index; A2D's annotation filenames
        # use one-based frame numbers (the same convention as MeViSv2).
        frame_name = f"{frame_idx + 1:05d}.jpg"
        src_marker = frames[frame_idx]
        out_name = f"{expression_id}_{frame_name}"
        out_path = result_path.parent / out_name
        out_path.parent.mkdir(parents=True, exist_ok=True)

        if src_marker.suffix.lower() == ".mp4":
            extracted = extract_video_frame_to_jpeg(src_marker, frame_idx)
            try:
                out_path.write_bytes(extracted.read_bytes())
            finally:
                extracted.unlink(missing_ok=True)
        else:
            out_path.write_bytes(src_marker.read_bytes())

        record["actual_frame_filename"] = frame_name


def process_task(task: dict[str, Any], *, args: argparse.Namespace, output_dir: Path) -> tuple[str, str, str, str, dict[str, Any] | None]:
    video_id = task["video_id"]
    expression_id = task["expression_id"]
    if args.dataset.strip().lower() == "jhmdb":
        expression_id = "0"
    target_event = task["target_event"]
    result_path = output_path_for_task(output_dir, video_id, expression_id, dataset=args.dataset, vid_id=task.get("vid_id"))
    error_path = Path(task.get("error_path") or error_path_for_task(output_dir, video_id, expression_id, dataset=args.dataset, vid_id=task.get("vid_id")))

    if result_path.exists() and not args.overwrite:
        if error_path.exists():
            error_path.unlink()
        return ("skip", video_id, expression_id, str(result_path), None)

    try:
        prompt_text = build_prompt_text(target_event=target_event, response_format=args.response_format, dataset=args.dataset)
        lookup_video_id = resolve_video_lookup_id(args.dataset, video_id, task.get("vid_id"))
        bundle = prepare_request(
            video_id=lookup_video_id,
            dataset=args.dataset,
            dataset_root=args.dataset_root,
            prompt_text=prompt_text,
            model=args.model,
            uniform_sample_count=args.sample_count,
        )
        video_dir = get_video_dir(args.dataset, args.dataset_root, lookup_video_id)
        frames = list_frames(video_dir)

        answer_text, selected_frames_for_output, final_strategy = iterative_inference(
            bundle=bundle,
            frames=frames,
            base_url=args.base_url,
            max_turn=args.max_turn,
            empty_answer_confirm_turns=args.empty_answer_confirm_turns,
            coarse_samples=args.coarse_samples,
            medium_samples=args.medium_samples,
            fine_samples=args.fine_samples,
        )

        final_bundle = RequestBundle(
            video_id=bundle.video_id,
            prompt_text=bundle.prompt_text,
            payload=bundle.payload,
            selected_frames=selected_frames_for_output,
            selection_strategy=final_strategy,
            total_frames=bundle.total_frames,
        )

        if args.response_format == "json":
            results = normalize_result_records(answer_text, final_bundle.selected_frames, all_frames=frames)
            result_payload = build_result_payload(
                video_id=video_id,
                prompt_label="target_event",
                prompt_value=target_event,
                bundle=final_bundle,
                results=results,
                raw_response_text=answer_text,
            )
        else:
            result_payload = build_result_payload(
                video_id=video_id,
                prompt_label="target_event",
                prompt_value=target_event,
                bundle=final_bundle,
                raw_response_text=answer_text,
            )

        result_payload["expression_id"] = expression_id
        result_payload["vid_id"] = task.get("vid_id")

        _save_best_frames_for_results(
            dataset=args.dataset,
            frames=frames,
            result_payload=result_payload,
            result_path=result_path,
            expression_id=expression_id,
        )

        save_json(result_payload, result_path)

        empty_result_info = None
        if args.response_format == "json":
            if result_payload.get("results") == []:
                # Record canonical task IDs, including nested ReVOS video paths.
                empty_result_info = {
                    "video_id": str(video_id),
                    "expression_id": expression_id,
                    "target_event": target_event,
                }

        if error_path.exists():
            error_path.unlink()
        return ("success", video_id, expression_id, str(result_path), empty_result_info)
    except Exception as exc:
        error_payload = {
            "video_id": video_id,
            "expression_id": expression_id,
            "target_event": target_event,
            "vid_id": task.get("vid_id"),
            "error": type(exc).__name__,
            "message": str(exc),
        }
        save_json(error_payload, error_path)
        return ("error", video_id, expression_id, str(exc), None)


def main() -> int:
    args = parse_args()
    resolved_dataset_root, resolved_meta_json = resolve_dataset_root_and_meta(
        args.dataset,
        args.dataset_root,
        args.meta_json,
    )
    args.dataset_root = resolved_dataset_root
    args.meta_json = resolved_meta_json

    meta_json_path = Path(args.meta_json)
    output_dir = Path(args.output_dir)
    error_dir = Path(args.error_dir)
    only_video_ids = set(args.only_video_id or [])

    if args.retry_errors_only:
        tasks = load_error_tasks(error_dir, only_video_ids or None)
    else:
        tasks = load_tasks_from_meta(meta_json_path, only_video_ids or None)

    if args.limit is not None:
        tasks = tasks[: args.limit]

    summary = build_summary(args, len(tasks))
    print(f"planned_tasks: {len(tasks)}")
    print(f"output_dir: {output_dir}")
    print(f"parallel: {args.parallel}")
    if tasks:
        print(
            "first_task: "
            f"video_id={tasks[0]['video_id']} expression_id={tasks[0]['expression_id']} "
            f"target_event={tasks[0]['target_event']}"
        )

    if args.dry_run:
        summary["finished_at"] = datetime.now(timezone.utc).isoformat()
        save_json(summary, output_dir / "run_summary.json")
        print(f"saved dry-run summary to {output_dir / 'run_summary.json'}")
        return 0

    output_dir.mkdir(parents=True, exist_ok=True)
    success_count = 0
    skip_count = 0
    error_count = 0

    empty_result_items: list[dict[str, Any]] = []
    max_workers = max(1, args.parallel)
    with ThreadPoolExecutor(max_workers=max_workers) as executor:
        future_to_meta = {
            executor.submit(process_task, task, args=args, output_dir=output_dir): (
                index,
                task,
            )
            for index, task in enumerate(tasks, start=1)
        }

        for future in as_completed(future_to_meta):
            index, task = future_to_meta[future]
            video_id, expression_id = task["video_id"], task["expression_id"]
            try:
                status, _, _, message, empty_result_info = future.result()
            except Exception as exc:
                status = "error"
                message = str(exc)
                empty_result_info = None

            if status == "skip":
                skip_count += 1
                print(f"[{index}/{len(tasks)}] skip {video_id}/{expression_id} -> {message}")
            elif status == "success":
                success_count += 1
                if empty_result_info is not None:
                    empty_result_items.append(empty_result_info)
                print(f"[{index}/{len(tasks)}] saved {message}")
            else:
                error_count += 1
                print(f"[{index}/{len(tasks)}] error {video_id}/{expression_id}: {message}")

    summary["finished_at"] = datetime.now(timezone.utc).isoformat()
    summary["success_count"] = success_count
    summary["skip_count"] = skip_count
    summary["error_count"] = error_count
    summary["empty_result_count"] = len(empty_result_items)
    summary["empty_result_items"] = empty_result_items
    save_json(summary, output_dir / "run_summary.json")
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return 0 if error_count == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
