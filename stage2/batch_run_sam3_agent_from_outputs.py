#!/usr/bin/env python3

from __future__ import annotations

import argparse
import contextlib
import json
import os
import queue
import sys
import traceback
import uuid
from functools import partial
from multiprocessing import get_context
from pathlib import Path
from typing import Any
import warnings
warnings.filterwarnings("ignore", category=UserWarning)

from datasets import get_dataset_config, resolve_dataset_root_and_meta
from stage1.batch_ark_video_qa_iterative import ExpressionTokens, save_token_report, summarize_tokens
from stage2.closed_loop_reflection import cleanup_failed_output_dir, maybe_run_closed_loop_reflection
from stage2.run_sam3_agent_from_batch_result import (
    DEFAULT_BASE_URL,
    DEFAULT_MODEL,
    _resolve_image_path,
    build_processor,
    import_agent_modules,
    load_result_json,
    normalize_frame_item,
    safe_name,
    select_result_items,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Scan outputs/batch_ark_video_qa/<video>/<json>.json and batch-run "
            "the official SAM3 agent with a configurable OpenAI-compatible VLM backend."
        )
    )
    parser.add_argument(
        "--dataset",
        required=True,
        help="Dataset key, e.g. mevis, mevis_u, reasonvos, long-rvos, ref-davis, ref-youtube-vos, revos, a2d, jhmdb",
    )
    parser.add_argument(
        "--batch-root",
        default=None,
        help="Directory containing per-video per-json result files; defaults by dataset",
    )
    parser.add_argument(
        "--dataset-root",
        default=None,
        help="Override dataset root; defaults to DatasetConfig.dataset_root for the selected dataset",
    )
    parser.add_argument(
        "--output-root",
        default=None,
        help="Directory to save agent outputs; defaults by dataset",
    )
    parser.add_argument(
        "--sam3-official-root",
        default="sam3_official",
        help="Path to the official SAM3 codebase",
    )
    parser.add_argument(
        "--checkpoint",
        default=os.environ.get("SAM3_CHECKPOINT", "checkpoints/sam3.pt"),
        help="Local SAM3 checkpoint path",
    )
    parser.add_argument(
        "--base-url",
        default=os.environ.get("SAM3_AGENT_BASE_URL", DEFAULT_BASE_URL),
        help="OpenAI-compatible LLM base URL",
    )
    parser.add_argument(
        "--model",
        default=os.environ.get("SAM3_AGENT_MODEL", DEFAULT_MODEL),
        help="LLM model name",
    )
    parser.add_argument(
        "--api-key",
        default=os.environ.get("SAM3_AGENT_API_KEY"),
        help="LLM API key; can also come from SAM3_AGENT_API_KEY",
    )
    parser.add_argument(
        "--extra-body-json",
        default=os.environ.get("SAM3_AGENT_EXTRA_BODY_JSON"),
        help="Optional JSON string passed as extra_body to chat.completions.create",
    )
    parser.add_argument(
        "--confidence-threshold",
        type=float,
        default=0.5,
        help="Confidence threshold for the SAM3 image processor",
    )
    parser.add_argument(
        "--parallel",
        type=int,
        default=3,
        help="Number of worker processes to run in parallel",
    )
    parser.add_argument(
        "--devices",
        help=(
            "Comma-separated devices for workers, e.g. cuda:0,cuda:1,cuda:2. "
            "Defaults to cuda:0..cuda:<parallel-1>."
        ),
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
    parser.add_argument(
        "--limit",
        type=int,
        help="Optional cap on number of tasks after filtering",
    )
    parser.add_argument(
        "--debug",
        action="store_true",
        help="Enable SAM3 agent debug outputs",
    )
    parser.add_argument(
        "--prompt-source",
        choices=("discriminative_description", "object_name", "target_event"),
        default="discriminative_description",
        help="Which text source to use as the SAM3 agent prompt",
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Overwrite existing pred.json outputs",
    )
    parser.add_argument(
        "--enable-reflection",
        action="store_true",
        help="Enable closed-loop reflection retry for failed objects",
    )
    parser.add_argument(
        "--reflection-max-rounds",
        type=int,
        default=1,
        help="Maximum reflection retry rounds per failed object",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Only print planned work without running",
    )
    parser.add_argument("--tokens", action="store_true", help="Save Stage 2 token details and averages to --output-root/stage2_tokens.json")
    return parser.parse_args()


@contextlib.contextmanager
def capture_task_tokens(tracker: ExpressionTokens, completions_class=None):
    """Record all chat completions within one Stage 2 expression, including reflection."""
    from unittest.mock import patch

    if completions_class is None:
        from openai.resources.chat.completions import Completions
        completions_class = Completions

    original = completions_class.create

    def counted_create(client, *args, **kwargs):
        try:
            response = original(client, *args, **kwargs)
        except Exception:
            # API errors have unknown usage, even if the agent handles the error.
            tracker.calls.append({"input_tokens": None, "output_tokens": None, "total_tokens": None})
            raise
        tracker.record(response)
        return response

    with patch.object(completions_class, "create", counted_create):
        yield


def list_tasks(
    batch_root: Path,
    dataset: str,
    only_video_ids: set[str] | None,
    only_json_ids: set[str] | None,
) -> list[dict[str, str]]:
    tasks: list[dict[str, str]] = []
    dataset_key = dataset.strip().lower()
    if dataset_key == "reasonvos":
        for json_path in sorted(batch_root.rglob("*.json")):
            if json_path.name in {"run_summary.json", "stage1_tokens.json", "stage2_tokens.json"}:
                continue
            if "_errors" in json_path.parts:
                continue
            rel_parts = json_path.relative_to(batch_root).parts
            if len(rel_parts) != 2:
                continue
            vid_id = rel_parts[0]
            exp_id = json_path.stem
            if only_video_ids and vid_id not in only_video_ids:
                continue
            if only_json_ids and exp_id not in only_json_ids:
                continue
            tasks.append(
                {
                    "video_id": vid_id,
                    "json_id": exp_id,
                    "result_json_path": str(json_path),
                }
            )
        return tasks

    for json_path in sorted(batch_root.rglob("*.json")):
        if json_path.name in {"run_summary.json", "stage1_tokens.json", "stage2_tokens.json"}:
            continue
        if "_errors" in json_path.parts:
            continue
        rel_parts = json_path.relative_to(batch_root).parts
        if len(rel_parts) < 2:
            continue
        if dataset_key == "reasonvos":
            if len(rel_parts) != 2:
                continue
            video_id = rel_parts[0]
            json_id = json_path.stem
        elif dataset_key == "revos":
            if len(rel_parts) < 2:
                continue
            video_id = str(Path(*rel_parts[:-1]))
            json_id = json_path.stem
        elif dataset_key == "jhmdb":
            if len(rel_parts) < 2:
                continue
            video_id = Path(*rel_parts[:-1]).as_posix()
            json_id = json_path.stem
        else:
            video_id = json_path.parent.name
            json_id = json_path.stem
        if only_video_ids and video_id not in only_video_ids:
            continue
        if only_json_ids and json_id not in only_json_ids:
            continue
        tasks.append(
            {
                "video_id": video_id,
                "json_id": json_id,
                "result_json_path": str(json_path),
            }
        )
    return tasks


def dataset_default_paths(dataset: str) -> tuple[str, str]:
    ds = dataset.strip().lower()
    if ds == "mevis":
        return "outputs/mevis/valid/batch_ark_video_qa_iterative", "outputs/mevis/valid"
    if ds == "mevis_u":
        return "outputs/mevis/valid_u/batch_ark_video_qa_iterative", "outputs/mevis/valid_u"
    if ds == "reasonvos":
        return "outputs/reasonvos/batch_ark_video_qa_iterative", "outputs/reasonvos"
    return f"outputs/{ds}/batch_ark_video_qa_iterative", f"outputs/{ds}"


def task_display_id(task: dict[str, str], batch_root: Path) -> str:
    result_json_path = Path(task["result_json_path"])
    try:
        rel_dir = result_json_path.parent.relative_to(batch_root)
        return f"{rel_dir}/{task['json_id']}"
    except Exception:
        return f"{task['video_id']}/{task['json_id']}"


def parse_reasonvos_vid_id(vid_id: str) -> tuple[str, str | None]:
    parts = vid_id.split("_")
    if len(parts) < 3:
        return vid_id, None
    source = parts[0]
    obj_id = parts[-1]
    video_id = "_".join(parts[1:-1])
    return video_id, obj_id if source else None


def chunk_tasks(tasks: list[dict[str, str]], num_chunks: int) -> list[list[dict[str, str]]]:
    if num_chunks <= 0:
        raise ValueError("num_chunks must be positive")
    buckets = [[] for _ in range(num_chunks)]
    for idx, task in enumerate(tasks):
        buckets[idx % num_chunks].append(task)
    return buckets


def run_one_task(
    task: dict[str, str],
    *,
    dataset: str,
    dataset_root: Path,
    batch_root: Path,
    output_root: Path,
    send_generate_request,
    call_sam_service,
    selected_indices: set[int] | None = None,
    prompt_source: str = "discriminative_description",
    debug: bool = False,
    overwrite: bool = False,
    extra_body: dict[str, Any] | None = None,
    enable_reflection: bool = False,
    reflection_max_rounds: int = 2,
    reflection_stage1_max_turn: int = 3,
    reflection_stage1_empty_answer_confirm_turns: int = 1,
    reflection_stage1_coarse_samples: int = 8,
    reflection_stage1_medium_samples: int = 12,
    reflection_stage1_fine_samples: int = 20,
) -> dict[str, Any]:
    dataset_key = dataset.strip().lower()
    result_json_path = Path(task["result_json_path"])
    if dataset_key == "reasonvos":
        stage1_vid_id = task["video_id"]
        actual_video_id, obj_id = parse_reasonvos_vid_id(stage1_vid_id)
        json_id = task["json_id"]
        video_id = actual_video_id
        if not result_json_path.exists():
            raise FileNotFoundError(f"Result JSON not found: {result_json_path}")
        with open(result_json_path, "r", encoding="utf-8") as f:
            result_json = json.load(f)
        if "results" not in result_json or not isinstance(result_json["results"], list):
            raise ValueError(f"Invalid result JSON format: {result_json_path}")
    else:
        video_id = task["video_id"]
        json_id = task["json_id"]
        obj_id = None
        if not result_json_path.exists():
            raise FileNotFoundError(f"Result JSON not found: {result_json_path}")
        with open(result_json_path, "r", encoding="utf-8") as f:
            result_json = json.load(f)
        if "results" not in result_json or not isinstance(result_json["results"], list):
            raise ValueError(f"Invalid result JSON format: {result_json_path}")
    selected_items = select_result_items(result_json, selected_indices)
    cfg = get_dataset_config(dataset)
    rel_task_dir = result_json_path.parent.relative_to(batch_root)
    reflection_output_video_id = str(rel_task_dir) if dataset_key == "jhmdb" else None
    run_root = output_root / "sam3_agent" / safe_name(send_generate_request.keywords["model"])
    #run_root = output_root / "sam3_agent" / "doubao-seed-2.0-pro"
    reflection_run_root_override = run_root / rel_task_dir / str(json_id) if dataset_key == "jhmdb" else None
    if dataset_key == "reasonvos":
        run_root = run_root / rel_task_dir / str(json_id)
    else:
        run_root = run_root / rel_task_dir / str(json_id)
    run_root.mkdir(parents=True, exist_ok=True)

    summary_video_id = str(rel_task_dir.parent) if dataset_key == "revos" else (stage1_vid_id if dataset_key == "reasonvos" else video_id)
    summary_json_id = str(json_id)
    summary: dict[str, Any] = {
        "video_id": summary_video_id,
        "json_id": summary_json_id,
        "target_event": result_json.get("target_event"),
        "llm_base_url": send_generate_request.keywords["server_url"],
        "llm_model": send_generate_request.keywords["model"],
        "llm_extra_body": extra_body,
        "prompt_source": prompt_source,
        "items": [],
    }

    if not selected_items:
        summary["status"] = "empty_results"
        summary_path = run_root / "summary.json"
        summary_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
        return {
            "video_id": video_id,
            "json_id": json_id,
            "summary_path": str(summary_path),
            "num_items": 0,
            "status": "empty_results",
        }

    from sam3.agent.agent_core import agent_inference

    for obj_idx, item in selected_items:
        item = normalize_frame_item(item, dataset)
        object_name = item.get("object_name") or f"object_{obj_idx}"
        if prompt_source == "object_name":
            prompt = item.get("object_name")
        elif prompt_source == "target_event":
            prompt = result_json.get("target_event")
        else:
            prompt = item.get("discriminative_description")
        if not prompt:
            summary["items"].append({
                "object_index": obj_idx,
                "object_name": object_name,
                "status": "error",
                "error": "Missing prompt text",
            })
            continue

        frame_filename = item.get("actual_frame_filename")
        if not frame_filename:
            summary["items"].append({
                "object_index": obj_idx,
                "object_name": object_name,
                "status": "error",
                "error": "Missing actual_frame_filename",
            })
            continue

        result_json_path = Path(task.get("result_json_path", ""))
        if cfg.frame_layout == "jpegimages":
            image_video_id = video_id
            if dataset_key == "reasonvos":
                image_video_id = actual_video_id
            image_path = dataset_root / "JPEGImages" / image_video_id / frame_filename
        elif dataset_key == "reasonvos":
            image_path = dataset_root / "JPEGImages" / actual_video_id / frame_filename
        elif dataset_key == "revos":
            image_path = dataset_root / Path(video_id) / frame_filename
        elif dataset_key == "jhmdb":
            image_path = _resolve_image_path(dataset, dataset_root, batch_root, video_id, json_id, item)
        elif dataset_key == "a2d":
            image_path = _resolve_image_path(dataset, dataset_root, batch_root, video_id, json_id, item)
        else:
            image_path = dataset_root / video_id / frame_filename

        if not image_path.exists():
            summary["items"].append({
                "object_index": obj_idx,
                "object_name": object_name,
                "status": "error",
                "error": f"Image frame not found: {image_path}",
            })
            continue

        item_dir = run_root / f"{safe_name(object_name)}_obj_{obj_idx}"
        pred_json_path = item_dir / "pred.json"
        if pred_json_path.exists() and not overwrite:
            summary["items"].append(
                {
                    "object_index": obj_idx,
                    "object_name": object_name,
                    "prompt": prompt,
                    "image_path": str(image_path),
                    "output_dir": str(item_dir),
                    "status": "skipped_existing",
                }
            )
            continue

        item_dir.mkdir(parents=True, exist_ok=True)
        agent_error: Exception | None = None
        try:
            agent_history, final_output_dict, rendered_final_output = agent_inference(
                str(image_path),
                prompt,
                send_generate_request=send_generate_request,
                call_sam_service=call_sam_service,
                output_dir=str(item_dir),
                debug=debug,
            )
        except Exception as exc:
            agent_error = exc
            final_output_dict = {}
            agent_history = []
            rendered_final_output = None

        reflection_payload = {
            "enabled": bool(enable_reflection),
            "attempted": False,
            "succeeded": False,
        }
        if agent_error is not None:
            failure_reason = f"{type(agent_error).__name__}: {agent_error}"
            print(f"error on obj_{obj_idx} ({object_name}): {failure_reason}")
            if enable_reflection and "Exceeded maximum number of allowed generation requests" in failure_reason:
                reflection_result = maybe_run_closed_loop_reflection(
                    enabled=True,
                    attempt_max=reflection_max_rounds,
                    dataset=dataset,
                    dataset_root=dataset_root,
                    video_id=video_id,
                    object_index=obj_idx,
                    object_name=object_name,
                    original_prompt=prompt,
                    target_event=result_json.get("target_event"),
                    selected_frame_index=item.get("actual_frame_index"),
                    selected_frame_filename=item.get("actual_frame_filename"),
                    output_dir=item_dir,
                    pred_json_path=pred_json_path,
                    output_root=output_root,
                    batch_root=batch_root,
                    failure_reason=failure_reason,
                    output_video_id=reflection_output_video_id,
                    run_root_override=reflection_run_root_override,
                    send_generate_request=send_generate_request,
                    call_sam_service=call_sam_service,
                    base_url=send_generate_request.keywords["server_url"],
                    model=send_generate_request.keywords["model"],
                    api_key=send_generate_request.keywords["api_key"],
                    extra_body=extra_body,
                    debug=debug,
                    stage1_max_turn=reflection_stage1_max_turn,
                    stage1_empty_answer_confirm_turns=reflection_stage1_empty_answer_confirm_turns,
                    stage1_coarse_samples=reflection_stage1_coarse_samples,
                    stage1_medium_samples=reflection_stage1_medium_samples,
                    stage1_fine_samples=reflection_stage1_fine_samples,
                    json_id=json_id,
                )
                reflection_payload.update(
                    {
                        "attempted": reflection_result.attempted,
                        "succeeded": reflection_result.succeeded,
                        "reason": reflection_result.reason,
                        "suggestion": reflection_result.suggestion,
                        "retry_summary": reflection_result.retry_summary,
                    }
                )
                if reflection_result.succeeded:
                    summary["items"].append(
                        {
                            "object_index": obj_idx,
                            "object_name": object_name,
                            "prompt": prompt,
                            "image_path": str(image_path),
                            "output_dir": str(item_dir),
                            "status": "reflected_success",
                            "reflection": reflection_payload,
                        }
                    )
                    continue
            summary["items"].append({
                "object_index": obj_idx,
                "object_name": object_name,
                "prompt": prompt,
                "image_path": str(image_path),
                "output_dir": str(item_dir),
                "status": "error",
                "error": failure_reason,
                "reflection": reflection_payload,
            })
            continue

        final_output_dict = {
            **final_output_dict,
            "video_id": video_id,
            "json_id": str(json_id),
            "object_index": obj_idx,
            "object_name": object_name,
            "input_prompt": prompt,
            "source_result_item": item,
        }
        pred_json_path.write_text(
            json.dumps(final_output_dict, indent=2, ensure_ascii=False),
            encoding="utf-8",
        )
        (item_dir / "history.json").write_text(
            json.dumps(agent_history, indent=2, ensure_ascii=False),
            encoding="utf-8",
        )
        if rendered_final_output is not None:
            rendered_final_output.save(item_dir / "pred.png")
        (item_dir / "input_meta.json").write_text(
            json.dumps(
                {
                    "video_id": video_id,
                    "json_id": str(json_id),
                    "object_index": obj_idx,
                    "object_name": object_name,
                    "image_path": str(image_path),
                    "frame_filename": frame_filename,
                    "actual_frame_index": item.get("actual_frame_index"),
                    "prompt": prompt,
                    "target_event": result_json.get("target_event"),
                },
                indent=2,
                ensure_ascii=False,
            ),
            encoding="utf-8",
        )
        num_masks = len(final_output_dict.get("pred_masks", []))
        if enable_reflection and num_masks == 0:
            print(f"[reflection] trigger by empty masks for obj_{obj_idx} ({object_name})")
            reflection_result = maybe_run_closed_loop_reflection(
                enabled=True,
                attempt_max=reflection_max_rounds,
                dataset=dataset,
                dataset_root=dataset_root,
                video_id=video_id,
                json_id=json_id,
                object_index=obj_idx,
                object_name=object_name,
                original_prompt=prompt,
                target_event=result_json.get("target_event"),
                selected_frame_index=item.get("actual_frame_index"),
                selected_frame_filename=item.get("actual_frame_filename"),
                output_dir=item_dir,
                pred_json_path=pred_json_path,
                output_root=output_root,
                batch_root=batch_root,
                failure_reason="pred.json masks empty after stage2 completion",
                output_video_id=reflection_output_video_id,
                run_root_override=reflection_run_root_override,
                send_generate_request=send_generate_request,
                call_sam_service=call_sam_service,
                base_url=send_generate_request.keywords["server_url"],
                model=send_generate_request.keywords["model"],
                api_key=send_generate_request.keywords["api_key"],
                extra_body=extra_body,
                debug=debug,
                stage1_max_turn=reflection_stage1_max_turn,
                stage1_empty_answer_confirm_turns=reflection_stage1_empty_answer_confirm_turns,
                stage1_coarse_samples=reflection_stage1_coarse_samples,
                stage1_medium_samples=reflection_stage1_medium_samples,
                stage1_fine_samples=reflection_stage1_fine_samples,
            )
            reflection_payload.update(
                {
                    "attempted": reflection_result.attempted,
                    "succeeded": reflection_result.succeeded,
                    "reason": reflection_result.reason,
                    "suggestion": reflection_result.suggestion,
                    "retry_summary": reflection_result.retry_summary,
                }
            )
            if reflection_result.succeeded:
                summary["items"].append(
                    {
                        "object_index": obj_idx,
                        "object_name": object_name,
                        "prompt": prompt,
                        "image_path": str(image_path),
                        "output_dir": str(item_dir),
                        "num_masks": num_masks,
                        "status": "reflected_success",
                        "reflection": reflection_payload,
                    }
                )
                continue
        summary["items"].append(
            {
                "object_index": obj_idx,
                "object_name": object_name,
                "prompt": prompt,
                "image_path": str(image_path),
                "output_dir": str(item_dir),
                "num_masks": num_masks,
                "status": "completed",
                "reflection": reflection_payload,
            }
        )
    summary_path = run_root / "summary.json"
    summary_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False))
    error_items = [item for item in summary["items"] if item.get("status") == "error"]
    return {
        "video_id": video_id,
        "json_id": json_id,
        "target_event": result_json.get("target_event"),
        "summary_path": str(summary_path),
        "num_items": len(summary["items"]),
        "error_item_count": len(error_items),
        "has_object_error": bool(error_items),
        "error_items": error_items,
        "stage1_selected_items": selected_items,
    }


def worker_main(
    worker_id: int,
    device: str,
    tasks: list[dict[str, str]],
    args: argparse.Namespace,
    progress_queue: Queue,
) -> None:
    try:
        process_device = device
        if device.startswith("cuda:"):
            os.environ["CUDA_DEVICE_ORDER"] = "PCI_BUS_ID"
            os.environ["CUDA_VISIBLE_DEVICES"] = device.split(":", 1)[1]
            process_device = "cuda"
        elif device == "cuda":
            os.environ.setdefault("CUDA_DEVICE_ORDER", "PCI_BUS_ID")

        batch_root = Path(args.batch_root)
        dataset_root = Path(args.dataset_root)
        output_root = Path(args.output_root)
        extra_body = json.loads(args.extra_body_json) if args.extra_body_json else None
        (
            build_sam3_image_model,
            Sam3Processor,
            _agent_inference,
            send_generate_request_orig,
            call_sam_service_orig,
        ) = import_agent_modules(Path(args.sam3_official_root))
        processor = build_processor(
            build_sam3_image_model=build_sam3_image_model,
            Sam3Processor=Sam3Processor,
            sam3_official_root=Path(args.sam3_official_root),
            checkpoint=args.checkpoint,
            device=process_device,
            confidence_threshold=args.confidence_threshold,
        )
        send_generate_request = partial(
            send_generate_request_orig,
            server_url=args.base_url,
            model=args.model,
            api_key=args.api_key,
            extra_body=extra_body,
        )
        call_sam_service = partial(call_sam_service_orig, sam3_processor=processor)

        for task in tasks:
            progress_queue.put(
                {
                    "type": "start",
                    "worker_id": worker_id,
                    "device": device,
                    "video_id": task["video_id"],
                    "json_id": task["json_id"],
                }
            )
            token_tracker = ExpressionTokens() if args.tokens else None
            token_task = {
                "dataset": args.dataset,
                "video_id": task["video_id"],
                "expression_id": task["json_id"],
                "vid_id": None,
            }
            try:
                with capture_task_tokens(token_tracker) if token_tracker else contextlib.nullcontext():
                    result = run_one_task(
                        task,
                        dataset=args.dataset,
                        batch_root=batch_root,
                        dataset_root=dataset_root,
                        output_root=output_root,
                        send_generate_request=send_generate_request,
                        call_sam_service=call_sam_service,
                        prompt_source=args.prompt_source,
                        debug=args.debug,
                        overwrite=args.overwrite,
                        extra_body=extra_body,
                        enable_reflection=args.enable_reflection,
                        reflection_max_rounds=args.reflection_max_rounds,
                        reflection_stage1_max_turn=3,
                        reflection_stage1_empty_answer_confirm_turns=1,
                        reflection_stage1_coarse_samples=8,
                        reflection_stage1_medium_samples=12,
                        reflection_stage1_fine_samples=20,
                    )
                if token_tracker is not None:
                    if result.get("status") == "empty_results":
                        token_status = "empty_results"
                    elif result.get("has_object_error"):
                        token_status = "partial"
                    else:
                        token_status = "success" if token_tracker.calls else "skipped_existing"
                    result["token_record"] = token_tracker.result(token_task, token_status, args.token_run_id)
                progress_queue.put(
                    {
                        "type": "success",
                        "worker_id": worker_id,
                        "device": device,
                        **result,
                    }
                )
            except Exception as exc:
                token_record = token_tracker.result(token_task, "error", args.token_run_id) if token_tracker else None
                progress_queue.put(
                    {
                        "type": "error",
                        "worker_id": worker_id,
                        "device": device,
                        "video_id": task["video_id"],
                        "json_id": task["json_id"],
                        "error": type(exc).__name__,
                        "message": str(exc),
                        "traceback": traceback.format_exc(),
                        "token_record": token_record,
                    }
                )
    except Exception as exc:
        progress_queue.put(
            {
                "type": "worker_error",
                "worker_id": worker_id,
                "device": device,
                "error": type(exc).__name__,
                "message": str(exc),
                "traceback": traceback.format_exc(),
            }
        )


def main() -> int:
    args = parse_args()
    if not args.api_key and not args.dry_run:
        raise ValueError("Missing API key; pass --api-key or set SAM3_AGENT_API_KEY")

    default_batch_root, default_output_root = dataset_default_paths(args.dataset)
    if args.batch_root is None:
        args.batch_root = default_batch_root
    if args.output_root is None:
        args.output_root = default_output_root
    args.dataset_root, _meta_json = resolve_dataset_root_and_meta(args.dataset, args.dataset_root, None)
    batch_root = Path(args.batch_root)
    only_video_ids = set(args.only_video_id or [])
    only_json_ids = set(args.only_json_id or [])
    tasks = list_tasks(batch_root, args.dataset, only_video_ids or None, only_json_ids or None)
    if args.limit is not None:
        tasks = tasks[: args.limit]

    print(f"planned_tasks: {len(tasks)}")
    print(f"batch_root: {batch_root.resolve()}")
    print(f"output_root: {Path(args.output_root).resolve()}")
    print(f"model: {args.model}")
    print(f"parallel: {args.parallel}")

    if tasks:
        print(f"first_task: {task_display_id(tasks[0], batch_root)}")

    if args.dry_run:
        return 0
    if not tasks:
        return 0

    token_report = None
    token_path = Path(args.output_root) / "stage2_tokens.json"
    if args.tokens:
        args.token_run_id = uuid.uuid4().hex
        token_report = json.loads(token_path.read_text(encoding="utf-8")) if token_path.exists() else {
            "schema_version": 1, "dataset": args.dataset, "attempts": [], "summary": {},
        }
        if token_report.get("schema_version") != 1 or token_report.get("dataset") != args.dataset or not isinstance(token_report.get("attempts"), list):
            raise ValueError(f"Incompatible Stage 2 token report: {token_path}")

    if args.devices:
        devices = [item.strip() for item in args.devices.split(",") if item.strip()]
    else:
        devices = [f"cuda:{idx}" for idx in range(args.parallel)]
    if not devices:
        raise ValueError("No devices configured")

    num_workers = min(args.parallel, len(devices), len(tasks))
    devices = devices[:num_workers]
    task_buckets = chunk_tasks(tasks, num_workers)

    mp = get_context("spawn")
    progress_queue = mp.Queue()
    workers = []
    for worker_id in range(num_workers):
        proc = mp.Process(
            target=worker_main,
            args=(worker_id, devices[worker_id], task_buckets[worker_id], args, progress_queue),
            daemon=False,
        )
        proc.start()
        workers.append(proc)

    completed = 0
    success_count = 0
    error_count = 0
    error_json_count = 0
    error_entries: list[dict[str, Any]] = []
    total_tasks = len(tasks)
    live_workers = len(workers)
    while completed < total_tasks and live_workers > 0:
        try:
            msg = progress_queue.get(timeout=1.0)
        except queue.Empty:
            live_workers = sum(proc.is_alive() for proc in workers)
            continue

        msg_type = msg["type"]
        if token_report is not None and msg_type in {"success", "error"} and msg.get("token_record") is not None:
            token_report["attempts"].append(msg["token_record"])
            token_report["summary"] = summarize_tokens(token_report["attempts"], args.dataset)
            save_token_report(token_path, token_report)
        if msg_type == "start":
            display_id = task_display_id(
                {"video_id": msg["video_id"], "json_id": msg["json_id"], "result_json_path": str(batch_root / msg["video_id"] / f"{msg['json_id']}.json")},
                batch_root,
            )
            print(
                f"[worker {msg['worker_id']} {msg['device']}] start "
                f"{display_id}"
            )
        elif msg_type == "success":
            completed += 1
            success_count += 1
            error_count += int(msg.get("error_item_count", 0))
            if msg.get("has_object_error"):
                error_json_count += 1
                error_entries.append(
                    {
                        "video_id": msg["video_id"],
                        "json_id": msg["json_id"],
                        "target_event": msg.get("target_event"),
                        "items": msg.get("error_items", []),
                    }
                )
            display_id = task_display_id(
                {"video_id": msg["video_id"], "json_id": msg["json_id"], "result_json_path": str(batch_root / msg["video_id"] / f"{msg['json_id']}.json")},
                batch_root,
            )
            print(
                f"[{completed}/{total_tasks}] success "
                f"{display_id} -> {msg['summary_path']}"
            )
        elif msg_type == "error":
            completed += 1
            error_count += 1
            display_id = task_display_id(
                {"video_id": msg["video_id"], "json_id": msg["json_id"], "result_json_path": str(batch_root / msg["video_id"] / f"{msg['json_id']}.json")},
                batch_root,
            )
            print(
                f"[{completed}/{total_tasks}] error "
                f"{display_id}: {msg['error']}: {msg['message']}"
            )
            print(msg["traceback"], file=sys.stderr)
        elif msg_type == "worker_error":
            error_count += 1
            print(
                f"[worker {msg['worker_id']} {msg['device']}] fatal error: "
                f"{msg['error']}: {msg['message']}"
            )
            print(msg["traceback"], file=sys.stderr)
            live_workers = sum(proc.is_alive() for proc in workers)

        live_workers = sum(proc.is_alive() for proc in workers)

    for proc in workers:
        proc.join()

    if token_report is not None:
        token_report["summary"] = summarize_tokens(token_report["attempts"], args.dataset)
        token_report["summary"]["planned_tasks_this_run"] = total_tasks
        token_report["summary"]["completed_tasks_this_run"] = completed
        save_token_report(token_path, token_report)
        print(f"token summary: {json.dumps(token_report['summary'], ensure_ascii=False)}")

    summary = {
        "planned_tasks": total_tasks,
        "success_count": success_count,
        "error_count": error_count,
        "error_json_count": error_json_count,
        "parallel": num_workers,
        "devices": devices,
        "batch_root": str(batch_root.resolve()),
        "dataset": args.dataset,
        "dataset_root": str(Path(args.dataset_root).resolve()),
        "output_root": str(Path(args.output_root).resolve()),
        "model": args.model,
        "base_url": args.base_url,
        "error_entries": error_entries,
    }
    if args.tokens:
        summary["token_file"] = str(token_path)
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return 0 if error_count == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
