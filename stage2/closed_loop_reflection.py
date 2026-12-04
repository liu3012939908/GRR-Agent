#!/usr/bin/env python3
"""Closed-loop reflection helpers for stage2 SAM3 batch execution."""

from __future__ import annotations

import json
import shutil
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable

from datasets import frame_to_data_url, extract_video_frame_to_jpeg, get_dataset_config, get_video_dir, list_frames
from stage1.run_ark_video_qa_iterative import (
    build_prompt_text,
    iterative_inference,
    normalize_result_records,
    prepare_request,
)
from stage2.run_sam3_agent_from_batch_result import safe_name


@dataclass
class ReflectionOutcome:
    enabled: bool
    attempted: bool
    succeeded: bool
    reason: str | None = None
    suggestion: str | None = None
    retry_summary: dict[str, Any] | None = None
    deleted_output_dir: bool = False


@dataclass
class ReflectionConfig:
    enabled: bool = False
    max_attempts: int = 2
    stage1_max_turn: int = 3
    stage1_empty_answer_confirm_turns: int = 1
    stage1_coarse_samples: int = 8
    stage1_medium_samples: int = 12
    stage1_fine_samples: int = 20


def _load_pred_mask_count(pred_json_path: Path) -> int | None:
    if not pred_json_path.exists():
        return None
    try:
        data = json.loads(pred_json_path.read_text(encoding="utf-8"))
    except Exception:
        return None
    masks = data.get("pred_masks")
    if not isinstance(masks, list):
        return 0
    return len(masks)


def _should_reflect_from_error(exc: Exception) -> bool:
    text = f"{type(exc).__name__}: {exc}"
    return "Exceeded maximum number of allowed generation requests" in text


def _build_reflection_query(
    *,
    object_index: int,
    object_name: str,
    original_prompt: str,
    selected_frame_index: int | None,
    selected_frame_filename: str | None,
    target_event: str | None,
    failure_reason: str,
    mllm_reason: str | None = None,
    mllm_suggestion: str | None = None,
    banned_frame: int | None = None,
) -> str:
    parts = [
        "You are helping to recover a failed SAM3 stage2 segmentation.",
        f"Target object: {object_name}",
        f"Original complex description: {original_prompt}",
    ]
    if target_event:
        parts.append(f"Target event: {target_event}")
    if selected_frame_index is not None:
        parts.append(f"Previously selected frame index: {selected_frame_index}")
    if selected_frame_filename:
        parts.append(f"Previously selected frame file: {selected_frame_filename}")
    if banned_frame is not None:
        parts.append(f"Do not choose the previously failed frame again: {banned_frame}")
        parts.append(
            "Prefer a nearby frame where this same object is larger, clearer, less occluded, and has stronger contrast against the background."
        )
    parts.append(f"Failure reason: {failure_reason}")
    if mllm_reason:
        parts.append(f"Why the mask may have failed: {mllm_reason}")
    if mllm_suggestion:
        parts.append(f"Next frame-selection suggestion: {mllm_suggestion}")
    parts.append(
        "Return one and only one JSON array item for the same object. The best_frame must be a new frame index different from the previously failed frame whenever possible. "
        "Choose the frame that best supports SAM3 segmentation, not necessarily the first visually plausible frame. "
        "Do not mix in other objects from the same text query."
    )
    return "\n".join(parts)


def _ask_mllm_for_reflection(
    *,
    base_url: str,
    model: str,
    api_key: str | None,
    extra_body: dict[str, Any] | None,
    prompt_text: str,
    selected_frame_filename: str | None,
    image_path: Path | None,
) -> tuple[str, str]:
    try:
        from openai import OpenAI
    except ImportError as exc:
        return (
            f"Reflection model request failed: {exc}",
            "Try a clearer frame with the object larger, less occluded, and more separated from similar instances.",
        )

    if not api_key:
        return (
            "Reflection model request failed: missing API key.",
            "Try a clearer frame with the object larger, less occluded, and more separated from similar instances.",
        )

    user_content: list[dict[str, Any]] = [{"type": "text", "text": prompt_text}]
    if image_path is not None and image_path.exists():
        user_content.append(
            {
                "type": "image_url",
                "image_url": {"url": frame_to_data_url(image_path, 0)},
            }
        )

    payload = {
        "model": model,
        "messages": [
            {
                "role": "system",
                "content": [
                    {
                        "type": "text",
                        "text": (
                            "You are a careful multimodal reflection assistant. "
                            "Explain why the previous segmentation failed for the current object, then suggest what kind of frame should be selected next. "
                            "Return two short labeled lines: Reason: ... and Suggestion: ..."
                        ),
                    }
                ],
            },
            {
                "role": "user",
                "content": user_content,
            },
        ],
    }
    try:
        client = OpenAI(base_url=base_url, api_key=api_key)
        response = client.chat.completions.create(**payload, extra_body=extra_body)
    except Exception as exc:
        return (
            f"Reflection model request failed: {exc}",
            "Try a clearer frame with the object larger, less occluded, and more separated from similar instances.",
        )

    if response is None or not getattr(response, "choices", None):
        return (
            "Reflection model returned no response.",
            "Try a clearer frame with the object larger, less occluded, and more separated from similar instances.",
        )

    content = getattr(response.choices[0].message, "content", "")
    if isinstance(content, list):
        text_parts: list[str] = []
        for item in content:
            if isinstance(item, dict) and item.get("text"):
                text_parts.append(str(item["text"]))
            else:
                text = getattr(item, "text", None)
                if text:
                    text_parts.append(str(text))
        text = "\n".join(text_parts)
    else:
        text = str(content)

    reason = "Failed to obtain a reliable mask on the previously selected frame."
    suggestion = "Try a frame where the object is larger, less occluded, and visually distinct from similar instances."
    for line in text.splitlines():
        if line.lower().startswith("reason:"):
            reason = line.split(":", 1)[1].strip() or reason
        elif line.lower().startswith("suggestion:"):
            suggestion = line.split(":", 1)[1].strip() or suggestion
    return reason, suggestion


def _run_stage1_retry(
    *,
    dataset: str,
    dataset_root: Path,
    batch_root: Path,
    video_id: str,
    prompt_text: str,
    model: str,
    base_url: str,
    send_generate_request,
    call_sam_service,
    debug: bool,
    max_turn: int,
    empty_answer_confirm_turns: int,
    coarse_samples: int,
    medium_samples: int,
    fine_samples: int,
    sample_count: int = 10,
) -> tuple[list[dict[str, Any]], dict[str, Any], str, list[tuple[int, Path]]]:
    bundle = prepare_request(
        video_id=video_id,
        dataset=dataset,
        dataset_root=dataset_root,
        prompt_text=build_prompt_text(question=prompt_text, response_format="json"),
        model=model,
        uniform_sample_count=sample_count,
    )

    frames = list_frames(get_video_dir(dataset, dataset_root, video_id))
    answer_text, selected_frames, _strategy = iterative_inference(
        bundle=bundle,
        frames=frames,
        base_url=base_url,
        max_turn=max_turn,
        empty_answer_confirm_turns=empty_answer_confirm_turns,
        coarse_samples=coarse_samples,
        medium_samples=medium_samples,
        fine_samples=fine_samples,
    )
    results = normalize_result_records(answer_text, selected_frames, all_frames=frames)
    if not results:
        raise ValueError("Reflection retry returned no selection results")

    return results, {"raw_answer_text": answer_text, "selection_strategy": bundle.selection_strategy}, prompt_text, selected_frames


def maybe_run_closed_loop_reflection(
    *,
    enabled: bool,
    attempt_max: int,
    dataset: str,
    dataset_root: Path,
    video_id: str,
    json_id: str,
    object_index: int,
    object_name: str,
    original_prompt: str,
    target_event: str | None,
    selected_frame_index: int | None,
    selected_frame_filename: str | None,
    output_dir: Path,
    pred_json_path: Path,
    output_root: Path,
    batch_root: Path,
    failure_reason: str,
    output_video_id: str | None = None,
    run_root_override: Path | None = None,
    send_generate_request,
    call_sam_service,
    base_url: str,
    model: str,
    api_key: str | None,
    extra_body: dict[str, Any] | None,
    debug: bool,
    stage1_max_turn: int,
    stage1_empty_answer_confirm_turns: int,
    stage1_coarse_samples: int,
    stage1_medium_samples: int,
    stage1_fine_samples: int,
    sample_count: int = 10,
) -> ReflectionOutcome:
    if not enabled:
        return ReflectionOutcome(enabled=False, attempted=False, succeeded=False)

    if attempt_max <= 0:
        return ReflectionOutcome(enabled=True, attempted=False, succeeded=False, reason="attempt_max<=0")

    print("[Reflection] Start generating reason and suggestion")
    print(f"[Reflection] object_name={object_name}, selected_frame_index={selected_frame_index}, selected_frame_filename={selected_frame_filename}")

    from datasets import get_video_dir

    dataset_key = dataset.strip().lower()
    temp_image_path: Path | None = None
    if dataset_key == "a2d" and selected_frame_index is not None:
        a2d_video_path = get_video_dir(dataset, dataset_root, video_id)
        temp_image_path = extract_video_frame_to_jpeg(a2d_video_path, selected_frame_index)
        image_path = temp_image_path
    elif dataset_key == "a2d":
        image_path = batch_root / video_id / (selected_frame_filename or "")
    else:
        image_path = get_video_dir(dataset, dataset_root, video_id) / (selected_frame_filename or "")

    try:
        mllm_reason, mllm_suggestion = _ask_mllm_for_reflection(
            base_url=base_url,
            model=model,
            api_key=api_key,
            extra_body=extra_body,
            prompt_text=_build_reflection_query(
                object_index=object_index,
                object_name=object_name,
                original_prompt=original_prompt,
                selected_frame_index=selected_frame_index,
                selected_frame_filename=selected_frame_filename,
                target_event=target_event,
                failure_reason=failure_reason,
            ),
            selected_frame_filename=selected_frame_filename,
            image_path=image_path if image_path.exists() else None,
        )
    finally:
        if temp_image_path is not None:
            temp_image_path.unlink(missing_ok=True)
    print(f"[Reflection] reason={mllm_reason}")
    print(f"[Reflection] suggestion={mllm_suggestion}")

    reflected_prompt = _build_reflection_query(
        object_index=object_index,
        object_name=object_name,
        original_prompt=original_prompt,
        selected_frame_index=selected_frame_index,
        selected_frame_filename=selected_frame_filename,
        target_event=target_event,
        failure_reason=failure_reason,
        mllm_reason=mllm_reason,
        mllm_suggestion=mllm_suggestion,
        banned_frame=selected_frame_index,
    )

    last_err: Exception | None = None
    for attempt in range(1, attempt_max + 1):
        retry_image_path: Path | None = None
        retry_temp_image_path: Path | None = None
        try:
            results, retry_meta, final_prompt, selected_frames = _run_stage1_retry(
                dataset=dataset,
                dataset_root=dataset_root,
                batch_root=batch_root,
                video_id=video_id,
                prompt_text=reflected_prompt,
                model=model,
                base_url=base_url,
                send_generate_request=send_generate_request,
                call_sam_service=call_sam_service,
                debug=debug,
                max_turn=stage1_max_turn,
                empty_answer_confirm_turns=stage1_empty_answer_confirm_turns,
                coarse_samples=stage1_coarse_samples,
                medium_samples=stage1_medium_samples,
                fine_samples=stage1_fine_samples,
                sample_count=sample_count,
            )
            if not results:
                raise ValueError("Reflection retry returned empty results")

            first = dict(results[0])
            if dataset_key == "a2d":
                frame_index = first.get("actual_frame_index")
                if not isinstance(frame_index, int) or isinstance(frame_index, bool) or frame_index < 0:
                    if selected_frame_index is None:
                        raise ValueError("A2D reflection requires a zero-based frame index")
                    frame_index = int(selected_frame_index)
                first["actual_frame_index"] = frame_index
                first["actual_frame_filename"] = f"{frame_index + 1:05d}.jpg"
            new_frame_filename = first.get("actual_frame_filename")
            if dataset_key == "a2d":
                actual_frame_index = first.get("actual_frame_index")
                if isinstance(actual_frame_index, int):
                    a2d_video_path = get_video_dir(dataset, dataset_root, video_id)
                    retry_temp_image_path = extract_video_frame_to_jpeg(a2d_video_path, actual_frame_index)
                elif selected_frame_index is not None:
                    a2d_video_path = get_video_dir(dataset, dataset_root, video_id)
                    retry_temp_image_path = extract_video_frame_to_jpeg(a2d_video_path, selected_frame_index)
                else:
                    raise FileNotFoundError("Could not resolve reflected A2D frame path from the selected frame index")
                retry_image_path = retry_temp_image_path
            else:
                retry_image_path = get_video_dir(dataset, dataset_root, video_id) / (new_frame_filename or selected_frame_filename or "")

            if not retry_image_path.exists():
                raise FileNotFoundError(f"Reflected image not found: {retry_image_path}")
            stage2_prompt = first.get("discriminative_description") or final_prompt

            from sam3.agent.agent_core import agent_inference
            from stage2.run_sam3_agent_from_batch_result import run_sam3_agent_for_item

            reflected_item = dict(first)
            # The extracted JPEG has a temporary name. Keep the canonical video
            # frame filename so propagation can recover the same physical seed.
            reflected_item["image_path"] = str(retry_image_path)
            # Keep the original object folder from the failed stage2 run so reflection overwrites
            # the same target directory instead of creating a new one for the reflected phrase.
            reflected_item["object_name"] = object_name
            final_output_dict, pred_json_path = run_sam3_agent_for_item(
                reflected_item,
                {"target_event": target_event, "results": [reflected_item]},
                video_id=video_id,
                json_id=json_id,
                dataset=dataset,
                dataset_root=dataset_root,
                batch_root=batch_root,
                output_root=output_root,
                send_generate_request=send_generate_request,
                call_sam_service=call_sam_service,
                agent_inference=agent_inference,
                llm_model=model,
                prompt_source="discriminative_description",
                debug=debug,
                overwrite=True,
                object_index=object_index,
                output_video_id=output_video_id or video_id,
                run_root_override=run_root_override,
            )
            pred_count = len(final_output_dict.get("pred_masks", []))

            output_dir.mkdir(parents=True, exist_ok=True)
            retry_summary = {
                "attempt": attempt,
                "reflected_prompt": reflected_prompt,
                "mllm_reason": mllm_reason,
                "mllm_suggestion": mllm_suggestion,
                "retry_meta": retry_meta,
                "selected_frames": [
                    {"frame_index": idx, "frame_name": path.name}
                    for idx, path in selected_frames
                ],
                "result": first,
                "new_stage2_pred_masks": pred_count,
                "new_stage2_image_path": str(retry_image_path),
                "new_stage2_status": "success" if pred_count > 0 else "empty_masks",
            }
            (output_dir / "reflection_summary.json").write_text(
                json.dumps(retry_summary, indent=2, ensure_ascii=False),
                encoding="utf-8",
            )

            if first.get("actual_frame_filename"):
                selected_frame_filename = str(first["actual_frame_filename"])
            if first.get("actual_frame_index") is not None:
                selected_frame_index = int(first["actual_frame_index"])

            if pred_count <= 0:
                last_err = ValueError("Reflected stage2 still produced empty masks")
                continue

            return ReflectionOutcome(
                enabled=True,
                attempted=True,
                succeeded=True,
                reason=mllm_reason,
                suggestion=mllm_suggestion,
                retry_summary=retry_summary,
                deleted_output_dir=True,
            )
        except Exception as exc:
            last_err = exc
        finally:
            if retry_temp_image_path is not None:
                retry_temp_image_path.unlink(missing_ok=True)

    return ReflectionOutcome(
        enabled=True,
        attempted=True,
        succeeded=False,
        reason=mllm_reason if "mllm_reason" in locals() else None,
        suggestion=mllm_suggestion if "mllm_suggestion" in locals() else None,
        retry_summary={"error": f"{type(last_err).__name__}: {last_err}"} if last_err else None,
        deleted_output_dir=False,
    )


def cleanup_failed_output_dir(output_dir: Path) -> bool:
    if output_dir.exists():
        shutil.rmtree(output_dir, ignore_errors=True)
        return True
    return False
