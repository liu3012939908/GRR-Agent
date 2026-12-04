#!/usr/bin/env python3
"""Run the official SAM3 image agent on objects from a batch result JSON."""

from __future__ import annotations

import argparse
import json
import os
import re
import sys
from functools import partial
from pathlib import Path
from typing import Any
import warnings
warnings.filterwarnings("ignore", category=UserWarning)
from datasets import extract_video_frame_to_jpeg, get_dataset_config, get_video_dir


DEFAULT_BATCH_ROOT = "outputs/mevis/valid/batch_ark_video_qa_iterative"
DEFAULT_DATASET = "mevis"
DEFAULT_DATASET_ROOT = "dataset"
DEFAULT_OUTPUT_ROOT = "outputs/mevis/valid"
DEFAULT_SAM3_OFFICIAL_ROOT = "sam3_official"
DEFAULT_CHECKPOINT = os.environ.get("SAM3_CHECKPOINT", "checkpoints/sam3.pt")
DEFAULT_BASE_URL = "https://ark.cn-beijing.volces.com/api/coding/v3"
DEFAULT_MODEL = "doubao-seed-2.1-pro"
#DEFAULT_BASE_URL = "https://maas-coding-api.cn-huabei-1.xf-yun.com/v2"
#DEFAULT_MODEL = "astron-code-latest"
#DEFAULT_BASE_URL = "https://ws-k3qw813gpet4u3c6.cn-beijing.maas.aliyuncs.com/compatible-mode/v1"
#DEFAULT_MODEL = "qwen3-vl-8b-instruct"

def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Read one batch result JSON, locate its selected frame(s), and run the "
            "official SAM3 agent with an external OpenAI-compatible multimodal LLM."
        )
    )
    parser.add_argument("--video-id", required=True, help="Video id, e.g. 214dec75cbd0")
    parser.add_argument("--json-id", required=True, help="Batch-result JSON stem, e.g. 10")
    parser.add_argument("--dataset", default=DEFAULT_DATASET, help="Dataset key, e.g. mevis, reasonvos, a2d")
    parser.add_argument(
        "--batch-root",
        default=DEFAULT_BATCH_ROOT,
        help="Directory containing outputs/batch_ark_video_qa/<video>/<json>.json",
    )
    parser.add_argument(
        "--dataset-root",
        default=None,
        help="Override dataset root directory; defaults to the selected dataset config",
    )
    parser.add_argument(
        "--output-root",
        default=DEFAULT_OUTPUT_ROOT,
        help="Directory to save agent outputs",
    )
    parser.add_argument(
        "--sam3-official-root",
        default=DEFAULT_SAM3_OFFICIAL_ROOT,
        help="Path to the official SAM3 codebase",
    )
    parser.add_argument(
        "--checkpoint",
        default=DEFAULT_CHECKPOINT,
        help="Path to the local SAM3 checkpoint",
    )
    parser.add_argument(
        "--device",
        default="cuda",
        help="Torch device for SAM3, e.g. cuda, cuda:0, cpu",
    )
    parser.add_argument(
        "--confidence-threshold",
        type=float,
        default=0.5,
        help="Confidence threshold for the SAM3 image processor",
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
        help="Optional JSON string passed to chat.completions.create as extra_body",
    )
    parser.add_argument(
        "--object-index",
        action="append",
        type=int,
        help="Optional 1-based object index from the JSON results list; may be passed multiple times",
    )
    parser.add_argument(
        "--prompt-source",
        choices=("discriminative_description", "object_name", "target_event"),
        default="discriminative_description",
        help="Which text source to use as the SAM3 agent prompt",
    )
    parser.add_argument(
        "--use-object-name",
        action="store_true",
        help="Deprecated alias for --prompt-source object_name",
    )
    parser.add_argument(
        "--debug",
        action="store_true",
        help="Enable SAM3 agent debug outputs",
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Overwrite existing pred.json outputs",
    )
    return parser.parse_args()


def safe_name(text: str) -> str:
    text = re.sub(r"[^\w\-\.]+", "_", text.strip(), flags=re.UNICODE)
    return text.strip("._") or "item"


def import_agent_modules(sam3_official_root: Path):
    root_str = str(sam3_official_root.resolve())
    if root_str not in sys.path:
        sys.path.insert(0, root_str)

    from sam3 import build_sam3_image_model
    from sam3.agent.agent_core import agent_inference
    from sam3.agent.client_llm import send_generate_request as send_generate_request_orig
    from sam3.agent.client_sam3 import call_sam_service as call_sam_service_orig
    from sam3.model.sam3_image_processor import Sam3Processor

    return (
        build_sam3_image_model,
        Sam3Processor,
        agent_inference,
        send_generate_request_orig,
        call_sam_service_orig,
    )


def load_result_json(batch_root: Path, video_id: str, json_id: str) -> dict[str, Any]:
    json_path = batch_root / video_id / f"{json_id}.json"
    if not json_path.exists():
        raise FileNotFoundError(f"Result JSON not found: {json_path}")
    with open(json_path, "r", encoding="utf-8") as f:
        data = json.load(f)
    if "results" not in data or not isinstance(data["results"], list):
        raise ValueError(f"Invalid result JSON format: {json_path}")
    return data


def normalize_frame_item(item: dict[str, Any], dataset: str) -> dict[str, Any]:
    """Keep A2D's serialized filename tied to its zero-based decoder index."""
    normalized = dict(item)
    if dataset.strip().lower() == "a2d":
        index = normalized.get("actual_frame_index")
        if isinstance(index, int) and not isinstance(index, bool) and index >= 0:
            normalized["actual_frame_filename"] = f"{index + 1:05d}.jpg"
    return normalized


def _frame_filename_for_item(item: dict[str, Any], dataset: str = "") -> str | None:
    item = normalize_frame_item(item, dataset)
    frame_filename = item.get("actual_frame_filename")
    if isinstance(frame_filename, str) and frame_filename:
        return frame_filename
    frame_filename = item.get("frame_filename")
    if isinstance(frame_filename, str) and frame_filename:
        return frame_filename
    actual_index = item.get("actual_frame_index")
    if isinstance(actual_index, int):
        return f"{actual_index:05d}.jpg"
    best_frame = item.get("best_frame")
    if isinstance(best_frame, int):
        return f"{best_frame:05d}.jpg"
    return None


def _resolve_image_path(
    dataset: str,
    dataset_root: Path,
    batch_root: Path,
    video_id: str,
    json_id: str,
    item: dict[str, Any],
) -> Path:
    dataset = dataset.strip().lower()

    explicit_image_path = item.get("image_path")
    if isinstance(explicit_image_path, str) and explicit_image_path:
        explicit_path = Path(explicit_image_path)
        if explicit_path.exists():
            return explicit_path

    frame_filename = _frame_filename_for_item(item, dataset)
    if not frame_filename:
        raise ValueError("Missing frame filename metadata")

    if dataset == "a2d":
        # A2D prefers the frame saved by stage1 next to the batch JSON.
        batch_frame_path = batch_root / video_id / f"{json_id}_{frame_filename}"
        if batch_frame_path.exists():
            return batch_frame_path

        video_path = get_video_dir(dataset, dataset_root, video_id)
        if not video_path.exists():
            return batch_frame_path
        actual_frame_index = item.get("actual_frame_index")
        if not isinstance(actual_frame_index, int):
            stem = Path(frame_filename).stem
            if not stem.isdigit() or int(stem) < 1:
                raise ValueError(f"Invalid A2D frame filename: {frame_filename}")
            actual_frame_index = int(stem) - 1
        extracted = extract_video_frame_to_jpeg(video_path, actual_frame_index)
        try:
            batch_frame_path.parent.mkdir(parents=True, exist_ok=True)
            batch_frame_path.write_bytes(extracted.read_bytes())
        finally:
            extracted.unlink(missing_ok=True)
        return batch_frame_path

    if dataset == "jhmdb":
        return get_video_dir(dataset, dataset_root, video_id) / frame_filename

    cfg = get_dataset_config(dataset)
    if cfg.frame_layout == "video_id_path":
        return dataset_root / video_id / frame_filename
    return dataset_root / "JPEGImages" / video_id / frame_filename


def build_processor(
    build_sam3_image_model,
    Sam3Processor,
    sam3_official_root: Path,
    checkpoint: str,
    device: str,
    confidence_threshold: float,
):
    bpe_path = sam3_official_root / "sam3" / "assets" / "bpe_simple_vocab_16e6.txt.gz"
    model = build_sam3_image_model(
        bpe_path=str(bpe_path),
        checkpoint_path=checkpoint,
        load_from_HF=False,
        device=device,
        eval_mode=True,
    )
    return Sam3Processor(model, confidence_threshold=confidence_threshold)


def select_result_items(
    result_json: dict[str, Any],
    selected_indices: set[int] | None,
) -> list[tuple[int, dict[str, Any]]]:
    selected: list[tuple[int, dict[str, Any]]] = []
    for idx, item in enumerate(result_json.get("results", []), start=1):
        if selected_indices and idx not in selected_indices:
            continue
        selected.append((idx, item))
    return selected


def run_sam3_agent_for_item(
    item: dict[str, Any],
    result_json: dict[str, Any],
    *,
    video_id: str,
    json_id: str,
    dataset: str,
    dataset_root: str | Path,
    batch_root: str | Path,
    output_root: str | Path,
    send_generate_request,
    call_sam_service,
    agent_inference,
    llm_model: str | None = None,
    prompt_source: str = "discriminative_description",
    debug: bool = False,
    overwrite: bool = False,
    object_index: int = 1,
    output_video_id: str | None = None,
    run_root_override: str | Path | None = None,
) -> tuple[dict[str, Any], Path]:
    dataset_root = Path(dataset_root)
    batch_root = Path(batch_root)
    output_root = Path(output_root)
    item = normalize_frame_item(item, dataset)
    object_name = item.get("object_name") or f"object_{object_index}"
    if prompt_source == "object_name":
        prompt = item.get("object_name")
    elif prompt_source == "target_event":
        prompt = result_json.get("target_event")
    else:
        prompt = item.get("discriminative_description")
    if not prompt:
        raise ValueError("Missing prompt text")

    frame_filename = _frame_filename_for_item(item, dataset)
    if not frame_filename:
        raise ValueError("Missing frame filename metadata")

    image_path = _resolve_image_path(dataset, dataset_root, batch_root, video_id, json_id, item).resolve()
    if not image_path.exists():
        raise FileNotFoundError(f"Image frame not found: {image_path}")

    model_name = llm_model or getattr(send_generate_request, "keywords", {}).get("model", "unknown_model")
    save_video_id = output_video_id or video_id
    if run_root_override is not None:
        run_root = Path(run_root_override)
    else:
        run_root = output_root / "sam3_agent" / safe_name(str(model_name)) / save_video_id / str(json_id)
    item_dir = run_root / f"{safe_name(object_name)}_obj_{object_index}"
    pred_json_path = item_dir / "pred.json"
    item_dir.mkdir(parents=True, exist_ok=True)
    if pred_json_path.exists() and not overwrite:
        with open(pred_json_path, "r", encoding="utf-8") as f:
            existing = json.load(f)
        return existing, pred_json_path

    agent_history, final_output_dict, rendered_final_output = agent_inference(
        str(image_path),
        prompt,
        send_generate_request=send_generate_request,
        call_sam_service=call_sam_service,
        output_dir=str(item_dir),
        debug=debug,
    )
    final_output_dict = {
        **final_output_dict,
        "video_id": video_id,
        "json_id": str(json_id),
        "object_index": object_index,
        "object_name": object_name,
        "input_prompt": prompt,
        "source_result_item": item,
    }
    pred_json_path.write_text(json.dumps(final_output_dict, indent=2, ensure_ascii=False), encoding="utf-8")
    (item_dir / "history.json").write_text(json.dumps(agent_history, indent=2, ensure_ascii=False), encoding="utf-8")
    rendered_final_output.save(item_dir / "pred.png")
    (item_dir / "input_meta.json").write_text(json.dumps({"video_id": video_id, "json_id": str(json_id), "object_index": object_index, "object_name": object_name, "image_path": str(image_path), "frame_filename": frame_filename, "actual_frame_index": item.get("actual_frame_index"), "prompt": prompt, "target_event": result_json.get("target_event")}, indent=2, ensure_ascii=False), encoding="utf-8")
    return final_output_dict, pred_json_path


def main() -> int:
    args = parse_args()
    if not args.api_key:
        raise ValueError("Missing API key; pass --api-key or set SAM3_AGENT_API_KEY")
    extra_body = json.loads(args.extra_body_json) if args.extra_body_json else None
    prompt_source = "object_name" if args.use_object_name else args.prompt_source

    batch_root = Path(args.batch_root)
    result_json = load_result_json(batch_root, args.video_id, args.json_id)
    resolved_dataset = args.dataset
    dataset_root = Path(args.dataset_root) if args.dataset_root else Path(get_dataset_config(resolved_dataset).dataset_root)
    output_root = Path(args.output_root)
    sam3_official_root = Path(args.sam3_official_root)

    selected_indices = set(args.object_index) if args.object_index else None
    selected_items = select_result_items(result_json, selected_indices)
    if not selected_items:
        raise ValueError("No matching objects selected from the result JSON")

    (
        build_sam3_image_model,
        Sam3Processor,
        agent_inference,
        send_generate_request_orig,
        call_sam_service_orig,
    ) = import_agent_modules(sam3_official_root)

    processor = build_processor(
        build_sam3_image_model=build_sam3_image_model,
        Sam3Processor=Sam3Processor,
        sam3_official_root=sam3_official_root,
        checkpoint=args.checkpoint,
        device=args.device,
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

    run_root = output_root / "sam3_agent" / safe_name(args.model) / args.video_id / str(args.json_id)
    run_root.mkdir(parents=True, exist_ok=True)

    summary: dict[str, Any] = {
        "video_id": args.video_id,
        "json_id": str(args.json_id),
        "dataset": resolved_dataset,
        "target_event": result_json.get("target_event"),
        "llm_base_url": args.base_url,
        "llm_model": args.model,
        "llm_extra_body": extra_body,
        "prompt_source": prompt_source,
        "items": [],
    }

    for obj_idx, item in selected_items:
        object_name = item.get("object_name") or f"object_{obj_idx}"
        if prompt_source == "object_name":
            prompt = item.get("object_name")
        elif prompt_source == "target_event":
            prompt = result_json.get("target_event")
        else:
            prompt = item.get("discriminative_description")
        if not prompt:
            raise ValueError(f"Missing prompt text for object index {obj_idx}")

        frame_filename = _frame_filename_for_item(item)
        if not frame_filename:
            raise ValueError(f"Missing frame filename metadata for object index {obj_idx}")

        image_path = _resolve_image_path(resolved_dataset, dataset_root, batch_root, args.video_id, args.json_id, item)
        image_path = image_path.resolve()
        if not image_path.exists():
            raise FileNotFoundError(f"Image frame not found: {image_path}")

        item_dir = run_root / f"{safe_name(object_name)}_obj_{obj_idx}"
        pred_json_path = item_dir / "pred.json"
        if pred_json_path.exists() and not args.overwrite:
            print(f"[skip] {pred_json_path} already exists")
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
        print(f"[run] object {obj_idx}: {object_name}")
        print(f"      image: {image_path}")
        print(f"      prompt: {prompt}")

        agent_history, final_output_dict, rendered_final_output = agent_inference(
            str(image_path),
            prompt,
            send_generate_request=send_generate_request,
            call_sam_service=call_sam_service,
            output_dir=str(item_dir),
            debug=args.debug,
        )

        final_output_dict = {
            **final_output_dict,
            "video_id": args.video_id,
            "json_id": str(args.json_id),
            "object_index": obj_idx,
            "object_name": object_name,
            "input_prompt": prompt,
            "source_result_item": item,
        }

        with open(pred_json_path, "w") as f:
            json.dump(final_output_dict, f, indent=2, ensure_ascii=False)
        with open(item_dir / "history.json", "w") as f:
            json.dump(agent_history, f, indent=2, ensure_ascii=False)
        rendered_final_output.save(item_dir / "pred.png")
        with open(item_dir / "input_meta.json", "w") as f:
            json.dump(
                {
                    "video_id": args.video_id,
                    "json_id": str(args.json_id),
                    "object_index": obj_idx,
                    "object_name": object_name,
                    "image_path": str(image_path),
                    "frame_filename": frame_filename,
                    "actual_frame_index": item.get("actual_frame_index"),
                    "prompt": prompt,
                    "target_event": result_json.get("target_event"),
                },
                f,
                indent=2,
                ensure_ascii=False,
            )

        summary["items"].append(
            {
                "object_index": obj_idx,
                "object_name": object_name,
                "prompt": prompt,
                "image_path": str(image_path),
                "output_dir": str(item_dir),
                "num_masks": len(final_output_dict.get("pred_masks", [])),
                "status": "completed",
            }
        )

    summary_path = run_root / "summary.json"
    with open(summary_path, "w") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)
    print(f"[done] summary written to {summary_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
