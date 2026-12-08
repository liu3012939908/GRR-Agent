#!/usr/bin/env python3
"""Refine overlap badcases by deduplicating source QA targets and rerunning missing ones."""

from __future__ import annotations

import argparse
import json
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any

if __package__ in {None, ""}:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from datasets import DATASET_CONFIGS
from stage3.dataset_config import resolve_stage3_paths, video_id_aliases
from stage1.run_ark_video_qa_iterative import (
    DEFAULT_BASE_URL,
    DEFAULT_MODEL,
    build_prompt_text,
    build_result_payload,
    call_api,
    extract_answer,
    normalize_result_records,
    prepare_request,
    save_json,
)

DEFAULT_UNIFORM_SAMPLE_COUNT = 10
DEFAULT_DATASET = "mevis"


@dataclass
class DeduplicationPlan:
    video_id: str
    json_id: str
    batch_json_path: Path
    target_event: str | None
    source_result_count: int
    kept_indices: list[int]
    removed_indices: list[int]
    overlap_pairs: list[dict[str, Any]]
    dedup_results: list[dict[str, Any]]


@dataclass
class CountDecision:
    estimated_count: int
    sampled_frames: int
    prompt_text: str
    raw_answer: str


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Rerun refined QA for overlap badcases with deduplication-aware refinement.",
    )
    parser.add_argument("--scan-json", default=None, help="Path to scan report JSON")
    parser.add_argument("--output-root", default=None, help="Exact directory where refined QA outputs are saved")
    parser.add_argument("--dataset", default=DEFAULT_DATASET, choices=sorted(DATASET_CONFIGS), help="Dataset key used by stage1 prepare_request")
    parser.add_argument("--dataset-root", default=None, help="Dataset frame root")
    parser.add_argument("--meta-json", default=None, help="Dataset expression metadata")
    parser.add_argument("--batch-root", default=None, help="Original batch_ark_video_qa_iterative root")
    parser.add_argument("--base-url", default=DEFAULT_BASE_URL, help="OpenAI-compatible API base URL")
    parser.add_argument("--model", default=DEFAULT_MODEL, help="Model name")
    parser.add_argument("--sample-count", type=int, default=DEFAULT_UNIFORM_SAMPLE_COUNT, help="Uniform sampled frames for count estimation")
    parser.add_argument("--only-video-id", action="append", help="Optional filter; may be passed multiple times")
    parser.add_argument("--only-json-id", action="append", help="Optional filter; may be passed multiple times")
    parser.add_argument("--limit", type=int, help="Limit the number of badcase expressions to process")
    parser.add_argument("--overwrite", action="store_true", help="Overwrite existing refined QA files")
    parser.add_argument("--dry-run", action="store_true", help="Build payloads without calling the API")
    return parser.parse_args()


def load_scan_report(scan_json: Path) -> dict[str, Any]:
    return json.loads(scan_json.read_text(encoding="utf-8"))


def normalize_overlap_badcases(scan: dict[str, Any]) -> list[dict[str, Any]]:
    return list(scan.get("overlap_badcases", []))


def build_group_key(video_id: str, json_id: str) -> tuple[str, str]:
    return video_id, str(json_id)


def index_overlap_badcases(overlap_badcases: list[dict[str, Any]]) -> dict[tuple[str, str], list[dict[str, Any]]]:
    indexed: dict[tuple[str, str], list[dict[str, Any]]] = {}
    for item in overlap_badcases:
        key = build_group_key(item["video_id"], item["json_id"])
        indexed.setdefault(key, []).append(item)
    return indexed


def resolve_source_batch_json(batch_root: Path, video_id: str, json_id: str) -> Path:
    video_id = video_id.replace("\\", "/")
    candidates = [
        batch_root / video_id / f"{json_id}.json",
        batch_root / video_id / json_id / "result.json",
        batch_root / video_id / json_id / f"{json_id}.json",
    ]
    for path in candidates:
        if path.exists():
            return path
    matches = list(batch_root.rglob(f"{video_id}/**/{json_id}.json"))
    if matches:
        return sorted(matches)[0]
    raise FileNotFoundError(f"Cannot locate source batch json for {video_id}/{json_id} under {batch_root}")


def resolve_lookup_video_id(dataset: str, group_video_id: str, source: dict[str, Any]) -> str:
    """Keep expression directory identity separate from the physical video id."""
    group_video_id = group_video_id.replace("\\", "/")
    source_video_id = str(source.get("video_id") or group_video_id).replace("\\", "/")
    if dataset == "reasonvos":
        composite_id = str(source.get("vid_id") or group_video_id)
        if source_video_id not in {composite_id, group_video_id}:
            return source_video_id
        if source.get("vid_id") and source_video_id != composite_id:
            return source_video_id
        # Stage 1 writes <source>_<video_id>_<obj_id> directories. Split at
        # the outer separators so underscores inside video ids are retained.
        if "_" in composite_id:
            remainder = composite_id.split("_", 1)[1]
            if "_" in remainder:
                return remainder.rsplit("_", 1)[0]
        return source_video_id
    if dataset == "jhmdb" and "/" in group_video_id:
        return group_video_id
    return source_video_id


def source_context(source: dict[str, Any]) -> dict[str, Any]:
    return {key: source[key] for key in ("vid_id", "obj_id", "eval_frame_indices") if key in source}


def select_overlap_dedup_indices(source: dict[str, Any], overlap_items: list[dict[str, Any]]) -> tuple[list[int], list[int]]:
    result_count = len(source.get("results", []))
    removed: set[int] = set()
    for item in overlap_items:
        a = int(item.get("object_a_index"))
        b = int(item.get("object_b_index"))
        removed.add(max(a, b))
    kept = [idx for idx in range(1, result_count + 1) if idx not in removed]
    return kept, sorted(removed)


def prune_source_results(source: dict[str, Any], kept_indices: list[int]) -> list[dict[str, Any]]:
    results = source.get("results", [])
    kept_zero_based = {idx - 1 for idx in kept_indices}
    return [dict(item) for i, item in enumerate(results) if i in kept_zero_based]


def build_count_prompt(target_event: str | None, kept_results: list[dict[str, Any]]) -> str:
    kept_names = [item.get("object_name", f"object_{i + 1}") for i, item in enumerate(kept_results)]
    return (
        "请根据视频内容和原始文本查询，判断该目标事件在视频中一共有几个独立目标。"
        f"原始文本查询：{target_event or ''}\n"
        f"当前已保留目标列表：{json.dumps(kept_names, ensure_ascii=False)}\n"
        "请只输出一个整数，不要解释，这个整数不需要""、[]、{}、()括起来，只需要输出一个整数即可。"
    )


def parse_count_answer(answer_text: str) -> int:
    text = answer_text.strip()
    for tag_pair in [("<answer>", "</answer>"), ("<think>", "</think>")]:
        start_tag, end_tag = tag_pair
        if start_tag in text and end_tag in text:
            start = text.find(start_tag) + len(start_tag)
            end = text.find(end_tag, start)
            if end != -1:
                text = text[start:end].strip()
                break
    try:
        return int(text)
    except Exception:
        pass
    for token in text.replace("，", " ").replace(",", " ").split():
        if token.lstrip("+-").isdigit():
            return int(token)
    raise ValueError(f"Cannot parse count from answer: {answer_text}")


def build_count_estimation_bundle(*, video_id: str, dataset_root: str | Path, prompt_text: str, model: str, sample_count: int, dataset: str = DEFAULT_DATASET) -> Any:
    return prepare_request(
        video_id=video_id,
        dataset=dataset,
        dataset_root=dataset_root,
        prompt_text=prompt_text,
        model=model,
        uniform_sample_count=sample_count,
    )


def estimate_target_count(*, video_id: str, dataset_root: str | Path, target_event: str | None, kept_results: list[dict[str, Any]], base_url: str, model: str, sample_count: int, dry_run: bool, dataset: str = DEFAULT_DATASET) -> CountDecision:
    prompt_text = build_count_prompt(target_event, kept_results)
    bundle = build_count_estimation_bundle(
        video_id=video_id,
        dataset_root=dataset_root,
        prompt_text=prompt_text,
        model=model,
        sample_count=sample_count,
        dataset=dataset,
    )
    if dry_run:
        return CountDecision(
            estimated_count=len(kept_results),
            sampled_frames=len(bundle.selected_frames),
            prompt_text=prompt_text,
            raw_answer="",
        )
    response = call_api(bundle.payload, base_url)
    answer = extract_answer(response)
    return CountDecision(
        estimated_count=parse_count_answer(answer),
        sampled_frames=len(bundle.selected_frames),
        prompt_text=prompt_text,
        raw_answer=answer,
    )


def build_refine_prompt(target_event: str | None, kept_results: list[dict[str, Any]], dataset: str | None = None) -> str:
    kept_names = [item.get("object_name", f"object_{i + 1}") for i, item in enumerate(kept_results)]
    kept_desc = [item.get("discriminative_description", "") for item in kept_results]
    return (
        build_prompt_text(target_event=target_event, response_format="json", dataset=dataset)
        + "\n\n# Deduplication Constraint\n"
        + "The following objects are already confirmed and must not be selected again:\n"
        + json.dumps({"object_names": kept_names, "descriptions": kept_desc}, ensure_ascii=False)
        + "\nOnly search for additional missing targets."
    )


def deduplicate_source_json(source: dict[str, Any], overlap_items: list[dict[str, Any]]) -> DeduplicationPlan:
    kept_indices, removed_indices = select_overlap_dedup_indices(source, overlap_items)
    dedup_results = prune_source_results(source, kept_indices)
    return DeduplicationPlan(
        video_id=str(source.get("video_id", "")),
        json_id=str(source.get("expression_id", "")),
        batch_json_path=Path(source.get("__batch_json_path", "")),
        target_event=source.get("target_event"),
        source_result_count=len(source.get("results", [])),
        kept_indices=kept_indices,
        removed_indices=removed_indices,
        overlap_pairs=list(overlap_items),
        dedup_results=dedup_results,
    )


def run_refinement_for_missing_objects(*, video_id: str, dataset_root: str | Path, target_event: str | None, kept_results: list[dict[str, Any]], base_url: str, model: str, dry_run: bool, dataset: str = DEFAULT_DATASET, sample_count: int = DEFAULT_UNIFORM_SAMPLE_COUNT) -> tuple[list[dict[str, Any]], str]:
    prompt_text = build_refine_prompt(target_event, kept_results, dataset=dataset)
    print(f"[INFO] 4.1) building refinement prompt for missing targets: {video_id}")
    print(f"[INFO] 4.2) kept_objects={json.dumps([r.get('object_name', '') for r in kept_results], ensure_ascii=False)}")
    bundle = prepare_request(
        video_id=video_id,
        dataset=dataset,
        dataset_root=dataset_root,
        prompt_text=prompt_text,
        model=model,
        uniform_sample_count=sample_count,
    )
    print(
        f"[INFO] 4.3) selected_frames(strategy={bundle.selection_strategy}, total={bundle.total_frames}, count={len(bundle.selected_frames)}): "
        f"{[frame_idx for frame_idx, _ in bundle.selected_frames]}"
    )
    if dry_run:
        print(f"[INFO] 4.4) dry-run enabled, skip API call for {video_id}")
        return [], prompt_text
    response = call_api(bundle.payload, base_url)
    answer = extract_answer(response)
    print(f"[INFO] 4.4) raw refine answer: {answer}")
    results = normalize_result_records(answer, bundle.selected_frames)
    print(f"[INFO] 4.5) normalized refine results count={len(results)}")
    return results, answer


def build_final_payload(*, video_id: str, target_event: str | None, bundle: Any, results: list[dict[str, Any]], raw_response_text: str | None = None, expression_id: str | None = None, extra: dict[str, Any] | None = None, dataset: str = DEFAULT_DATASET) -> dict[str, Any]:
    if dataset.strip().lower() == "a2d":
        for record in results:
            frame_index = record.get("actual_frame_index")
            if isinstance(frame_index, int) and not isinstance(frame_index, bool) and frame_index >= 0:
                record["actual_frame_filename"] = f"{frame_index + 1:05d}.jpg"
    payload = build_result_payload(
        video_id=video_id,
        prompt_label="target_event",
        prompt_value=target_event or "",
        bundle=bundle,
        results=results,
        raw_response_text=raw_response_text,
    )
    if expression_id is not None:
        payload["expression_id"] = "0" if dataset.strip().lower() == "jhmdb" else expression_id
    if extra:
        payload.update(extra)
    return payload


def main() -> int:
    args = parse_args()
    paths = resolve_stage3_paths(
        args.dataset, batch_root=args.batch_root, dataset_root=args.dataset_root,
        meta_json=args.meta_json, model=args.model,
    )
    args.dataset = paths.dataset
    args.dataset_root = str(paths.dataset_root)
    args.meta_json = str(paths.meta_json)
    args.batch_root = str(paths.batch_root)
    args.scan_json = args.scan_json or str(paths.scan_json)
    args.output_root = args.output_root or str(paths.refine_batch_root)
    print("[INFO] Loading scan report...")
    scan = load_scan_report(Path(args.scan_json))
    overlap_items = normalize_overlap_badcases(scan)
    overlap_items = [{**item, "video_id": str(item["video_id"]).replace("\\", "/")} for item in overlap_items]
    overlap_index = index_overlap_badcases(overlap_items)
    output_root = Path(args.output_root)
    only_video_ids = {str(value).replace("\\", "/") for value in (args.only_video_id or [])}
    only_json_ids = set(args.only_json_id or [])
    batch_root = Path(args.batch_root)

    print(
        json.dumps(
            {
                "scan_json": str(Path(args.scan_json).resolve()),
                "output_root": str(output_root.resolve()),
                "batch_root": str(batch_root.resolve()),
                "dataset_root": str(Path(args.dataset_root).resolve()),
                "groups_in_scan": len(overlap_index),
                "limit": args.limit,
                "dry_run": args.dry_run,
            },
            ensure_ascii=False,
            indent=2,
        )
    )

    success_count = 0
    skip_count = 0
    error_count = 0
    refine_needed_count = 0
    noop_count = 0

    for (video_id, json_id), items in sorted(overlap_index.items()):
        if args.limit is not None and success_count + skip_count + error_count >= args.limit:
            break
        if only_json_ids and json_id not in only_json_ids:
            continue

        try:
            source_path = resolve_source_batch_json(batch_root, video_id, json_id)
            source = json.loads(source_path.read_text(encoding="utf-8"))
            lookup_video_id = resolve_lookup_video_id(args.dataset, video_id, source)
            if only_video_ids and not ((video_id_aliases(video_id, source) | {lookup_video_id}) & only_video_ids):
                continue
            source["__batch_json_path"] = str(source_path)
            dedup_plan = deduplicate_source_json(source, items)
            dedup_plan.video_id = video_id
            dedup_plan.json_id = json_id
            dedup_plan.batch_json_path = source_path
            payload_video_id = lookup_video_id if args.dataset == "reasonvos" else video_id
            preserved_context = source_context(source)
        except Exception as exc:
            error_count += 1
            print(f"error {video_id}/{json_id}: {type(exc).__name__}: {exc}")
            continue

        output_path = output_root / video_id / f"{json_id}.json"
        print(f"[INFO] Processing group {video_id}/{json_id} | overlap_items={len(items)} | output={output_path}")
        if output_path.exists() and not args.overwrite:
            skip_count += 1
            print(f"[INFO] skip existing {video_id}/{json_id} -> {output_path}")
            continue

        try:
            print(f"[INFO] 1) resolving source batch json under {batch_root}")
            count_decision = estimate_target_count(
                video_id=lookup_video_id,
                dataset_root=args.dataset_root,
                target_event=dedup_plan.target_event,
                kept_results=dedup_plan.dedup_results,
                base_url=args.base_url,
                model=args.model,
                sample_count=args.sample_count,
                dry_run=args.dry_run,
                dataset=args.dataset,
            )
            kept_count = len(dedup_plan.dedup_results)
            print(
                f"[INFO] 2) mllm count estimation: estimated={count_decision.estimated_count}, "
                f"kept_after_dedup={kept_count}, sampled_frames={count_decision.sampled_frames}"
            )
            if count_decision.estimated_count <= kept_count:
                noop_count += 1
                print(f"[INFO] 3) no refinement needed for {video_id}/{json_id}")
                bundle = prepare_request(
                    video_id=lookup_video_id,
                    dataset=args.dataset,
                    dataset_root=args.dataset_root,
                    prompt_text=build_refine_prompt(dedup_plan.target_event, dedup_plan.dedup_results, dataset=args.dataset),
                    model=args.model,
                    uniform_sample_count=args.sample_count,
                )
                payload = build_final_payload(
                    video_id=payload_video_id,
                    target_event=dedup_plan.target_event,
                    bundle=bundle,
                    results=dedup_plan.dedup_results,
                    raw_response_text=count_decision.raw_answer if count_decision.raw_answer else None,
                    expression_id=json_id,
                    dataset=args.dataset,
                    extra={
                        **preserved_context,
                        "deduplicated_from_overlap": True,
                        "dedup_kept_indices": dedup_plan.kept_indices,
                        "dedup_removed_indices": dedup_plan.removed_indices,
                        "overlap_badcase_count": len(items),
                    },
                )
                save_json(payload, output_path)
                success_count += 1
                print(f"[INFO] saved-noop {video_id}/{json_id} -> {output_path}")
                continue

            refine_needed_count += 1
            print(f"[INFO] 3) refinement needed, rerunning missing-object QA for {video_id}/{json_id}")
            print(f"[INFO] 3.1) dedup_kept_count={kept_count}, estimated_total={count_decision.estimated_count}")
            missing_results, refine_answer = run_refinement_for_missing_objects(
                video_id=lookup_video_id,
                dataset_root=args.dataset_root,
                target_event=dedup_plan.target_event,
                kept_results=dedup_plan.dedup_results,
                base_url=args.base_url,
                model=args.model,
                dry_run=args.dry_run,
                dataset=args.dataset,
                sample_count=args.sample_count,
            )
            print(f"[INFO] 4) missing_results_found={len(missing_results)}")
            merged_results = dedup_plan.dedup_results + missing_results
            bundle = prepare_request(
                video_id=lookup_video_id,
                dataset=args.dataset,
                dataset_root=args.dataset_root,
                prompt_text=build_refine_prompt(dedup_plan.target_event, dedup_plan.dedup_results, dataset=args.dataset),
                model=args.model,
                uniform_sample_count=args.sample_count,
            )
            payload = build_final_payload(
                video_id=payload_video_id,
                target_event=dedup_plan.target_event,
                bundle=bundle,
                results=merged_results,
                raw_response_text=refine_answer if not args.dry_run else count_decision.raw_answer,
                expression_id=json_id,
                dataset=args.dataset,
                extra={
                    **preserved_context,
                    "deduplicated_from_overlap": True,
                    "dedup_kept_indices": dedup_plan.kept_indices,
                    "dedup_removed_indices": dedup_plan.removed_indices,
                    "overlap_badcase_count": len(items),
                    "mlmm_estimated_count": count_decision.estimated_count,
                    "dedup_result_count": kept_count,
                    "refine_added_count": len(missing_results),
                    "count_sampled_frames": count_decision.sampled_frames,
                },
            )
            save_json(payload, output_path)
            success_count += 1
            print(f"[INFO] 5) saved-refined {video_id}/{json_id} -> {output_path}")
        except Exception as exc:
            error_count += 1
            print(f"[ERROR] {video_id}/{json_id}: {type(exc).__name__}: {exc}")

    print(
        json.dumps(
            {
                "groups": len(overlap_index),
                "success_count": success_count,
                "skip_count": skip_count,
                "error_count": error_count,
                "refine_needed_count": refine_needed_count,
                "noop_count": noop_count,
                "output_root": str(output_root.resolve()),
            },
            ensure_ascii=False,
            indent=2,
        )
    )
    print("[INFO] done")
    return 0 if error_count == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
