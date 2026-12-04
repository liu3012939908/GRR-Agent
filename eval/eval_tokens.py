#!/usr/bin/env python3
"""Measure API-reported tokens for the existing Stage 1 + Stage 2 pipeline.

Run from the project root:
    python eval/eval_tokens.py --dataset mevis --limit 10
    python eval/eval_tokens.py --dataset long_rvos --limit 10
    python eval/eval_tokens.py --dataset mevis --aggregate-only

Real inference requires the usual API credentials and SAM3 environment.
--dry-run and --aggregate-only do not require OpenAI, SAM3, or a GPU.
"""
from __future__ import annotations

import argparse
import contextlib
import contextvars
import csv
import hashlib
import json
import os
import sys
import time
import uuid
from collections import Counter
from datetime import datetime, timezone
from functools import partial
from pathlib import Path
from types import SimpleNamespace
from typing import Any
from unittest.mock import patch

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from datasets import DATASET_CONFIGS, get_dataset_config, load_tasks_from_meta

TOKEN_FIELDS = ("input_tokens", "output_tokens", "total_tokens")
DETAIL_FIELDS = ("cached_input_tokens", "reasoning_output_tokens")
LOCAL_META = {
    "mevis": "mevis/meta_expressions.json",
    "mevis_u": "mevis_u/meta_expressions.json",
    "long-rvos": "Long-RVOS/meta_expressions.json",
    "reasonvos": "ReasonVOS/meta_expressions.json",
    "revos": "ReVOS/meta_expressions_valid_.json",
    "ref-davis": "ref_davis/meta_expressions.json",
    "ref-youtube-vos": "ref_youtube_vos/meta_expressions.json",
    "a2d": "a2d_sentences/a2d_sentences_single_frame_test_annotations.json",
    "jhmdb": "jhmdb_sentences/jhmdb_sentences_samples_metadata.json",
}


def canonical_dataset(value: str) -> str:
    key = value.strip().lower()
    key = {name.replace("-", "_"): name for name in DATASET_CONFIGS}.get(key, key)
    if key not in DATASET_CONFIGS:
        raise argparse.ArgumentTypeError(f"Unknown dataset {value!r}; choose {', '.join(DATASET_CONFIGS)}")
    return key


def repo_path(value: str | Path) -> Path:
    path = Path(value).expanduser()
    return (path if path.is_absolute() else REPO_ROOT / path).resolve()


def now() -> str:
    return datetime.now(timezone.utc).isoformat()


def write_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(path.suffix + ".tmp")
    temp.write_text(json.dumps(value, ensure_ascii=False, indent=2), encoding="utf-8")
    temp.replace(path)


def append_jsonl(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(value, ensure_ascii=False) + "\n")
        handle.flush()


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    rows = []
    for number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        if not line.strip():
            continue
        try:
            rows.append(json.loads(line))
        except json.JSONDecodeError as exc:
            raise ValueError(f"Invalid JSON in {path}, line {number}; preserve the file before repairing it") from exc
    return rows


def as_dict(value: Any) -> dict[str, Any]:
    if value is None:
        return {}
    if isinstance(value, dict):
        return value
    if hasattr(value, "model_dump"):
        return value.model_dump()
    return vars(value)


def nonnegative_int(value: Any) -> int | None:
    return value if isinstance(value, int) and not isinstance(value, bool) and value >= 0 else None


def normalize_usage(usage: Any) -> dict[str, int | None]:
    """Cache/reasoning details are subsets; never add them to total again."""
    raw = as_dict(usage)

    def get(*keys: str) -> int | None:
        for key in keys:
            value = nonnegative_int(raw.get(key))
            if value is not None:
                return value
        return None

    incoming = get("prompt_tokens", "input_tokens")
    outgoing = get("completion_tokens", "output_tokens")
    total = get("total_tokens")
    if total is None and incoming is not None and outgoing is not None:
        total = incoming + outgoing
    incoming_details = as_dict(raw.get("prompt_tokens_details") or raw.get("input_tokens_details"))
    outgoing_details = as_dict(raw.get("completion_tokens_details") or raw.get("output_tokens_details"))
    return {
        "input_tokens": incoming,
        "output_tokens": outgoing,
        "total_tokens": total,
        "cached_input_tokens": nonnegative_int(incoming_details.get("cached_tokens")),
        "reasoning_output_tokens": nonnegative_int(outgoing_details.get("reasoning_tokens")),
    }


class MissingUsageError(RuntimeError):
    pass


class UsageRecorder:
    """Store request metadata/usage, without API keys, prompts, or image bytes."""

    def __init__(self, output_dir: Path):
        self.output_dir = output_dir
        self.current = contextvars.ContextVar("token_measurement_context", default=None)
        self.missing_usage = False

    @contextlib.contextmanager
    def context(self, **metadata: Any):
        token = self.current.set({**(self.current.get() or {}), **metadata})
        try:
            yield
        finally:
            self.current.reset(token)

    def invoke(self, create, client, args, kwargs):
        metadata = self.current.get()
        if metadata is None:
            raise RuntimeError("API call has no expression/stage context")
        if self.missing_usage:
            raise MissingUsageError("A prior response lacked usage; further requests were stopped")
        if kwargs.get("stream"):
            raise ValueError("This measurement supports non-streaming chat completions only")
        started = time.perf_counter()
        event = {
            **metadata, "call_id": uuid.uuid4().hex, "timestamp": now(),
            "model": kwargs.get("model"),
        }
        try:
            response = create(client, *args, **kwargs)
        except Exception as exc:
            event.update({
                "status": "api_error", "error_type": type(exc).__name__,
                "status_code": getattr(exc, "status_code", None), **normalize_usage(None),
                "elapsed_seconds": time.perf_counter() - started,
            })
            append_jsonl(self.output_dir / "calls.jsonl", event)
            raise
        usage = normalize_usage(getattr(response, "usage", None))
        event.update({
            "status": "response", "response_id": getattr(response, "id", None), **usage,
            "elapsed_seconds": time.perf_counter() - started,
        })
        append_jsonl(self.output_dir / "calls.jsonl", event)
        if usage["total_tokens"] is None:
            self.missing_usage = True
            raise MissingUsageError("API returned no usable token usage; measurement stopped")
        return response


@contextlib.contextmanager
def capture_openai_usage(recorder: UsageRecorder, completions_class=None):
    """Capture every SDK chat call, including callbacks in SAM3 and RDR."""
    if completions_class is None:
        try:
            from openai.resources.chat.completions import Completions
        except ImportError as exc:
            raise RuntimeError("Inference requires the project's openai package") from exc
        completions_class = Completions
    original = completions_class.create

    def measured_create(client, *args, **kwargs):
        return recorder.invoke(original, client, args, kwargs)

    with patch.object(completions_class, "create", measured_create):
        yield


def expression_key(task: dict[str, Any]) -> str:
    identity = {key: task.get(key) for key in ("video_id", "expression_id", "vid_id", "target_event")}
    return hashlib.sha256(json.dumps(identity, sort_keys=True, ensure_ascii=False).encode("utf-8")).hexdigest()[:20]


def token_totals(calls: list[dict[str, Any]]) -> dict[str, Any]:
    result: dict[str, Any] = {"calls": len(calls)}
    for field in TOKEN_FIELDS:
        known = sum(call.get(field) or 0 for call in calls)
        result["known_" + field] = known
        result[field] = known if all(call.get(field) is not None for call in calls) else None
    for field in DETAIL_FIELDS:
        reported = [call[field] for call in calls if call.get(field) is not None]
        result[field] = sum(reported) if reported else None
    result["calls_without_total_usage"] = sum(call.get("total_tokens") is None for call in calls)
    result["api_errors"] = sum(call["status"] == "api_error" for call in calls)
    return result


def aggregate(output_dir: Path) -> dict[str, Any]:
    manifest = json.loads((output_dir / "manifest.json").read_text(encoding="utf-8"))
    calls = read_jsonl(output_dir / "calls.jsonl")
    events = read_jsonl(output_dir / "expressions.jsonl")
    tasks = {task["key"]: task for task in manifest["tasks"]}
    call_map: dict[str, list[dict[str, Any]]] = {key: [] for key in tasks}
    statuses, attempts = {}, Counter()
    for event in events:
        key = event["expression_key"]
        if key not in tasks:
            raise ValueError("Expression journal does not match this manifest")
        if event["event"] == "start":
            statuses[key] = "incomplete"
            attempts[key] += 1
        else:
            statuses[key] = event["status"]
    seen = set()
    for call in calls:
        if call["expression_key"] not in tasks or call["call_id"] in seen:
            raise ValueError("Unknown expression or duplicate call_id in call journal")
        seen.add(call["call_id"])
        call_map[call["expression_key"]].append(call)
    rows = []
    for key, task in tasks.items():
        group = call_map[key]
        row = {
            "expression_key": key, "video_id": task["video_id"],
            "expression_id": task["expression_id"], "target_event": task["target_event"],
            "status": statuses.get(key, "pending"), "attempts": attempts[key], **token_totals(group),
        }
        if row["status"] == "pending":
            for field in TOKEN_FIELDS:
                row[field] = None
        for stage in ("stage1", "stage2"):
            counts = token_totals([call for call in group if call["stage"] == stage])
            row[stage + "_calls"] = counts["calls"]
            row[stage + "_known_total_tokens"] = counts["known_total_tokens"]
        row["complete_usage"] = bool(group) and row["calls_without_total_usage"] == 0
        rows.append(row)
    attempted = [row for row in rows if row["status"] != "pending"]
    measured = [row for row in attempted if row["status"] == "success" and row["complete_usage"]]
    complete = bool(rows) and len(measured) == len(rows)

    def averages(subset):
        return {
            "mean_" + field: (
                sum(row[field] for row in subset) / len(subset)
                if subset and all(row[field] is not None for row in subset) else None
            ) for field in TOKEN_FIELDS
        }

    totals = token_totals(calls)
    scope = "Stage 1 only" if manifest["config"]["stage1_only"] else (
        "Stage 1 grounding + Stage 2 SAM3-Agent, including enabled reflection"
    )
    summary = {
        "schema_version": 1, "updated_at": now(), "dataset": manifest["dataset"],
        "scope": scope + "; excludes Stage 3 and video propagation",
        "selected_expressions": len(rows), "attempted_expressions": len(attempted),
        "successful_expressions": sum(row["status"] == "success" for row in rows),
        "failed_expressions": sum(row["status"] == "error" for row in rows),
        "incomplete_expressions": sum(row["status"] == "incomplete" for row in rows),
        "expressions_with_complete_usage_and_success": len(measured),
        "measurement_complete": complete, "totals": totals,
        **(averages(rows) if complete else {"mean_" + field: None for field in TOKEN_FIELDS}),
        "measured_successful_expression_averages": averages(measured),
        "mean_known_total_tokens_per_attempted_expression": (
            totals["known_total_tokens"] / len(attempted) if attempted else None
        ),
        "stages": {}, "config": manifest["config"],
        "notes": [
            "Usage comes from the API and includes provider-counted image/history tokens.",
            "Cache/reasoning details are subsets, not additional total tokens.",
            "Unknown usage is null, never assumed zero; known totals may be partial.",
            "Resume retains prior attempt costs and skips successfully measured expressions.",
            "Dataset means stay null until every selected expression succeeds with complete usage.",
            "Calls are application-level requests; SDK-internal HTTP retries are not separately counted.",
        ],
    }
    for stage in ("stage1", "stage2"):
        counts = token_totals([call for call in calls if call["stage"] == stage])
        summary["stages"][stage] = {
            **counts,
            "mean_total_tokens_per_expression": (
                counts["total_tokens"] / len(rows) if complete and counts["total_tokens"] is not None else None
            ),
        }
    write_json(output_dir / "summary.json", summary)
    write_json(output_dir / "per_expression.json", rows)
    if rows:
        with (output_dir / "per_expression.csv").open("w", encoding="utf-8-sig", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
    return summary


class PipelineRunner:
    """Reuse the repository's task functions sequentially with one SAM3 model."""

    def __init__(self, args, output_dir: Path, recorder: UsageRecorder):
        self.args, self.output_dir, self.recorder = args, output_dir, recorder
        self.backend = None

    def load_backend(self):
        if self.backend is None:
            from stage2 import batch_run_sam3_agent_from_outputs as stage2
            from stage2.run_sam3_agent_from_batch_result import build_processor, import_agent_modules
            modules = import_agent_modules(repo_path(self.args.sam3_official_root))
            processor = build_processor(
                build_sam3_image_model=modules[0], Sam3Processor=modules[1],
                sam3_official_root=repo_path(self.args.sam3_official_root),
                checkpoint=str(repo_path(self.args.checkpoint)), device=self.args.device,
                confidence_threshold=self.args.confidence_threshold,
            )
            sender = partial(
                modules[3], server_url=self.args.stage2_base_url or self.args.base_url,
                model=self.args.stage2_model or self.args.model,
                api_key=self.args.stage2_key, extra_body=self.args.extra_body,
            )
            self.backend = (stage2, sender, partial(modules[4], sam3_processor=processor))
        return self.backend

    def run_expression(self, task: dict[str, Any], attempt_id: str) -> None:
        from stage1 import batch_ark_video_qa_iterative as stage1
        work = self.output_dir / "pipeline" / task["key"] / attempt_id
        batch_root = work / "stage1"
        config = SimpleNamespace(
            dataset=self.args.dataset, dataset_root=self.args.dataset_root,
            response_format="json", model=self.args.model, base_url=self.args.base_url,
            sample_count=self.args.sample_count, max_turn=self.args.max_turn,
            empty_answer_confirm_turns=self.args.empty_answer_confirm_turns,
            coarse_samples=self.args.coarse_samples, medium_samples=self.args.medium_samples,
            fine_samples=self.args.fine_samples, overwrite=True, fill_missing_empty_json=False,
        )
        with self.recorder.context(stage="stage1"), patch.dict(os.environ, {"ARK_API_KEY": self.args.stage1_key}):
            status, _, _, message, _ = stage1.process_task(task, args=config, output_dir=batch_root)
        if status != "success":
            raise RuntimeError("Stage 1 failed; see this expression's pipeline.log and error JSON")
        result_path = Path(message)
        result = json.loads(result_path.read_text(encoding="utf-8"))
        if self.args.stage1_only or not result.get("results"):
            return
        stage2, sender, sam_service = self.load_backend()
        stage2_task = {
            "video_id": result_path.parent.relative_to(batch_root).as_posix(),
            "json_id": result_path.stem, "result_json_path": str(result_path),
        }
        with self.recorder.context(stage="stage2"), patch.dict(os.environ, {"ARK_API_KEY": self.args.stage2_key}):
            report = stage2.run_one_task(
                stage2_task, dataset=self.args.dataset, dataset_root=Path(self.args.dataset_root),
                batch_root=batch_root, output_root=work / "stage2", send_generate_request=sender,
                call_sam_service=sam_service, overwrite=True, debug=self.args.debug,
                extra_body=self.args.extra_body, enable_reflection=self.args.reflection,
                reflection_max_rounds=self.args.reflection_max_rounds,
                reflection_stage1_max_turn=self.args.reflection_max_turn,
                reflection_stage1_empty_answer_confirm_turns=self.args.empty_answer_confirm_turns,
                reflection_stage1_coarse_samples=self.args.reflection_coarse_samples,
                reflection_stage1_medium_samples=self.args.reflection_medium_samples,
                reflection_stage1_fine_samples=self.args.reflection_fine_samples,
            )
        if report.get("has_object_error"):
            raise RuntimeError("Stage 2 had object errors; see this expression's pipeline.log and summary JSON")


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--dataset", required=True, type=canonical_dataset)
    parser.add_argument("--dataset-root")
    parser.add_argument("--meta-json")
    parser.add_argument("--output-dir")
    parser.add_argument("--limit", type=int)
    parser.add_argument("--only-video-id", action="append")
    parser.add_argument("--only-expression-id", action="append")
    parser.add_argument("--model", default="doubao-seed-2.0-pro")
    parser.add_argument("--base-url", default="https://ark.cn-beijing.volces.com/api/coding/v3")
    parser.add_argument("--stage2-model")
    parser.add_argument("--stage2-base-url")
    parser.add_argument("--api-key", help="Defaults to ARK_API_KEY/OPENAI_API_KEY/SAM3_AGENT_API_KEY")
    parser.add_argument("--stage2-api-key")
    parser.add_argument("--extra-body-json", help="Extra body for the existing Stage 2 SAM3-Agent client")
    parser.add_argument("--sample-count", type=int, help="Initial frames: 10 normally, 15 for Long-RVOS")
    parser.add_argument("--max-turn", type=int, help="Grounding budget: 3 normally, 5 for Long-RVOS")
    parser.add_argument("--empty-answer-confirm-turns", type=int, default=1)
    parser.add_argument("--coarse-samples", type=int, default=10)
    parser.add_argument("--medium-samples", type=int, default=15)
    parser.add_argument("--fine-samples", type=int, default=25)
    parser.add_argument("--reflection", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--reflection-max-rounds", type=int, default=2)
    parser.add_argument("--reflection-max-turn", type=int, default=3)
    parser.add_argument("--reflection-coarse-samples", type=int, default=8)
    parser.add_argument("--reflection-medium-samples", type=int, default=12)
    parser.add_argument("--reflection-fine-samples", type=int, default=20)
    parser.add_argument("--sam3-official-root", default="sam3_official")
    parser.add_argument("--checkpoint", default=os.environ.get("SAM3_CHECKPOINT", "checkpoints/sam3.pt"))
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--confidence-threshold", type=float, default=0.5)
    parser.add_argument("--stage1-only", action="store_true")
    parser.add_argument("--debug", action="store_true")
    parser.add_argument("--resume", action="store_true", help="Repeat the original selection/config with this flag")
    parser.add_argument("--keep-going", action="store_true", help="Continue after expression errors; missing usage always stops")
    parser.add_argument("--report-every", type=int, default=10, help="Rebuild summary every N expressions, and always on exit")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--dry-run", action="store_true", help="Print selection/config without API/GPU work")
    mode.add_argument("--aggregate-only", action="store_true", help="Rebuild statistics without inference")
    args = parser.parse_args(argv)
    for name in (
        "limit", "sample_count", "max_turn", "coarse_samples", "medium_samples", "fine_samples",
        "reflection_max_turn", "reflection_coarse_samples", "reflection_medium_samples", "reflection_fine_samples",
        "report_every",
    ):
        if getattr(args, name) is not None and getattr(args, name) <= 0:
            parser.error(f"--{name.replace('_', '-')} must be positive")
    if args.reflection_max_rounds < 0 or args.empty_answer_confirm_turns < 0:
        parser.error("Reflection/empty-answer round budgets cannot be negative")
    return args


def prepare_manifest(args) -> dict[str, Any]:
    cfg = get_dataset_config(args.dataset)
    args.dataset_root = str(repo_path(args.dataset_root or cfg.dataset_root))
    if args.sample_count is None:
        args.sample_count = 15 if args.dataset == "long-rvos" else 10
    if args.max_turn is None:
        args.max_turn = 5 if args.dataset == "long-rvos" else 3
    if args.meta_json:
        meta_path = repo_path(args.meta_json)
    else:
        candidates = [
            Path(args.dataset_root) / Path(cfg.meta_json).name,
            repo_path(cfg.meta_json), REPO_ROOT / "dataset" / LOCAL_META[args.dataset],
        ]
        meta_path = next((p for p in candidates if p.is_file()), candidates[0])
    args.meta_json = str(meta_path)
    tasks = load_tasks_from_meta(meta_path, set(args.only_video_id) if args.only_video_id else None)
    if args.only_expression_id:
        tasks = [t for t in tasks if str(t["expression_id"]) in set(args.only_expression_id)]
    if args.limit is not None:
        tasks = tasks[:args.limit]
    tasks = [{**task, "key": expression_key(task)} for task in tasks]
    if not tasks:
        raise ValueError("No expressions selected")
    if len({task["key"] for task in tasks}) != len(tasks):
        raise ValueError("Metadata contains duplicate expression identities")
    fields = (
        "dataset_root", "meta_json", "model", "base_url", "stage2_model", "stage2_base_url",
        "sample_count", "max_turn", "empty_answer_confirm_turns", "coarse_samples", "medium_samples",
        "fine_samples", "reflection", "reflection_max_rounds", "reflection_max_turn",
        "reflection_coarse_samples", "reflection_medium_samples", "reflection_fine_samples",
        "sam3_official_root", "checkpoint", "confidence_threshold", "stage1_only", "extra_body_json",
    )
    return {
        "schema_version": 1, "dataset": args.dataset,
        "config": {name: getattr(args, name) for name in fields}, "tasks": tasks,
    }


def print_result(summary) -> None:
    keys = (
        "dataset", "selected_expressions", "successful_expressions", "measurement_complete",
        "mean_input_tokens", "mean_output_tokens", "mean_total_tokens",
        "measured_successful_expression_averages",
    )
    print(json.dumps({key: summary[key] for key in keys}, ensure_ascii=False, indent=2))


def main(argv=None) -> int:
    args = parse_args(argv)
    output_dir = repo_path(args.output_dir or f"outputs/tokens/{args.dataset.replace('-', '_')}")
    if args.aggregate_only:
        existing = json.loads((output_dir / "manifest.json").read_text(encoding="utf-8"))
        if existing["dataset"] != args.dataset:
            raise ValueError("Output directory belongs to another dataset")
        print_result(aggregate(output_dir))
        return 0
    manifest = prepare_manifest(args)
    if args.dry_run:
        print(json.dumps({
            "dataset": args.dataset, "output_dir": str(output_dir),
            "selected_expressions": len(manifest["tasks"]), "config": manifest["config"], "api_calls": 0,
        }, ensure_ascii=False, indent=2))
        return 0
    args.stage1_key = args.api_key or next((os.environ[k] for k in (
        "ARK_API_KEY", "OPENAI_API_KEY", "DASHSCOPE_API_KEY", "SAM3_AGENT_API_KEY"
    ) if os.environ.get(k)), None)
    args.stage2_key = args.stage2_api_key or args.api_key or os.environ.get("SAM3_AGENT_API_KEY") or args.stage1_key
    if not args.stage1_key:
        raise ValueError("Set ARK_API_KEY (or pass --api-key) before inference")
    if not Path(args.dataset_root).exists():
        raise FileNotFoundError(f"Dataset root is unavailable; pass --dataset-root: {args.dataset_root}")
    args.extra_body = json.loads(args.extra_body_json) if args.extra_body_json else None
    if args.extra_body is not None and not isinstance(args.extra_body, dict):
        raise ValueError("--extra-body-json must be a JSON object")
    manifest_path = output_dir / "manifest.json"
    if manifest_path.exists():
        if not args.resume:
            raise ValueError("Measurement exists; use --resume with the same selection/config, or another --output-dir")
        if json.loads(manifest_path.read_text(encoding="utf-8")) != manifest:
            raise ValueError("Resume selection/config differs from manifest; repeat the original arguments")
    else:
        if args.resume:
            raise FileNotFoundError("No measurement manifest to resume")
        if any((output_dir / name).exists() for name in ("calls.jsonl", "expressions.jsonl")):
            raise ValueError("Usage files exist without a manifest; choose another --output-dir")
        write_json(manifest_path, manifest)
    statuses = {}
    for event in read_jsonl(output_dir / "expressions.jsonl"):
        statuses[event["expression_key"]] = event.get("status", "incomplete")
    recorder = UsageRecorder(output_dir)
    runner = PipelineRunner(args, output_dir, recorder)
    try:
        with capture_openai_usage(recorder):
            for index, task in enumerate(manifest["tasks"], 1):
                if statuses.get(task["key"]) == "success":
                    print(f"[{index}/{len(manifest['tasks'])}] resume: {task['video_id']}/{task['expression_id']}")
                    continue
                attempt_id = uuid.uuid4().hex
                metadata = {
                    "dataset": args.dataset, "expression_key": task["key"],
                    "video_id": task["video_id"], "expression_id": task["expression_id"], "attempt_id": attempt_id,
                }
                append_jsonl(output_dir / "expressions.jsonl", {**metadata, "event": "start", "timestamp": now()})
                work = output_dir / "pipeline" / task["key"] / attempt_id
                work.mkdir(parents=True, exist_ok=True)
                status, error_type = "success", None
                print(f"[{index}/{len(manifest['tasks'])}] measure: {task['video_id']}/{task['expression_id']}")
                try:
                    with recorder.context(**metadata), (work / "pipeline.log").open("w", encoding="utf-8") as log:
                        with contextlib.redirect_stdout(log), contextlib.redirect_stderr(log):
                            runner.run_expression(task, attempt_id)
                except Exception as exc:
                    status, error_type = "error", type(exc).__name__
                    print(f"  error: {exc}")
                append_jsonl(output_dir / "expressions.jsonl", {
                    **metadata, "event": "finish", "timestamp": now(), "status": status, "error_type": error_type,
                })
                if index % args.report_every == 0:
                    aggregate(output_dir)
                if recorder.missing_usage:
                    print("API usage is missing; stopped further inference. See calls.jsonl.")
                    break
                if status == "error" and not args.keep_going:
                    break
    finally:
        summary = aggregate(output_dir)
        print_result(summary)
        print(f"Results: {output_dir}")
    return 0 if summary["measurement_complete"] else 1


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except (ValueError, FileNotFoundError, RuntimeError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        raise SystemExit(1)
