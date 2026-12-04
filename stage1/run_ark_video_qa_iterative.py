#!/usr/bin/env python3
"""Run iterative Ark video QA on dataset video frames."""

from __future__ import annotations

import argparse
import json
import logging
import os
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from datasets import frame_to_data_url, get_dataset_config, get_video_dir, list_frames

DEFAULT_BASE_URL = "https://ark.cn-beijing.volces.com/api/coding/v3"
DEFAULT_MODEL = "doubao-seed-2.1-pro"
#DEFAULT_BASE_URL = "https://maas-coding-api.cn-huabei-1.xf-yun.com/v2"
#DEFAULT_MODEL = "astron-code-latest"
#DEFAULT_BASE_URL = "https://ws-k3qw813gpet4u3c6.cn-beijing.maas.aliyuncs.com/compatible-mode/v1"
#DEFAULT_MODEL = "qwen3-vl-8b-instruct"
AUTO_DOWNSAMPLE_THRESHOLD = 70
AUTO_DOWNSAMPLE_STRIDE = 2

JSON_OUTPUT_INSTRUCTION = """
## Output Format
You must output ONLY a JSON array. No extra explanations, titles, comments, or Markdown code blocks are allowed.
Each element in the array must be a JSON object with the following structure:
{
    "object_name": "A unique name used to identify the entity",
    "best_frame": 3,
    "discriminative_description": "A unique, discriminative description of the subject based on the global context of this frame"
}
Additional Requirements:
1. `best_frame` MUST be the zero-based Frame Slot shown immediately before the selected image in the current observation. It is NOT the video's global frame index, a timestamp, or a source filename number.
2. If there are different entities that simultaneously satisfy the target event, the `object_name` must explicitly distinguish between them, and mentioning other subjects in the description is strictly prohibited.
3. If no entity directly related to the target event exists in the video, output an empty array `[]`.
4. The output must be valid JSON that can be directly parsed by `json.loads`. 
"""

SINGLE_TARGET_OUTPUT_INSTRUCTION = """
## Mandatory Single-Target Constraint
This dataset contains exactly one target physical object for each referring expression.
Return exactly one object: the single physical object that best matches all essential conditions of the text query across the entire video.
If several objects appear plausible, compare them and retain only the strongest overall match. Never output multiple candidate records or an empty array.
"""

EVENT_PROMPT_TEMPLATE = """# Role
You are a top-tier video content analysis and visual grounding expert. Your task is to precisely deconstruct specific events within videos, extract all relevant objects, and provide unique, discriminative descriptions both temporally and spatially.

# Inputs
- Target Event: {target_event}

## Task Instructions
Please watch the video carefully and strictly revolve around the "Target Event" to perform the following steps:
1. Identify all distinct object instances: Carefully analyze the target event to identify the core subject (head noun) that the phrase actually refers to.
   CRITICAL IMPORTANCE: Instance-level differentiation must be performed! You must extract only the core subject; extracting reference objects or modifiers is strictly prohibited! If objects that simultaneously fit the target event but are not the same core subject appear in the video, you must treat them as two independent objects and extract them separately. If an object does not match the modifiers, it is considered an irrelevant object and should not be extracted.
   Conversely, if the exact same physical entity appears multiple times across different time segments, please treat it as a single object.
2. Select the best time frame: For each distinct physical entity identified, evaluate all the times it appears in the video. Select only the single frame where this entity's features are the most distinct, unobstructed, and easiest to recognize (must be an integer frame).
3. Compose a discriminative description: Based on the full panoramic view of this selected frame, generate a unique and discriminative description for the entity. The description must include explicit visual attributes (color, shape, material, clothing) and relative spatial positioning (top-left corner, next to XX) to ensure that the object can be uniquely locked down in this frame based on this sentence alone, without any ambiguity.

## Strict Constraints
1. Uniqueness and Instance Differentiation: Output exactly one record for each distinct physical entity. Duplicate extraction for the same entity is strictly prohibited. If they are different entities, they must be output separately.
2. Naming Conventions: For different entities of the same category, please clearly differentiate them in the object_name.
3. Completeness: You must exhaustively cover all independent objects directly related to the event, with no omissions.
4. Time Format: `best_frame` must be one zero-based Frame Slot integer from the current observation (e.g., 3, not "3fps" or "2-4").
5. Description Requirements: The discriminative description must be based on the global view of the "selected frame". Avoid generic vocabulary.
"""

SYSTEM_PROMPT_ITERATIVE = """
You are a video understanding assistant capable of multi-round iterative reasoning.
Please strictly output in one of the following two formats:
1. Continue Observation:
<think>Your reasoning</think>
<grounding>{"temporal_segment": [t0, t1], "sampling_strategy": "coarse|medium|fine"}</grounding>

2. Give Final Answer:
<think>Your reasoning (if providing an empty array, briefly explain the lack of evidence)</think>
<answer>Strict JSON array answer</answer>

Requirements：
1. If you are outputting the final answer, you must place the JSON array exclusively inside the <answer>...</answer> tags. Directly outputting a raw JSON array is strictly prohibited.
2. 'temporal_segment' must use zero-based global video frame indices and must be defined by integer boundaries. `best_frame` in the final answer must use a Frame Slot from the most recent observation.
3. Output the '<answer>' as soon as the evidence is sufficient.
4. When outputting ‘<answer>’, the content must strictly satisfy the JSON output format provided by the user.

Constraints：
1. Camera Movement Awareness: Identify whether camera movements such as tracking, panning, tilting, or zooming are present (e.g., the camera is continuously tracking a moving foreground main target). If camera movement exists, all background/edge objects in the frame will produce relative visual displacement. When determining the true motion status of a candidate target (e.g., "static/parked", "driving", "standing"), you must strictly use the ground, fixed buildings, or the overall background environment as the frame of reference. Never misjudge an object as moving simply because "the object's pixel coordinates are changing in the frame"!
2. "Semantic Tolerant Matching" Principle: Text queries may not be precise; matching of category synonyms and visual neighbors is allowed.
3. Feature Alignment: When "color + relative motion/direction + scene location" are consistent, inconsistencies in fine-grained object classification can still be judged as a match.
4. Vehicle Synonym Inter-recognition: The following two-wheeled vehicle synonyms can be recognized interchangeably: bicycle / bike / cycle / scooter / electric scooter / motorcycle.
5. Prioritize Matching: As long as the primary visual evidence supports the "same referenced subject", you should prioritize returning the candidate rather than '[]'.
6. Action Synonym Inter-recognition: Action synonyms can be recognized interchangeably: driving left ≈ moving left, head lowered ≈ body facing downwards, pushing forward ≈ leading/walking forward.
7. Negative Definition: A negative match should only be determined when "core attributes are in obvious conflict" (e.g., completely different colors, opposite motion directions, or entirely unrelated subject types).

Empty Answer Rules：
1.  If you are uncertain about the existence of the target corresponding to the text query, and you tend to output '[]' in any given round, you must first provide at least one <grounding> round for disprovative double-checking, covering a different time segment from your current observation.
2.  If a semantic-tolerant matching candidate appears after double-checking, you should output a non-empty answer; you are allowed to output '[]' only if no evidence is found after double-checking.
"""

TOOL_CALL_OBSERVATION_PROMPT = (
    "After Action {action_turn}, here is refined observation {observation_turn} from [{start_time}, {end_time}] frames. "
    "Continue reasoning. If more evidence is needed, output <grounding>...</grounding>; "
    "otherwise output <answer>...</answer>."
)

FORCE_FINAL_ANSWER_PROMPT = (
    "You reached max turns. You MUST output final answer now. "
    "Return <answer>strict JSON array</answer> based on all observations."
)

EMPTY_ANSWER_CHALLENGE_PROMPT = """
You are a top-tier video content analysis and visual grounding expert. Previously, you were unable to find the target corresponding to the text query, and you are now performing a "disprovative search."

Please strictly follow the steps below:
1. First, provide at least 2 potential reasons for the missed detection within the <think> tags (e.g., target is too small, located at the edges, occluded, motion blurred, blended into the background, appears only in a few frames at the very beginning or end of the video, or relative motion between targets led to a misjudgment of the motion status).
2. For each potential reason, provide at least one corresponding <grounding> to search for the target. These intervals should cover different time segments.
3. During the inspection process of any reason, if the target is found, immediately output the <answer>, and the content must strictly satisfy the JSON output format provided by the user.
4. If any candidate frame already meets the query criteria and the action status matches, you must output a non-empty answer and are not allowed to output [].
5. If the target cannot be found in the end, briefly summarize the time segments you have checked within the final <think> tags and explain why they are sufficient to support this conclusion.

Requirements:
1. You do not have to complete all checks; output the <answer> immediately once the target is found.
2. You are allowed to output [] only when all disprovative checks fail to find the target.
"""
EDGE_AWARE_HINT = (
    "Edge-aware hint： "
    "The target may be very small and located at the edges or in the background; do not only focus on the foreground subject."
    "If you are uncertain, please use a <grounding> request first to perform a detailed local check instead of directly outputting an empty result."
)


@dataclass
class RequestBundle:
    video_id: str
    prompt_text: str
    payload: dict[str, Any]
    selected_frames: list[tuple[int, Path]]
    selection_strategy: str
    total_frames: int


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run iterative Ark video QA.")
    parser.add_argument("--video-id", required=True, help="Video id under dataset/JPEGImages")
    prompt_group = parser.add_mutually_exclusive_group(required=True)
    prompt_group.add_argument("--question", help="Direct prompt text")
    prompt_group.add_argument("--target-event", help="Target event for template prompt")
    parser.add_argument("--dataset", default="mevis", help="Dataset key, e.g. mevis, revos, reasonvos")
    parser.add_argument("--dataset-root", default=None, help="Override dataset root path")
    parser.add_argument("--response-format", choices=("json", "text"), default="json")
    parser.add_argument("--model", default=DEFAULT_MODEL)
    parser.add_argument("--base-url", default=DEFAULT_BASE_URL)
    parser.add_argument("--sample-count", type=int, help="Uniform sample count for initial observation")
    parser.add_argument("--max-turn", type=int, default=3)
    parser.add_argument("--empty-answer-confirm-turns", type=int, default=1, help="How many challenge rounds before accepting empty answer")
    parser.add_argument("--coarse-samples", type=int, default=8)
    parser.add_argument("--medium-samples", type=int, default=12)
    parser.add_argument("--fine-samples", type=int, default=20)
    parser.add_argument("--save-payload")
    parser.add_argument("--save-response")
    parser.add_argument("--dry-run", action="store_true")
    return parser.parse_args()


def build_prompt_text(*, question: str | None = None, target_event: str | None = None, response_format: str = "json", dataset: str | None = None) -> str:
    if question:
        prompt_text = question
    elif target_event:
        prompt_text = EVENT_PROMPT_TEMPLATE.format(target_event=target_event)
    else:
        raise ValueError("Either question or target_event is required")

    # Add edge-aware hint before JSON contract to discourage first-turn empty answers.
    prompt_text = f"{prompt_text}{EDGE_AWARE_HINT}"

    if response_format == "json":
        prompt_text = f"{prompt_text}\n\n{JSON_OUTPUT_INSTRUCTION}"
        if dataset is not None and dataset.strip().lower() in {"a2d", "jhmdb"}:
            prompt_text = f"{prompt_text}\n\n{SINGLE_TARGET_OUTPUT_INSTRUCTION}"
    return prompt_text


def select_frames(frames: list[Path], *, uniform_sample_count: int | None = None) -> tuple[list[tuple[int, Path]], str]:
    if uniform_sample_count is not None:
        if uniform_sample_count <= 0:
            raise ValueError("uniform_sample_count must be positive")
        if uniform_sample_count >= len(frames):
            return list(enumerate(frames)), f"uniform_{len(frames)}_of_{len(frames)}(all_frames)"
        if uniform_sample_count == 1:
            indices = [0]
        else:
            last = len(frames) - 1
            indices = sorted({int(round(i * last / (uniform_sample_count - 1))) for i in range(uniform_sample_count)})
            while len(indices) < uniform_sample_count:
                for idx in range(len(frames)):
                    if idx not in indices:
                        indices.append(idx)
                        if len(indices) == uniform_sample_count:
                            break
                indices.sort()
        return [(idx, frames[idx]) for idx in indices], f"uniform_{uniform_sample_count}_of_{len(frames)}"

    if len(frames) > AUTO_DOWNSAMPLE_THRESHOLD:
        selected = [(idx, frames[idx]) for idx in range(0, len(frames), AUTO_DOWNSAMPLE_STRIDE)]
        return selected, f"every_{AUTO_DOWNSAMPLE_STRIDE}_frames (total>{AUTO_DOWNSAMPLE_THRESHOLD})"
    return list(enumerate(frames)), "all_frames"


def sample_frames_in_segment(
    frames: list[Path],
    *,
    start_sec: int,
    end_sec: int,
    sample_count: int,
) -> list[tuple[int, Path]]:
    if sample_count <= 0:
        raise ValueError("sample_count must be positive")
    if not frames:
        return []

    start_sec = max(0, min(start_sec, len(frames) - 1))
    end_sec = max(0, min(end_sec, len(frames) - 1))
    if end_sec < start_sec:
        start_sec, end_sec = end_sec, start_sec

    indices = list(range(start_sec, end_sec + 1))
    if not indices:
        return []
    if sample_count >= len(indices):
        return [(i, frames[i]) for i in indices]
    if sample_count == 1:
        chosen = [indices[0]]
    else:
        last = len(indices) - 1
        chosen = sorted({indices[int(round(k * last / (sample_count - 1)))] for k in range(sample_count)})
        while len(chosen) < sample_count:
            for idx in indices:
                if idx not in chosen:
                    chosen.append(idx)
                    if len(chosen) == sample_count:
                        break
            chosen.sort()
    return [(i, frames[i]) for i in chosen]


def build_content(prompt_text: str, selected_frames: list[tuple[int, Path]]) -> list[dict[str, Any]]:
    content: list[dict[str, Any]] = [{"type": "text", "text": prompt_text}]
    for slot, (frame_idx, frame_path) in enumerate(selected_frames):
        content.append({"type": "text", "text": (
            f"[Frame Slot {slot} | global video index {frame_idx} (zero-based) "
            f"| source file {frame_path.name}]"
        )})
        content.append({"type": "image_url", "image_url": {"url": frame_to_data_url(frame_path, frame_idx)}})
    if selected_frames:
        max_slot = len(selected_frames) - 1
        content.append({"type": "text", "text": (
            "[FINAL best_frame REQUIREMENT]\n"
            f"Return best_frame as a Frame Slot integer from 0 to {max_slot} in this observation. "
            "Never return a global video frame index, timestamp, or source filename number."
        )})
    return content


def prepare_request(*, video_id: str, dataset: str, dataset_root: str | Path, prompt_text: str, model: str = DEFAULT_MODEL, uniform_sample_count: int | None = None) -> RequestBundle:
    dataset_root = Path(dataset_root)
    video_dir = get_video_dir(dataset, dataset_root, video_id)
    if not video_dir.exists():
        raise FileNotFoundError(f"Video id {video_id!r} not found under {video_dir}")

    frames = list_frames(video_dir)
    selected_frames, strategy = select_frames(frames, uniform_sample_count=uniform_sample_count)
    payload = {
        "model": model,
        "messages": [
            {"role": "system", "content": SYSTEM_PROMPT_ITERATIVE},
            {"role": "user", "content": build_content(prompt_text, selected_frames)},
        ],
    }
    return RequestBundle(
        video_id=video_id,
        prompt_text=prompt_text,
        payload=payload,
        selected_frames=selected_frames,
        selection_strategy=strategy,
        total_frames=len(frames),
    )


def extract_answer(response: Any) -> str:
    choice = response.choices[0]
    message = choice.message
    content = getattr(message, "content", "")
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        texts = []
        for item in content:
            text = getattr(item, "text", None)
            if text:
                texts.append(text)
            elif isinstance(item, dict) and item.get("text"):
                texts.append(item["text"])
        return "\n".join(texts)
    return str(content)


def extract_json_block(text: str) -> Any:
    text = text.strip()
    if not text:
        raise ValueError("Empty response")
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        pass

    for marker in ("```json", "```JSON", "```"):
        if marker in text:
            start = text.find(marker)
            body = text[start + len(marker) :]
            end = body.find("```")
            if end != -1:
                candidate = body[:end].strip()
                if candidate:
                    return json.loads(candidate)

    a0, a1 = text.find("["), text.rfind("]")
    if a0 != -1 and a1 != -1 and a1 > a0:
        return json.loads(text[a0 : a1 + 1])

    o0, o1 = text.find("{"), text.rfind("}")
    if o0 != -1 and o1 != -1 and o1 > o0:
        return json.loads(text[o0 : o1 + 1])

    raise ValueError("No JSON object/array found in response")


def _coerce_best_frame(record: dict[str, Any]) -> int:
    if "best_frame" in record:
        value = record["best_frame"]
    elif "best_frame_time" in record:
        value = record["best_frame_time"]
    else:
        raise ValueError("Missing best_frame field")
    if isinstance(value, bool):
        raise ValueError("best_frame cannot be bool")
    if isinstance(value, float) and not value.is_integer():
        raise ValueError("best_frame must be an integer Frame Slot")
    return int(value)


def normalize_result_records(
    answer_text: str,
    selected_frames: list[tuple[int, Path]],
    all_frames: list[Path] | None = None,
) -> list[dict[str, Any]]:
    parsed = extract_json_block(answer_text)
    if isinstance(parsed, dict):
        if "results" in parsed and isinstance(parsed["results"], list):
            parsed = parsed["results"]
        else:
            raise ValueError("Expected a JSON array or an object with a results array")
    if not isinstance(parsed, list):
        raise ValueError("Expected a JSON array")

    normalized: list[dict[str, Any]] = []
    for item in parsed:
        if not isinstance(item, dict):
            raise ValueError("Each JSON item must be an object")
        record = dict(item)
        best_frame = _coerce_best_frame(record)

        # Match MeViSv2: model output is a local Frame Slot, then serialize
        # the resolved zero-based video index for the downstream stages.
        # all_frames remains an accepted argument for existing callers.
        if 0 <= best_frame < len(selected_frames):
            actual_frame_index, actual_frame_path = selected_frames[best_frame]
            # Convert local sampled index to global frame index for downstream compatibility.
            record["best_frame"] = actual_frame_index
            record["best_frame_is_global"] = False
            record["best_frame_local_index"] = best_frame
        else:
            raise ValueError(
                f"best_frame {best_frame} is not a valid Frame Slot; expected an integer in "
                f"[0, {len(selected_frames) - 1}] for the final observation"
            )

        # MP4 datasets use a repeated video-path marker during sampling. Keep
        # the selected physical frame number even for single-run/reflection QA.
        record["actual_frame_filename"] = (
            f"{actual_frame_index + 1:05d}.jpg"
            if actual_frame_path.suffix.lower() == ".mp4"
            else actual_frame_path.name
        )
        record["actual_frame_index"] = actual_frame_index
        normalized.append(record)
    return normalized


def build_result_payload(*, video_id: str, prompt_label: str, prompt_value: str, bundle: RequestBundle, results: list[dict[str, Any]] | None = None, raw_response_text: str | None = None) -> dict[str, Any]:
    payload: dict[str, Any] = {
        "video_id": video_id,
        prompt_label: prompt_value,
        "selection_strategy": bundle.selection_strategy,
        "total_frames": bundle.total_frames,
        "selected_images": len(bundle.selected_frames),
    }
    if results is not None:
        payload["results"] = results
    if raw_response_text is not None:
        payload["raw_response_text"] = raw_response_text
    return payload


def save_json(data: Any, path: str | Path) -> None:
    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(data, ensure_ascii=False, indent=2))


def call_api(payload: dict[str, Any], base_url: str):
    try:
        from openai import OpenAI
    except ImportError as exc:
        raise RuntimeError("openai package is required for non-dry-run mode") from exc

    api_key = os.environ.get("ARK_API_KEY") or os.environ.get("OPENAI_API_KEY") or os.environ.get("DASHSCOPE_API_KEY")
    if not api_key:
        raise RuntimeError("Set ARK_API_KEY, OPENAI_API_KEY, or DASHSCOPE_API_KEY before calling API")

    client = OpenAI(base_url=base_url, api_key=api_key)
    return client.chat.completions.create(**payload)


def extract_grounding_info(response_text: str) -> tuple[int, int, str]:
    pattern = re.compile(r"<grounding>(.*?)</grounding>", re.DOTALL)
    matches = pattern.findall(response_text)
    if not matches:
        raise ValueError("No grounding content found")
    grounding_content = matches[-1].strip()
    start_idx = grounding_content.find("{")
    end_idx = grounding_content.rfind("}")
    if start_idx == -1 or end_idx == -1 or end_idx <= start_idx:
        raise ValueError(f"Invalid grounding content: {grounding_content}")
    payload = grounding_content[start_idx : end_idx + 1]
    try:
        data = json.loads(payload)
    except json.JSONDecodeError:
        data = json.loads(payload.replace("'", '"'))

    if "temporal_segment" not in data or "sampling_strategy" not in data:
        raise ValueError(f"Missing required fields in grounding: {data}")

    seg = data["temporal_segment"]
    if not isinstance(seg, (list, tuple)) or len(seg) != 2:
        raise ValueError(f"Invalid temporal_segment: {seg}")

    start_sec = int(float(seg[0]))
    end_sec = int(float(seg[1]))
    strategy = str(data["sampling_strategy"]).strip().lower()
    if strategy not in {"coarse", "medium", "fine"}:
        strategy = "medium"
    return start_sec, end_sec, strategy


def extract_answer_tag_content(response_text: str) -> str | None:
    m = re.search(r"<answer>(.*?)</answer>", response_text, flags=re.DOTALL)
    if not m:
        return None
    return m.group(1).strip()


def get_strategy_sample_count(strategy: str, coarse: int, medium: int, fine: int) -> int:
    if strategy == "coarse":
        return coarse
    if strategy == "fine":
        return fine
    return medium


def iterative_inference(*, bundle: RequestBundle, frames: list[Path], base_url: str, max_turn: int, empty_answer_confirm_turns: int, coarse_samples: int, medium_samples: int, fine_samples: int, on_response=None) -> tuple[str, list[tuple[int, Path]], str]:
    messages = list(bundle.payload["messages"])
    latest_selected_frames = bundle.selected_frames
    selection_strategy = bundle.selection_strategy

    inspected_segments: list[tuple[int, int]] = []

    # New semantics:
    # - max_turn only counts turns before entering empty-answer contradiction flow.
    # - after triggering one contradiction challenge, accept the next <answer> and force-finish.
    empty_flow_started = False
    max_total_turn_guard = max_turn + 8
    turn = 0

    print("=" * 80)
    print("[IterativeQA] Start iterative inference")
    print(f"[IterativeQA] max_turn={max_turn}, empty_answer_confirm_turns={empty_answer_confirm_turns}, initial_selected_frames={len(latest_selected_frames)}, initial_strategy={selection_strategy}")

    while turn < max_total_turn_guard:
        turn += 1
        print(f"[IterativeQA][Turn {turn}] Calling MLLM with message_count={len(messages)}")
        payload = {"model": bundle.payload["model"], "messages": messages}
        response = call_api(payload, base_url)
        if on_response is not None:
            on_response(response)
        raw = extract_answer(response)
        print(f"[IterativeQA][Turn {turn}] MLLM raw output:\n{raw}")

        ans = extract_answer_tag_content(raw)
        if ans is not None:
            ans_stripped = ans.strip()
            first_turn_empty_answer = (turn == 1 and (ans_stripped == "" or ans_stripped == "[]"))

            if ans_stripped == "[]":
                if not empty_flow_started:
                    empty_flow_started = True
                    if first_turn_empty_answer:
                        print(f"[IterativeQA][Turn {turn}] First-turn empty <answer>, entering empty-answer challenge flow.")
                    else:
                        print(f"[IterativeQA][Turn {turn}] Empty <answer> detected, entering empty-answer challenge flow.")
                    messages.append({"role": "assistant", "content": raw})
                    messages.append({"role": "user", "content": EMPTY_ANSWER_CHALLENGE_PROMPT})
                    continue

                print(f"[IterativeQA][Turn {turn}] Empty-flow final <answer> received, force finish.")
                print(f"[IterativeQA] Total turns used: {turn}")
                print("=" * 80)
                return ans, latest_selected_frames, selection_strategy

            print(f"[IterativeQA][Turn {turn}] Detected non-empty <answer>, stopping iteration.")
            print(f"[IterativeQA] Total turns used: {turn}")
            print("=" * 80)
            return ans, latest_selected_frames, selection_strategy

        try:
            start_sec, end_sec, strategy = extract_grounding_info(raw)
            print(f"[IterativeQA][Turn {turn}] Parsed grounding: segment=[{start_sec}, {end_sec}], strategy={strategy}")
        except Exception as exc:
            logging.warning("grounding parse failed at turn %s: %s", turn, exc)
            print(f"[IterativeQA][Turn {turn}] Grounding parse failed: {exc}")
            if (not empty_flow_started) and turn >= max_turn:
                print(f"[IterativeQA][Turn {turn}] Reached max_turn with parse failure, forcing final answer.")
                messages.append({"role": "assistant", "content": raw})
                messages.append({"role": "user", "content": FORCE_FINAL_ANSWER_PROMPT})
                final_resp = call_api({"model": bundle.payload["model"], "messages": messages}, base_url)
                if on_response is not None:
                    on_response(final_resp)
                final_raw = extract_answer(final_resp)
                print(f"[IterativeQA][Turn {turn}] Forced-final MLLM raw output:\n{final_raw}")
                final_ans = extract_answer_tag_content(final_raw)
                print(f"[IterativeQA] Total turns used: {turn}")
                print("=" * 80)
                return (final_ans if final_ans is not None else final_raw), latest_selected_frames, selection_strategy
            messages.append({"role": "assistant", "content": raw})
            messages.append({"role": "user", "content": "Grounding parse failed, please output valid <grounding> or <answer>."})
            continue

        inspected_segments.append((start_sec, end_sec))

        sample_count = get_strategy_sample_count(strategy, coarse_samples, medium_samples, fine_samples)
        latest_selected_frames = sample_frames_in_segment(frames, start_sec=start_sec, end_sec=end_sec, sample_count=sample_count)
        if not latest_selected_frames:
            raise ValueError(
                f"No frames sampled for temporal_segment [{start_sec}, {end_sec}] in video with {len(frames)} frames"
            )
        selection_strategy = f"iterative_{strategy}_{len(latest_selected_frames)}_in_{start_sec}_{end_sec}"
        print(f"[IterativeQA][Turn {turn}] Sampled {len(latest_selected_frames)} frames with sample_count={sample_count}, new_strategy={selection_strategy}")

        observe_text = TOOL_CALL_OBSERVATION_PROMPT.format(
            action_turn=turn,
            observation_turn=turn,
            start_time=start_sec,
            end_time=end_sec,
        )
        obs_content = build_content(observe_text, latest_selected_frames)

        messages.append({"role": "assistant", "content": raw})
        if (not empty_flow_started) and turn >= max_turn:
            print(f"[IterativeQA][Turn {turn}] Reached max_turn, next prompt will force final answer.")
            # The returned slot mapping must describe images actually sent to
            # the model, including the last refined observation at max_turn.
            obs_content.append({"type": "text", "text": FORCE_FINAL_ANSWER_PROMPT})
            messages.append({"role": "user", "content": obs_content})
        else:
            messages.append({"role": "user", "content": obs_content})

    print("[IterativeQA] Loop exited without final answer tag, doing one fallback call.")
    payload = {"model": bundle.payload["model"], "messages": messages}
    response = call_api(payload, base_url)
    if on_response is not None:
        on_response(response)
    raw = extract_answer(response)
    print(f"[IterativeQA] Fallback MLLM raw output:\n{raw}")
    ans = extract_answer_tag_content(raw)
    print(f"[IterativeQA] Total turns used: {max_turn}")
    print("=" * 80)
    return (ans if ans is not None else raw), latest_selected_frames, selection_strategy


def main() -> int:
    args = parse_args()
    prompt_label = "question" if args.question else "target_event"
    prompt_value = args.question if args.question else args.target_event
    prompt_text = build_prompt_text(question=args.question, target_event=args.target_event, response_format=args.response_format, dataset=args.dataset)

    cfg = get_dataset_config(args.dataset)
    dataset_root = Path(args.dataset_root) if args.dataset_root else Path(cfg.dataset_root)

    bundle = prepare_request(
        video_id=args.video_id,
        dataset=args.dataset,
        dataset_root=dataset_root,
        prompt_text=prompt_text,
        model=args.model,
        uniform_sample_count=args.sample_count,
    )

    video_dir = get_video_dir(args.dataset, dataset_root, args.video_id)
    frames = list_frames(video_dir)

    if args.save_payload:
        save_json(bundle.payload, args.save_payload)

    if args.dry_run:
        print(json.dumps({
            "video_id": args.video_id,
            prompt_label: prompt_value,
            "selection_strategy": bundle.selection_strategy,
            "total_frames": bundle.total_frames,
            "selected_images": len(bundle.selected_frames),
        }, ensure_ascii=False, indent=2))
        return 0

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
        results = normalize_result_records(
            answer_text,
            final_bundle.selected_frames,
            all_frames=frames,
        )
        result_payload = build_result_payload(
            video_id=args.video_id,
            prompt_label=prompt_label,
            prompt_value=prompt_value,
            bundle=final_bundle,
            results=results,
            raw_response_text=answer_text,
        )
    else:
        result_payload = build_result_payload(
            video_id=args.video_id,
            prompt_label=prompt_label,
            prompt_value=prompt_value,
            bundle=final_bundle,
            raw_response_text=answer_text,
        )

    if args.save_response:
        save_json(result_payload, args.save_response)
        print(f"saved response to {args.save_response}")
    else:
        print(json.dumps(result_payload, ensure_ascii=False, indent=2))

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
