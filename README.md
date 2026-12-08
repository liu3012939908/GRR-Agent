<div align="center">

<h1>GRR-Agent</h1>
<h2>Ground, Reflect, and Rectify: A Zero-Shot Agent for Multi-Object Video Segmentation</h2>

<p>Jingxiu Liu &nbsp; Jiaqing Fan<sup>*</sup> &nbsp; Pengpeng Zhao &nbsp; Fanzhang Li</p>
<p>School of Computer Science &amp; Technology, Soochow University, Suzhou, China</p>
<p><sup>*</sup>Corresponding author</p>

<p>
  <a href="https://github.com/liu3012939908/GRR-Agent">Code</a> &nbsp;|&nbsp;
  <a href="#framework">Framework</a> &nbsp;|&nbsp;
  <a href="#results">Results</a> &nbsp;|&nbsp;
  <a href="#installation">Installation</a> &nbsp;|&nbsp;
  <a href="#inference">Inference</a>
</p>

</div>

**GRR-Agent is a training-free framework for referring and reasoning video object segmentation.** Given a video and a natural-language query, it identifies individual targets, selects informative frames, corrects grounding and segmentation failures, and propagates the verified masks throughout the video. It targets difficult multi-object interactions and long videos in which relevant actions occupy only short temporal intervals.

## Highlights

- **Instance-aware grounding.** Decompose a complex query into separate target instances, each with a salient frame and a discriminative description.
- **Two complementary reflection loops.** Revisit premature empty answers through active counterfactual reflection, and repair failed segmentation through reactive diagnostic reflection.
- **Execution-guided rectification.** Use mask overlap to remove duplicate targets, compare the retained instance count with a global count estimate, and recover missing objects before tracking.
- **Zero-shot inference on nine benchmarks.** Apply pretrained multimodal language and segmentation models without task-specific fine-tuning.

## Framework

![Overview of GRR-Agent: instance-aware grounding, dual-loop reflection, execution-guided rectification, and mask propagation](assets/framework.png)

The framework consists of three stages:

1. **Ground: Instance-Aware Chain-of-Grounding (ICoG).** Start with a sparse video observation and progressively inspect selected temporal intervals at coarse, medium, or fine sampling densities. Resolve the query into instance records containing an object identity, a selected frame, and an instance-specific description.
2. **Reflect: Dual-Loop Cognitive Reflection (DLCR).** Active Counterfactual Reflection (ACR) challenges empty grounding answers and searches for overlooked evidence. Reactive Diagnostic Reflection (RDR) uses downstream segmentation failures to diagnose the selected frame and request a clearer alternative. SAM 3 Agent segments each target independently.
3. **Rectify: Execution-Guided Self-Rectification (EGSR).** Detect excessive overlap between same-frame seed masks, prune duplicate instances, and compare the remaining micro-cardinality with a global macro-cardinality estimate. Re-ground missing targets, segment them, and propagate the verified seed masks bidirectionally. Merge the propagated masks for each expression.

The implementation follows this organization in [stage1](stage1), [stage2](stage2), and [stage3](stage3).

## Results

The following results are reported in the manuscript with **Doubao-Seed-2.0-Pro + SAM 3**. All values are percentages; higher is better. These are paper results, rather than measurements produced by the repository's regression tests.

### Referring, reasoning, and long-video segmentation

| Benchmark | J&F | J | F |
| --- | ---: | ---: | ---: |
| MeViS | **74.2** | 71.0 | 77.4 |
| MeViS Val<sup>u</sup> | **75.8** | 71.9 | 79.7 |
| Ref-YouTube-VOS | **78.2** | 76.4 | 80.0 |
| Ref-DAVIS17 | **78.2** | 75.0 | 81.4 |
| ReasonVOS | **77.1** | 73.7 | 80.5 |
| ReVOS, overall | **74.6** | 71.9 | 77.3 |
| Long-RVOS, overall | **74.0** | - | - |

On Long-RVOS, GRR-Agent additionally achieves **84.5 tIoU** and **65.9 vIoU**. On ReVOS, referring and reasoning J&F are **77.5** and **71.8**, respectively, with a robustness score of **31.3**.

### Actor-action segmentation

| Benchmark | mAP | oIoU | mIoU |
| --- | ---: | ---: | ---: |
| A2D-Sentences | 54.5 | **81.9** | **74.1** |
| JHMDB-Sentences | 44.9 | **74.0** | **73.1** |

Component ablations improve J&F from **69.9 to 75.8** on MeViS Val<sup>u</sup> and from **68.4 to 74.6** on ReVOS when ICoG, DLCR, and EGSR are combined. The supplementary material also studies alternative MLLM backbones, inference cost, and target-object granularity.

### Qualitative examples

![Qualitative comparison with SDAM for queries referring to multiple elephants](assets/qualitative.png)

Examples from the supplementary material illustrate how GRR-Agent separates multiple targets under occlusion and preserves their coverage during propagation. Colors visualize individual instances; the benchmark prediction for an expression can be their merged mask.

## Installation

### 1. Prepare the environment

Run the commands below from a Linux environment with a CUDA-capable NVIDIA GPU. The bundled [SAM 3 installation instructions](sam3_official/README.md#installation) specify Python 3.12+, PyTorch 2.7+, and CUDA 12.6+.

```bash
git clone https://github.com/liu3012939908/GRR-Agent.git
cd GRR-Agent

conda create -n grr-agent python=3.12 -y
conda activate grr-agent

python -m pip install torch==2.7.0 torchvision torchaudio \
  --index-url https://download.pytorch.org/whl/cu126
python -m pip install -e ./sam3_official
python -m pip install openai pillow opencv-python pycocotools \
  scipy pandas matplotlib scikit-image einops decord psutil termcolor

export PYTHONPATH="$PWD${PYTHONPATH:+:$PYTHONPATH}"
```

Install the bundled `sam3_official` package so that the agent and tracker interfaces match this repository. No GRR-Agent training checkpoint is required.

### 2. Obtain the SAM 3 checkpoint

Download the checkpoint from the official [SAM 3 model repository](https://huggingface.co/facebook/sam3), following its access instructions, and place it at `checkpoints/sam3.pt` or set a custom path:

```bash
export SAM3_CHECKPOINT="/absolute/path/to/sam3.pt"
```

The pipeline loads this local checkpoint for both image segmentation and video propagation.

### 3. Configure the MLLM service

The grounding, reflection, and SAM 3 Agent stages use an OpenAI-compatible multimodal endpoint that accepts image inputs.

```bash
export MLLM_MODEL="doubao-seed-2.0-pro"
export MLLM_BASE_URL="https://ark.cn-beijing.volces.com/api/coding/v3"
export ARK_API_KEY="YOUR_API_KEY"

export SAM3_AGENT_MODEL="$MLLM_MODEL"
export SAM3_AGENT_BASE_URL="$MLLM_BASE_URL"
export SAM3_AGENT_API_KEY="$ARK_API_KEY"
```

Use the model identifier supported by your service. **Both the paper and the Python defaults use Doubao-Seed-2.0-Pro (`doubao-seed-2.0-pro`).** The commands below select this model explicitly. Other backends can be supplied through `--model` and `--base-url`; changing the backend changes the experimental configuration.

## Data preparation

Prepare the original dataset frames and expression annotations. Supported dataset keys are registered in [datasets.py](datasets.py).

| Dataset key | Benchmark | Frame storage relative to `--dataset-root` |
| --- | --- | --- |
| `mevis` | MeViS | `JPEGImages/<video_id>/*` |
| `mevis_u` | MeViS Val<sup>u</sup> | `JPEGImages/<video_id>/*` |
| `long-rvos` | Long-RVOS | `JPEGImages/<video_id>/*` |
| `reasonvos` | ReasonVOS | `JPEGImages/<video_id>/*` |
| `ref-davis` | Ref-DAVIS17 | `JPEGImages/<video_id>/*` |
| `ref-youtube-vos` | Ref-YouTube-VOS | `JPEGImages/<video_id>/*` |
| `revos` | ReVOS | `<source>/<split>/<video_id>/*` |
| `a2d` | A2D-Sentences | `Release/clips320H/<video_id>.mp4` |
| `jhmdb` | JHMDB-Sentences | `Rename_Images/<action>/<video_id>/*` |

For expression-based benchmarks, use the corresponding `meta_expressions*.json`. A2D uses `a2d_sentences_single_frame_test_annotations.json`; JHMDB uses `jhmdb_sentences_samples_metadata.json`. COCO-format ground-truth files are additionally needed to evaluate A2D and JHMDB.

Frame and metadata paths are configured independently: **overriding `--dataset-root` does not change the metadata path**. Pass `--meta-json` when your annotations are stored outside the defaults. Preserve original frame filenames and the nested ReVOS/JHMDB directory structure.

The examples below use MeViS. To run another benchmark, change these variables and keep them consistent across stages:

```bash
export DATASET="mevis"
export DATASET_ROOT="/absolute/path/to/mevis/valid"
export META_JSON="/absolute/path/to/mevis/valid/meta_expressions.json"
export OUTPUT_ROOT="outputs/mevis/valid"

export BATCH_ROOT="$OUTPUT_ROOT/batch_ark_video_qa_iterative"
export REFINE_BATCH_ROOT="$OUTPUT_ROOT/batch_ark_video_qa_refine1"

case "$DATASET" in
  long-rvos) export SAMPLE_COUNT=15 MAX_TURNS=4 ;;
  *)         export SAMPLE_COUNT=10 MAX_TURNS=3 ;;
esac
```

Conventional output roots are `outputs/mevis/valid`, `outputs/mevis/valid_u`, and `outputs/<dataset-key>` for the other datasets. Explicit paths below also allow a separate directory for each experiment.

## Inference

### Stage 1: Ground

Run iterative instance-aware grounding and active counterfactual reflection:

```bash
python -m stage1.batch_ark_video_qa_iterative \
  --dataset "$DATASET" \
  --dataset-root "$DATASET_ROOT" --meta-json "$META_JSON" \
  --output-dir "$BATCH_ROOT" --error-dir "$BATCH_ROOT/_errors" \
  --model "$MLLM_MODEL" --base-url "$MLLM_BASE_URL" \
  --sample-count "$SAMPLE_COUNT" --max-turn "$MAX_TURNS" \
  --coarse-samples 10 --medium-samples 15 --fine-samples 25 \
  --empty-answer-confirm-turns 1 --parallel 4
```

Each expression produces a JSON result containing the selected instances, their frame indices, and discriminative descriptions. A2D additionally exports the selected JPEG frames beside these results.

### Stage 2: Reflect and segment

Run SAM 3 Agent on each selected instance, with failure-driven diagnostic reflection enabled:

```bash
python -m stage2.batch_run_sam3_agent_from_outputs \
  --dataset "$DATASET" --dataset-root "$DATASET_ROOT" \
  --batch-root "$BATCH_ROOT" --output-root "$OUTPUT_ROOT" \
  --checkpoint "$SAM3_CHECKPOINT" \
  --model "$MLLM_MODEL" --base-url "$MLLM_BASE_URL" \
  --enable-reflection --reflection-max-rounds 2 \
  --devices cuda:0,cuda:1 --parallel 2
```

The output contains per-instance `pred.json` seed masks and their source-frame metadata. For a single GPU, use `--devices cuda:0 --parallel 1`.

### Stage 3: Rectify, propagate, and export

**Scan for conflicting or failed seed predictions.** Same-frame instance masks with IoU greater than `0.7` are flagged as overlap cases.

```bash
python -m stage3.scan_agent_badcases \
  --dataset "$DATASET" --batch-root "$BATCH_ROOT" \
  --output-root "$OUTPUT_ROOT" --model "$MLLM_MODEL" \
  --iou-threshold 0.7 --output-json "$OUTPUT_ROOT/scan_initial.json"
```

**Deduplicate overlapping instances and recover omitted targets.** The refinement pass compares the retained target count with a global estimate and re-grounds missing instances when needed.

```bash
python -m stage3.rerun_refined_qa_for_badcases \
  --dataset "$DATASET" \
  --dataset-root "$DATASET_ROOT" --meta-json "$META_JSON" \
  --batch-root "$BATCH_ROOT" --scan-json "$OUTPUT_ROOT/scan_initial.json" \
  --output-root "$REFINE_BATCH_ROOT" \
  --model "$MLLM_MODEL" --base-url "$MLLM_BASE_URL" --sample-count 10

# A refinement directory is created only when there are refined QA outputs.
if [ -d "$REFINE_BATCH_ROOT" ]; then
  python -m stage2.batch_run_sam3_agent_from_outputs \
    --dataset "$DATASET" --dataset-root "$DATASET_ROOT" \
    --batch-root "$REFINE_BATCH_ROOT" --output-root "$OUTPUT_ROOT/refine1" \
    --checkpoint "$SAM3_CHECKPOINT" \
    --model "$MLLM_MODEL" --base-url "$MLLM_BASE_URL" \
    --enable-reflection --reflection-max-rounds 2 \
    --devices cuda:0,cuda:1 --parallel 2

  python -m stage3.scan_agent_badcases \
    --dataset "$DATASET" --batch-root "$REFINE_BATCH_ROOT" \
    --output-root "$OUTPUT_ROOT/refine1" --model "$MLLM_MODEL" \
    --output-json "$OUTPUT_ROOT/scan_refine1.json"
fi
```

**Select seeds and propagate masks bidirectionally.** The selection prefers a refinement that passes its scan, retains a valid initial result when refinement fails, and records fallback or missing groups in `_selection_summary.json`.

```bash
python -m stage3.propagate_best_agent_outputs \
  --dataset "$DATASET" \
  --dataset-root "$DATASET_ROOT" --meta-json "$META_JSON" \
  --base-batch-root "$BATCH_ROOT" --output-root "$OUTPUT_ROOT" \
  --model "$MLLM_MODEL" --checkpoint "$SAM3_CHECKPOINT" \
  --device cuda:0,cuda:1 --num-workers 2

python -m stage3.build_submission_text_from_final_masks \
  --dataset "$DATASET" \
  --dataset-root "$DATASET_ROOT" --meta-json "$META_JSON" \
  --batch-root "$BATCH_ROOT" --final-mask-root "$OUTPUT_ROOT/mask_output" \
  --output-dir "$OUTPUT_ROOT" --make-zip
```

For one GPU, set `--device cuda:0 --num-workers 1` in the propagation command. Use a fresh output directory when changing the model or experimental settings; `--overwrite` can regenerate existing stage outputs.

### Output formats

- **MeViS, MeViS Val<sup>u</sup>, Long-RVOS, and Ref-YouTube-VOS:** `Annotations/<video_id>/<expression_id>/<frame>.png`.
- **ReasonVOS:** `Annotations/<source>_<video_id>_<object_id>/<expression_id>/<frame>.png`.
- **ReVOS:** `Annotations/<source>/<split>/<video_id>/<expression_id>/<frame>.png`.
- **Ref-DAVIS17:** palette masks under `Annotations/anno_0/` through `Annotations/anno_3/`, with object label IDs preserved.
- **A2D/JHMDB:** COCO-style `a2d.json` or `jhmdb.json` in `OUTPUT_ROOT`, containing predictions only for annotated frames and their saved confidence scores. These datasets export JSON instead of a mask ZIP.

Submission assembly uses the metadata to include expected tasks and fills missing predictions with black masks. Review the build summaries and `_selection_summary.json` to distinguish successfully propagated results from missing predictions.

## Evaluation

Evaluation requires the ground-truth annotations for the selected split. Use the final exported `Annotations` directory or A2D/JHMDB JSON, rather than the intermediate per-instance seed directories.

### MeViS Val<sup>u</sup> and ReasonVOS

```bash
python -m eval.eval_mevis_u \
  --mevis_exp_path /path/to/mevis/valid_u/meta_expressions.json \
  --mevis_mask_path /path/to/mevis/valid_u/mask_dict.json \
  --mevis_pred_path outputs/mevis/valid_u/Annotations \
  --save_name outputs/mevis/valid_u/metrics.json

python -m eval.eval_reason_vos \
  --meta_exp_path /path/to/reasonvos/meta_expressions.json \
  --mask_path /path/to/reasonvos/Annotations \
  --pred_path outputs/reasonvos/Annotations \
  --save_name outputs/reasonvos/metrics.json
```

### ReVOS and Ref-DAVIS17

```bash
python eval/eval_revos/eval_revos.py outputs/revos/Annotations \
  --visa_exp_path /path/to/revos/meta_expressions_valid_.json \
  --visa_mask_path /path/to/revos/mask_dict.json \
  --visa_foreground_mask_path /path/to/revos/mask_dict_foreground.json

python -m eval.eval_davis \
  --davis_path /path/to/ref-davis/DAVIS \
  --results_path outputs/ref-davis/Annotations --set val --task unsupervised
```

### A2D-Sentences and JHMDB-Sentences

```bash
python -m eval.eval_a2d_jhmdb --dataset a2d \
  --a2d_gt /path/to/a2d_sentences_test_annotations_in_coco_format.json \
  --a2d_pred outputs/a2d/a2d.json

python -m eval.eval_a2d_jhmdb --dataset jhmdb \
  --jhmdb_gt /path/to/jhmdb_sentences_gt_annotations_in_coco_format.json \
  --jhmdb_pred outputs/jhmdb/jhmdb.json
```

### Long-RVOS and server-based evaluation

For Long-RVOS, configure the dataset paths in the [evaluation scripts](eval/eval_long_rvos), then evaluate each query category before aggregating the overall result:

```bash
python eval/eval_long_rvos/eval_static.py --pred_path outputs/long-rvos/Annotations --split test
python eval/eval_long_rvos/eval_dynamic.py --pred_path outputs/long-rvos/Annotations --split test
python eval/eval_long_rvos/eval_hybrid.py --pred_path outputs/long-rvos/Annotations --split test
python eval/eval_long_rvos/eval_overall.py --pred_path outputs/long-rvos/Annotations --split test
```

For MeViS and Ref-YouTube-VOS splits with hidden annotations, submit the exported mask archive to the corresponding benchmark evaluation server. The [Ref-YouTube-VOS evaluator](eval/eval_ytvos.py) can also be used when matching validation annotations are available locally.

## Repository structure

```text
GRR-Agent/
├── datasets.py      # Dataset roots, metadata readers, and frame layouts
├── stage1/          # Iterative grounding and active counterfactual reflection
├── stage2/          # SAM 3 Agent segmentation and reactive diagnostic reflection
├── stage3/          # Seed scanning, self-rectification, propagation, and export
├── sam3_official/   # Bundled SAM 3 implementation
└── eval/            # Dataset metrics
```

## Acknowledgements

Our segmentation and tracking implementation builds on [SAM 3](https://github.com/facebookresearch/sam3). We thank the authors of [Refer-Agent](https://github.com/iSEE-Laboratory/Refer-Agent) and [SetCon](https://github.com/rookiexiong7/SetCon) for their research and open-source resources, and the benchmark authors for making their datasets and evaluation tools available. Third-party components retain their respective licenses; see the bundled [SAM 3 license](sam3_official/LICENSE).
