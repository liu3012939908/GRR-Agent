import os
import sys
import json
from time import time
import argparse
import numpy as np
from PIL import Image
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from eval.davis2017.metrics import db_eval_iou, db_eval_boundary


def evaluate_ytvos(
    dataset_root: str,
    results_root: str,
    split: str = "valid",
):
    """
    - 每帧输出: video_id,exp_id,frame_id,J,F
    - 结尾输出: Overall / J_seen / F_seen
    """
    time_start = time()

    if split != "valid":
        raise ValueError("当前脚本仅支持 split='valid' 的评估。")

    meta_path = os.path.join(dataset_root, "meta_expressions", split, "meta_expressions.json")
    if not os.path.exists(meta_path):
        raise FileNotFoundError(f"找不到 Meta 文件: {meta_path}")

    with open(meta_path, "r", encoding="utf-8") as f:
        meta_data = json.load(f)

    if not os.path.isdir(results_root):
        raise FileNotFoundError(f"预测结果目录不存在: {results_root}")

    gt_root = os.path.join(dataset_root, split, "Annotations")
    if not os.path.isdir(gt_root):
        raise FileNotFoundError(f"GT 路径不存在: {gt_root}")

    all_J = []
    all_F = []

    videos = meta_data.get("videos", {})
    pred_videos = sorted(
        v for v in os.listdir(results_root)
        if os.path.isdir(os.path.join(results_root, v))
    )
    #print(f"找到的预测视频总数: {len(pred_videos)}")
    for video_name in pred_videos:
        video_info = videos.get(video_name)
        if video_info is None:
            #print(f"视频 {video_name} 在 meta_expressions.json 中未找到")
            continue

        expressions = video_info.get("expressions", {})
        frames = sorted(video_info.get("frames", []))

        for exp_id, exp_info in sorted(expressions.items(), key=lambda kv: int(kv[0])):
            obj_id = exp_info.get("obj_id", None)
            gt_id = str(obj_id) if obj_id is not None else exp_id
            gt_exp_folder = os.path.join(gt_root, video_name, gt_id)
            pred_exp_folder = os.path.join(results_root, video_name, exp_id)
            if not os.path.isdir(gt_exp_folder):
                #print(f"GT 目录不存在: {gt_exp_folder}")
                continue

            for frame_id in frames:
                gt_path = os.path.join(gt_exp_folder, f"{frame_id}.png")
                pred_path = os.path.join(pred_exp_folder, f"{frame_id}.png")

                if not os.path.exists(gt_path):
                    continue

                gt_img = Image.open(gt_path).convert("P")
                gt_mask = (np.array(gt_img, dtype=np.int32) > 0).astype(np.uint8)

                if os.path.exists(pred_path):
                    pred_img = Image.open(pred_path).convert("L")
                    pred_mask = (np.array(pred_img, dtype=np.uint8) > 0).astype(np.uint8)
                else:
                    pred_img = None
                    pred_mask = np.zeros_like(gt_mask)

                if pred_mask.shape != gt_mask.shape:
                    if pred_img is None:
                        pred_mask = np.zeros_like(gt_mask)
                    else:
                        pred_img = pred_img.resize((gt_mask.shape[1], gt_mask.shape[0]), resample=Image.NEAREST)
                        pred_mask = (np.array(pred_img, dtype=np.uint8) > 0).astype(np.uint8)

                if np.isclose(gt_mask.sum(), 0.0, atol=1e-6) and np.isclose(pred_mask.sum(), 0.0, atol=1e-6):
                    j = 1.0
                    f = 1.0
                else:
                    j = float(db_eval_iou(gt_mask, pred_mask))
                    f = float(db_eval_boundary(gt_mask, pred_mask))

                all_J.append(j)
                all_F.append(f)
                sys.stdout.write(f"{video_name},{exp_id},{frame_id},{j:.12f},{f:.12f}\n")

    if not all_J:
        raise RuntimeError(
            "没有成功评估任何帧，请检查 GT 和 Pred 的文件夹结构是否一致: "
            "<root>/<video>/<exp_id>/<frame>.png"
        )

    J_seen = float(np.mean(all_J))
    F_seen = float(np.mean(all_F))
    overall = (J_seen + F_seen) / 2.0

    sys.stdout.write(f"Overall: {overall:.12f}\n\n")
    sys.stdout.write(f"J_seen: {J_seen:.12f}\n\n")
    sys.stdout.write(f"F_seen: {F_seen:.12f}\n\n")

    elapsed = time() - time_start
    sys.stderr.write(f"评估完成，用时 {elapsed:.2f} 秒。\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="评估 Ref-YTVOS (J / F / J&F)")
    parser.add_argument(
        "--dataset_root",
        type=str,
        default="../../../dataset/RVOS/ref-youtube-vos",
        help="Ref-YTVOS 数据集根目录",
    )
    parser.add_argument(
        "--results_path",
        type=str,
        default="outputs/ref-youtube-vos/submission_1",
        help="预测结果目录",
    )
    parser.add_argument(
        "--split",
        type=str,
        default="valid",
        choices=["valid"],
        help="当前脚本仅支持验证集评估。",
    )
    args = parser.parse_args()

    evaluate_ytvos(
        dataset_root=args.dataset_root,
        results_root=args.results_path,
        split=args.split,
    )
