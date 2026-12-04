import sys
import os
import io
import json
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import argparse
import numpy as np
from pycocotools.coco import COCO
from pycocotools.cocoeval import COCOeval

import torch
from tqdm import tqdm
from pycocotools.mask import decode

def compute_mask_iou(outputs: torch.Tensor, labels: torch.Tensor, EPS=1e-6):
    outputs = outputs.int()
    intersection = (outputs & labels).float().sum((1, 2))  # Will be zero if Truth=0 or Prediction=0
    union = (outputs | labels).float().sum((1, 2))  # Will be zero if both are 0
    iou = (intersection + EPS) / (union + EPS)  # EPS is used to avoid division by zero
    return iou, intersection, union

# mask
def calculate_precision_at_k_and_iou_metrics(coco_gt: COCO, coco_pred: COCO):
    counters_by_iou = {iou: 0 for iou in [0.5, 0.6, 0.7, 0.8, 0.9]}
    total_intersection_area = 0
    total_union_area = 0
    ious_list = []
    for instance in tqdm(coco_gt.imgs.keys()):  # each image_id contains exactly one instance
        gt_annot = coco_gt.imgToAnns[instance][0]
        gt_mask = decode(gt_annot['segmentation'])
        pred_annots = coco_pred.imgToAnns.get(instance, [])
        if not pred_annots:
            # Missing predictions are failed samples, not samples to exclude.
            # Their intersection is zero and their union is the GT foreground.
            iou = 0.0
            intersection = 0.0
            union = float(np.count_nonzero(gt_mask))
            print(f"\n警告: 图像 {instance} 未找到任何预测结果，IoU 按 0 计。")
            total_intersection_area += intersection
            total_union_area += union
            ious_list.append(iou)
            continue
        pred_annot = sorted(pred_annots, key=lambda a: a['score'])[-1]  # choose pred with highest score
        pred_mask = decode(pred_annot['segmentation'])
        iou, intersection, union = compute_mask_iou(torch.tensor(pred_mask).unsqueeze(0),
                                               torch.tensor(gt_mask).unsqueeze(0))
        iou, intersection, union = iou.item(), intersection.item(), union.item()
        print(f"[IMAGE] image_id={instance} score={pred_annot.get('score', 'NA')} iou={iou:.4f} intersection={intersection:.0f} union={union:.0f}")
        for iou_threshold in counters_by_iou.keys():
            if iou >= iou_threshold:
                counters_by_iou[iou_threshold] += 1
        total_intersection_area += intersection
        total_union_area += union
        ious_list.append(iou)
    num_samples = len(ious_list)
    if num_samples == 0:
        return np.zeros(len(counters_by_iou), dtype=float), 0.0, 0.0
    precision_at_k = np.array(list(counters_by_iou.values())) / num_samples
    overall_iou = total_intersection_area / total_union_area if total_union_area > 0 else 0.0
    mean_iou = float(np.mean(ious_list))
    return precision_at_k, overall_iou, mean_iou


def load_coco_predictions(coco_gt: COCO, pred_path: str) -> COCO:
    with open(pred_path, 'r', encoding='utf-8') as f:
        predictions = json.load(f)

    if predictions:
        return coco_gt.loadRes(predictions)

    # Some pycocotools versions index anns[0] in loadRes and crash for an
    # empty result list. Build an equivalent empty result dataset directly.
    coco_pred = COCO()
    coco_pred.dataset = {
        'images': list(coco_gt.dataset.get('images', [])),
        'categories': list(coco_gt.dataset.get('categories', [])),
        'annotations': [],
    }
    coco_pred.createIndex()
    return coco_pred

def evaluate_dataset(gt_path, pred_path, dataset_name):
    """
    Args:
        gt_path: COCO格式的ground truth文件路径
        pred_path: COCO格式的预测结果文件路径
        dataset_name: 数据集名称 ('a2d' 或 'jhmdb')
    Returns:
        dict: 评估指标字典
    """
    stdout_backup = sys.stdout
    try:
        sys.stdout = io.StringIO()  # 暂时屏蔽输出

        # 加载COCO格式的ground truth和预测结果
        coco_gt = COCO(gt_path)

        # 补齐 info / licenses，防止 KeyError
        if 'info' not in coco_gt.dataset:
            coco_gt.dataset['info'] = {}
        if 'licenses' not in coco_gt.dataset:
            coco_gt.dataset['licenses'] = []

        # 加载预测结果
        coco_pred = load_coco_predictions(coco_gt, pred_path)

        # 创建COCO评估器
        coco_eval = COCOeval(coco_gt, coco_pred, iouType='segm')

        # 设置评估参数
        coco_eval.params.useCats = 0  # 忽略类别，因为ref-vos任务中不预测类别

        # 执行评估
        coco_eval.evaluate()
        coco_eval.accumulate()
        coco_eval.summarize()
    finally:
        sys.stdout = stdout_backup  # 即使评估失败也恢复输出

    # 提取mAP指标
    ap_labels = ['mAP 0.5:0.95', 'AP 0.5', 'AP 0.75', 'AP 0.5:0.95 S', 'AP 0.5:0.95 M', 'AP 0.5:0.95 L']
    ap_metrics = coco_eval.stats[:6]
    eval_metrics = {l: m for l, m in zip(ap_labels, ap_metrics)}
    
    # 计算Precision和IoU指标
    precision_at_k, overall_iou, mean_iou = calculate_precision_at_k_and_iou_metrics(coco_gt, coco_pred)
    eval_metrics.update({f'P@{k}': m for k, m in zip([0.5, 0.6, 0.7, 0.8, 0.9], precision_at_k)})
    eval_metrics.update({'overall_iou': overall_iou, 'mean_iou': mean_iou})
    
    return eval_metrics


def print_results(eval_metrics, dataset_name):
    """
    Args:
        eval_metrics: 评估指标字典
        dataset_name: 数据集名称
    """
    print(f"\n{'='*60}")
    print(f'{dataset_name.upper()}数据集评估结果')
    print(f"{'='*60}")
    
    print('\n平均精度 (Average Precision) 指标:')
    print(f"  mAP @ IoU=0.50:0.95: {eval_metrics['mAP 0.5:0.95']:.4f}")
    print(f"  AP @ IoU=0.50:      {eval_metrics['AP 0.5']:.4f}")
    print(f"  AP @ IoU=0.75:      {eval_metrics['AP 0.75']:.4f}")
    print(f"  AP @ IoU=0.50:0.95 (小目标): {eval_metrics['AP 0.5:0.95 S']:.4f}")
    print(f"  AP @ IoU=0.50:0.95 (中目标): {eval_metrics['AP 0.5:0.95 M']:.4f}")
    print(f"  AP @ IoU=0.50:0.95 (大目标): {eval_metrics['AP 0.5:0.95 L']:.4f}")
    
    print('\n精确度 (Precision) 指标:')
    print(f"  P@0.5: {eval_metrics['P@0.5']:.4f}")
    print(f"  P@0.6: {eval_metrics['P@0.6']:.4f}")
    print(f"  P@0.7: {eval_metrics['P@0.7']:.4f}")
    print(f"  P@0.8: {eval_metrics['P@0.8']:.4f}")
    print(f"  P@0.9: {eval_metrics['P@0.9']:.4f}")
    
    print('\nIoU (Intersection over Union) 指标:')
    print(f"  平均IoU (Mean IoU):     {eval_metrics['mean_iou']:.4f}")
    print(f"  整体IoU (Overall IoU):  {eval_metrics['overall_iou']:.4f}")


def main():
    parser = argparse.ArgumentParser(description='A2D和JHMDB数据集评估')
    
    # A2D数据集参数
    parser.add_argument('--a2d_gt', type=str, 
                        default='../../../dataset/RVOS/a2d_sentences/a2d_sentences_test_annotations_in_coco_format.json',
                        help='A2D数据集COCO格式GT文件路径')
    parser.add_argument('--a2d_pred', type=str, default='outputs/a2d/a2d.json',
                        help='A2D数据集COCO格式预测文件路径')
    
    # JHMDB数据集参数
    parser.add_argument('--jhmdb_gt', type=str,
                        default='../../../dataset/RVOS/jhmdb_sentences/jhmdb_sentences_gt_annotations_in_coco_format.json',
                        help='JHMDB数据集COCO格式GT文件路径')
    parser.add_argument('--jhmdb_pred', type=str, default='outputs/jhmdb/jhmdb.json',
                        help='JHMDB数据集COCO格式预测文件路径')
    
    # 评估选项
    parser.add_argument('--dataset', type=str, choices=['a2d', 'jhmdb', 'both'], default='both',
                        help='要评估的数据集: a2d, jhmdb, 或 both')
    
    args = parser.parse_args()
    
    # 检查文件是否存在
    if args.dataset in ['a2d', 'both']:
        if not os.path.exists(args.a2d_gt):
            parser.error(f"A2D GT文件不存在: {args.a2d_gt}")
        if not os.path.exists(args.a2d_pred):
            parser.error(f"A2D 预测文件不存在: {args.a2d_pred}")
    
    if args.dataset in ['jhmdb', 'both']:
        if not os.path.exists(args.jhmdb_gt):
            parser.error(f"JHMDB GT文件不存在: {args.jhmdb_gt}")
        if not os.path.exists(args.jhmdb_pred):
            parser.error(f"JHMDB 预测文件不存在: {args.jhmdb_pred}")
    
    # 执行评估
    if args.dataset in ['a2d', 'both']:
        a2d_metrics = evaluate_dataset(args.a2d_gt, args.a2d_pred, 'a2d')
        print_results(a2d_metrics, 'a2d')
    
    if args.dataset in ['jhmdb', 'both']:
        jhmdb_metrics = evaluate_dataset(args.jhmdb_gt, args.jhmdb_pred, 'jhmdb')
        print_results(jhmdb_metrics, 'jhmdb')


if __name__ == '__main__':
    main()
