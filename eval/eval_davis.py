import os
import sys
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from time import time
import argparse

import numpy as np
import pandas as pd
from eval.davis2017.evaluation import DAVISEvaluation

default_davis_path = '../../../dataset/RVOS/ref-davis/DAVIS'
results_path = 'outputs/ref-davis/Annotations_1'

time_start = time()
parser = argparse.ArgumentParser()
parser.add_argument('--davis_path', type=str, help='DAVIS数据集文件夹路径，包含JPEGImages、Annotations、'
                                                   'ImageSets、Annotations_unsupervised等文件夹',
                    required=False, default=default_davis_path)
parser.add_argument('--set', type=str, help='要评估的子集', default='val')  # 验证集子集
parser.add_argument('--task', type=str, help='要评估的任务类型', default='unsupervised',
                    choices=['semi-supervised', 'unsupervised'])
parser.add_argument('--results_path', type=str, help='包含序列文件夹的结果路径（应指向Ref_DAVIS_val目录）', default=results_path)
args, _ = parser.parse_known_args()

# 定义要评估的标注者列表
anno_ids = [0, 1, 2, 3]
csv_name_global = f'global_results-{args.set}.csv'
csv_name_per_sequence = f'per-sequence_results-{args.set}.csv'

# 存储所有标注者的全局结果
all_global_results = []
all_sequence_results = []

# 创建数据集评估器（只需要创建一次）
dataset_eval = DAVISEvaluation(davis_root=args.davis_path, task=args.task, gt_set=args.set)

# 循环评估所有标注者
for anno_id in anno_ids:
    anno_results_path = os.path.join(args.results_path, f'anno_{anno_id}')
    print(f'\n正在评估 anno_{anno_id}...')
    
    # 检查该标注者的结果路径是否存在
    if not os.path.exists(anno_results_path):
        print(f'警告: 结果路径不存在: {anno_results_path}，跳过该标注者')
        continue
    
    # 检查是否已经有预计算结果
    csv_name_global_path = os.path.join(anno_results_path, csv_name_global)
    csv_name_per_sequence_path = os.path.join(anno_results_path, csv_name_per_sequence)
    
    if os.path.exists(csv_name_global_path) and os.path.exists(csv_name_per_sequence_path):
        print(f'使用 anno_{anno_id} 的预计算结果...')
        table_g = pd.read_csv(csv_name_global_path)
        table_seq = pd.read_csv(csv_name_per_sequence_path)
    else:
        print(f'正在评估 anno_{anno_id} 的 {args.task} 任务序列...')
        # 评估该标注者
        metrics_res = dataset_eval.evaluate(anno_results_path)
        J, F = metrics_res['J'], metrics_res['F']

        # 生成全局结果的数据框
        g_measures = ['J&F-Mean', 'J-Mean', 'J-Recall', 'J-Decay', 'F-Mean', 'F-Recall', 'F-Decay']
        final_mean = (np.mean(J["M"]) + np.mean(F["M"])) / 2.
        g_res = np.array([final_mean, np.mean(J["M"]), np.mean(J["R"]), np.mean(J["D"]), np.mean(F["M"]), np.mean(F["R"]),
                          np.mean(F["D"])])
        g_res = np.reshape(g_res, [1, len(g_res)])
        table_g = pd.DataFrame(data=g_res, columns=g_measures)
        # 保存全局结果CSV文件
        # with open(csv_name_global_path, 'w') as f:
        #     table_g.to_csv(f, index=False, float_format="%.5f")
        # print(f'anno_{anno_id} 的全局结果已保存到 {csv_name_global_path}')

        # 生成每个序列结果的数据框
        seq_names = list(J['M_per_object'].keys())
        seq_measures = ['Sequence', 'J-Mean', 'F-Mean']
        J_per_object = [J['M_per_object'][x] for x in seq_names]
        F_per_object = [F['M_per_object'][x] for x in seq_names]
        table_seq = pd.DataFrame(data=list(zip(seq_names, J_per_object, F_per_object)), columns=seq_measures)
        # 保存每个序列结果CSV文件
        # with open(csv_name_per_sequence_path, 'w') as f:
        #     table_seq.to_csv(f, index=False, float_format="%.5f")
        # print(f'anno_{anno_id} 的每个序列结果已保存到 {csv_name_per_sequence_path}')
    
    # 收集该标注者的结果
    all_global_results.append(table_g)
    all_sequence_results.append(table_seq)

# 计算所有标注者的平均值
if len(all_global_results) == 0:
    print('错误: 没有找到任何可评估的结果')
    sys.exit(1)

print(f'\n成功评估了 {len(all_global_results)} 个标注者的结果')
print('正在计算平均值...')

# 计算全局结果的平均值
g_measures = ['J&F-Mean', 'J-Mean', 'J-Recall', 'J-Decay', 'F-Mean', 'F-Recall', 'F-Decay']
global_mean_values = []
for measure in g_measures:
    values = [table[measure].values[0] for table in all_global_results]
    mean_value = np.mean(values)
    global_mean_values.append(mean_value)

table_g_avg = pd.DataFrame(data=[global_mean_values], columns=g_measures)

# 计算每个序列结果的平均值
# 获取所有序列名称（假设所有标注者都有相同的序列）
seq_names = list(all_sequence_results[0]['Sequence'])
J_mean_avg = []
F_mean_avg = []
for seq_name in seq_names:
    J_values = [table[table['Sequence'] == seq_name]['J-Mean'].values[0] for table in all_sequence_results]
    F_values = [table[table['Sequence'] == seq_name]['F-Mean'].values[0] for table in all_sequence_results]
    J_mean_avg.append(np.mean(J_values))
    F_mean_avg.append(np.mean(F_values))

table_seq_avg = pd.DataFrame(data=list(zip(seq_names, J_mean_avg, F_mean_avg)), 
                             columns=['Sequence', 'J-Mean', 'F-Mean'])

# 打印平均结果
sys.stdout.write(f"\n--------------------------- 所有标注者(anno_0-3)的平均结果 for {args.set} ---------------------------\n")
print(table_g_avg.to_string(index=False))
sys.stdout.write(f"\n---------- 每个序列的平均结果 for {args.set} ----------\n")
print(table_seq_avg.to_string(index=False))
total_time = time() - time_start
sys.stdout.write(f'\n总耗时: {total_time:.2f} 秒\n')