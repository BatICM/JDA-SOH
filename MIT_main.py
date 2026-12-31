"""A～D 四组实验 |JDA + GCN-LSTM | 训练与预测，绘图请运行 plot_results.py
直接运行本文件，依次独立训练各组。目标真实 SOH 仅在预测后用于评价。
"""

from configs import mit_main as cfg  # 实验参数统一在 configs/mit_main.py 中设置。
import os
import sys
from pathlib import Path

# Windows conda 动态库路径。
_dll_handles = []
_conda_bin = Path(sys.prefix) / 'Library' / 'bin'
if os.name == 'nt' and _conda_bin.is_dir():
    _dll_handles.append(os.add_dll_directory(str(_conda_bin)))

import json
import pickle
import random
import warnings
import numpy as np
import pandas as pd
from scipy.linalg import eigh
from scipy.signal import savgol_filter
from scipy.spatial.distance import cdist, pdist
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.neighbors import KNeighborsRegressor
from threadpoolctl import threadpool_limits
import torch
import torch.nn as nn
from torch_geometric.nn import GCNConv
from torch_geometric.data import Data, Batch
from torch_geometric.loader import DataLoader


# 按电压首次上穿时间计算容量和 IC 曲线。
def first_crossing_ic(cycle, voltage_range=cfg.VOLTAGE_RANGE, dv=cfg.DV,
                      smooth_window=cfg.SMOOTH_WINDOW, min_current=cfg.MIN_CURRENT):
    """仅用 V、I、t 重建电压片段的相对容量。
    按原始采样顺序取各电压首次上穿位置；容量在片段下限归零，单位 Ah。
    片段内保留零、负电流的真实贡献，不跨缺失点积分，不加入后续 CV 数据。
    """
    low, high = map(float, voltage_range)

    v, current, time = [np.asarray(cycle[k], dtype=float).ravel()
                        for k in ('V', 'I', 't')]

    
    ratio = (high - low) / dv
    count = int(np.ceil(ratio - 1e-12 * max(1., ratio))) + 1
    if count > 100000:
        raise ValueError('电压网格过密，请增大 dv。')
    if count < smooth_window:
        raise ValueError('电压网格点不足，请减小 dv 或 smooth_window。')

    grid = np.linspace(low, high, count)
    step = grid[1] - grid[0]
    t_first = np.full(count, np.nan)
    edge_index = np.full(count, -1, dtype=int)
    valid = (np.isfinite(v) & np.isfinite(current)
             & np.isfinite(time) & (current > min_current))

    # 每个网格点只赋值一次：第一次上穿后永不覆盖。
    for j in range(len(v) - 1):
        if not (valid[j] and valid[j + 1]):
            continue
        if time[j + 1] <= time[j] or v[j + 1] <= v[j]:
            continue
        hit = np.isnan(t_first) & (v[j] <= grid) & (grid <= v[j + 1])
        if not np.any(hit):
            continue
        weight = (grid[hit] - v[j]) / (v[j + 1] - v[j])
        t_first[hit] = time[j] + weight * (time[j + 1] - time[j])
        edge_index[hit] = j
        if np.all(np.isfinite(t_first)):
            break


    # 仅积分覆盖片段的原始相邻采样点；边界按线性电流的部分区间积分。
    start, stop = int(edge_index[0]), int(edge_index[-1]) + 2
    segment_t, segment_i = time[start:stop], current[start:stop]

    
    dt_hours = np.diff(segment_t) / (60. if cfg.IC_TIME_UNIT == 'min' else 3600.)
    q = np.r_[0., np.cumsum(.5 * (segment_i[:-1] + segment_i[1:]) * dt_hours)]
    edge = edge_index - start
    weight = (grid - v[edge_index]) / (v[edge_index + 1] - v[edge_index])
    q_first = q[edge] + dt_hours[edge] * (
        segment_i[edge] * weight + .5 * (segment_i[edge+1] - segment_i[edge]) * weight**2)
    q_first -= q_first[0]
    ic = savgol_filter(q_first, smooth_window, 3, deriv=1,
                       delta=step, mode='interp')
    
    return dict(voltage=grid, ic=ic, capacity=q_first,crossing_time=t_first, crossing_edge=edge_index)


# 按数值排列循环编号并检查重复项。
def sorted_cycle_keys(cell):
    keys = sorted(cell['cycles'], key=lambda key: int(key))
    if len(set(map(int, keys))) != len(keys):
        raise ValueError('循环编号转换为整数后存在重复。')
    return keys


# 将循环编号映射到对应的真实 SOH。
def label_map(cell):
    """按排序后位置对应整循环充电容量 QC，避免 cycle 从 0/1 开始的错位。"""

    keys = sorted_cycle_keys(cell)
    qc = np.asarray(cell['summary']['QC'], dtype=float).ravel()
    return {int(key): float(value / cfg.INITIAL_CAPACITY_AH) for key, value in zip(keys, qc)}


# 逐循环提取特征，记录被剔除的循环和原因。
def extract_features(batteries, names, with_labels=False):
    """目标域 with_labels=False 时完全不读取 summary、QC 或真实 SOH。"""

    rows, rejected = [], []
    for name in names:
        cell = batteries[name]
        labels = label_map(cell) if with_labels else None
        keys = sorted_cycle_keys(cell)[cfg.SKIP_INITIAL_CYCLES:]
        if cfg.MAX_CYCLES_PER_BATTERY:
            keys = keys[:cfg.MAX_CYCLES_PER_BATTERY]
        accepted = 0
        for key in keys:
            try:
                curve = first_crossing_ic(cell['cycles'][key], cfg.VOLTAGE_RANGE, cfg.DV, cfg.SMOOTH_WINDOW, cfg.MIN_CURRENT)
                v, ic = curve['voltage'], curve['ic']
                peak = int(np.argmax(ic))
                vc = v - v.mean()
                row = dict(battery=name, cycle=int(key), IC_peak=ic[peak],
                           IC_area=np.trapz(ic, v),
                           deltaQ=curve['capacity'][peak] - curve['capacity'][0],
                           IC_slope=vc @ (ic - ic.mean()) / (vc @ vc),
                           delta_t=np.ptp(curve['crossing_time']),
                           peak_at_boundary=peak in (0, len(v)-1))
                if with_labels:
                    row['SOH'] = labels[int(key)]
                rows.append(row)
                accepted += 1
            except (ValueError, KeyError) as error:
                rejected.append(dict(battery=name, cycle=int(key), reason=str(error)))
        print(f'{name}: {accepted}/{len(keys)} 个循环特征有效', flush=True)
        
    return pd.DataFrame(rows), pd.DataFrame(rejected, columns=['battery', 'cycle', 'reason'])


# 特征处理

# 计算两组样本之间的高斯核矩阵。
def rbf(a, b, sigma):
    kernel = cdist(a, b, 'sqeuclidean')
    kernel /= -2 * sigma**2
    return np.exp(kernel, out=kernel)


# 分块计算高斯核加权和，限制内存占用。
def rbf_weighted_sum(a, b, wa, wb, sigma):
    value = 0.0
    for i in range(0, len(a), cfg.MMD_BLOCK_SIZE):
        rows = slice(i, i + cfg.MMD_BLOCK_SIZE)
        for j in range(0, len(b), cfg.MMD_BLOCK_SIZE):
            cols = slice(j, j + cfg.MMD_BLOCK_SIZE)
            value += wa[rows] @ rbf(a[rows], b[cols], sigma) @ wb[cols]
    return value


# 计算 MMD 平方，衡量两域的分布差异。
def mmd_squared(a, b, sigma, beta=None):
    w = np.ones(len(a)) if beta is None else np.asarray(beta)
    w = w / w.sum()
    v = np.full(len(b), 1.0 / len(b))
    value = rbf_weighted_sum(a, a, w, w, sigma)
    value += rbf_weighted_sum(b, b, v, v, sigma)
    value -= 2 * rbf_weighted_sum(a, b, w, v, sigma)
    return float(max(value, 0.))


# 用样本间非零距离的中位数估计核带宽。
def estimate_mmd_sigma(baseline):
    # 带宽仅用于 RBF MMD 诊断。大样本用固定种子抽样，以限制 pdist 的内存占用。
    n = min(len(baseline), cfg.MMD_SIGMA_MAX_SAMPLES)
    if n < len(baseline):
        indices = np.random.default_rng(cfg.RANDOM_SEED).choice(len(baseline), size=n, replace=False)
        baseline = baseline[indices]
    distances = pdist(baseline)
    positive = distances[distances > 0]
    if not positive.size:
        raise ValueError('MMD 诊断带宽需要至少一对距离大于零的样本。')
    return float(np.median(positive, overwrite_input=True)), n


# 迭代更新 JDA 投影与目标域伪标签，对齐两域分布。
def fit_jda(source, target, y_source):
    if min(len(source), len(target)) < 6:
        raise ValueError('JDA 要求每域至少 6 个有效循环。')
    scaler = StandardScaler().fit(source)
    xs, xt = scaler.transform(source), scaler.transform(target)
    all_x = np.vstack([xs, xt])
    center = all_x.mean(axis=0)
    xc = all_x - center
    ns, nt = len(xs), len(xt)
    if np.linalg.matrix_rank(xc) < cfg.INPUT_DIM:
        raise ValueError('有效特征秩小于 JDA 维数。')
    baseline = PCA(n_components=cfg.INPUT_DIM, whiten=True).fit_transform(all_x)
    sigma, sigma_samples = estimate_mmd_sigma(baseline)
    edges = np.unique(np.quantile(y_source, np.linspace(0, 1, cfg.SOH_BINS+1)[1:-1]))
    classes = np.digitize(y_source, edges)
    if len(np.unique(classes)) < 2:
        raise ValueError('源 SOH 不能划分成两个非空健康区间。')
    # 根据源域近邻估计目标域的 SOH 伪标签。
    def pseudo(a, b):
        return KNeighborsRegressor(n_neighbors=min(cfg.NEIGHBORS, ns),
                                   weights='distance').fit(a, y_source).predict(b)
    target_classes = np.digitize(pseudo(xs, xt), edges)
    covariance = xc.T @ xc / (len(xc)-1)
    denominator = covariance + 1e-9 * np.eye(xc.shape[1])
    history, converged = [], False
    for iteration in range(1, cfg.JDA_MAX_ITER+1):
        # M=E E.T；用低秩乘法精确计算 X.T M X，避免构造 N×N 的 M。
        vectors = [np.r_[np.full(ns, 1/ns), np.full(nt, -1/nt)]]
        for health_bin in np.unique(classes):
            si, ti = np.flatnonzero(classes == health_bin), np.flatnonzero(target_classes == health_bin)
            if not len(ti):
                continue
            e = np.zeros(ns+nt)
            e[si], e[ns+ti] = 1/len(si), -1/len(ti)
            vectors.append(e)
        e = np.column_stack(vectors)
        discrepancy = xc.T @ e
        numerator = discrepancy @ discrepancy.T / max(np.linalg.norm(e.T @ e, 'fro'), 1e-12)
        numerator += cfg.JDA_REGULARIZATION * np.eye(xc.shape[1])
        _, vecs = eigh((numerator + numerator.T)/2, denominator)
        projection = vecs[:, :cfg.INPUT_DIM]
        z = xc @ projection
        vals, vecs = eigh(z.T @ z / (len(z)-1))
        if vals.min() <= 1e-12:
            raise ValueError('JDA 投影退化。')
        projection = projection @ ((vecs / np.sqrt(vals)) @ vecs.T)
        z = xc @ projection
        pseudo_soh = pseudo(z[:ns], z[ns:])
        updated = np.digitize(pseudo_soh, edges)
        change = float(np.mean(updated != target_classes))
        history.append(dict(iteration=iteration, pseudo_class_change=change,
                            matched_bins=len(vectors)-1))
        target_classes = updated
        if change == 0:
            converged = True
            break
    if not converged:
        warnings.warn('JDA 达到迭代上限，伪标签仍变化；使用最后一次投影，并记录未收敛状态。')
    state = dict(scaler_mean=scaler.mean_, scaler_scale=scaler.scale_, center=center,
                 projection=projection, bin_edges=edges, metric_sigma=sigma,
                 metric_sigma_samples=sigma_samples,
                 feature_names=np.asarray(cfg.FEATURES), converged=converged)
    return z[:ns], z[ns:], state, pd.DataFrame(history), pseudo_soh


# 用已拟合的标准化参数和 JDA 投影变换新特征。
def transform_features(frame, state):
    x = frame[cfg.FEATURES].to_numpy(float)
    scaled = (x - state['scaler_mean']) / state['scaler_scale']
    return (scaled - state['center']) @ state['projection']


# 图构建与模型
# 用连续循环构建窗口图并记录末循环索引。
def make_graphs(frame, coordinates):
    graphs, endpoints = [], []
    lookup = {}
    edge = torch.tensor([[j, j+1] for j in range(cfg.GRAPH_WINDOW_SIZE-1)] +
                        [[j+1, j] for j in range(cfg.GRAPH_WINDOW_SIZE-1)], dtype=torch.long).T.contiguous()
    for battery, group in frame.groupby('battery', sort=False):
        indices = group.index.to_numpy()
        for start in range(0, len(indices)-cfg.GRAPH_WINDOW_SIZE+1, cfg.GRAPH_WINDOW_STRIDE):
            ids = indices[start:start+cfg.GRAPH_WINDOW_SIZE]
            cycles = frame.loc[ids, 'cycle'].to_numpy()
            if not np.all(np.diff(cycles) == 1):
                continue
            last = int(ids[-1])
            end_cycle = int(cycles[-1])
            previous = lookup.get((battery, end_cycle-1), -1)
            graph = Data(x=torch.tensor(coordinates[ids], dtype=torch.float32), edge_index=edge,
                         y=torch.tensor([float(frame.loc[last, 'SOH']) if 'SOH' in frame else 0.]),
                         previous_id=torch.tensor([previous]))
            lookup[battery, end_cycle] = len(graphs)
            graphs.append(graph)
            endpoints.append(last)
    if not graphs:
        raise ValueError('没有完整连续循环窗口。')
    return graphs, np.asarray(endpoints, dtype=int)


class GCNModel(nn.Module):
    # 初始化图卷积层、LSTM 和 SOH 输出层。
    def __init__(self, num_features=cfg.INPUT_DIM, window=cfg.GRAPH_WINDOW_SIZE):
        super().__init__()
        self.window = window
        first, second = cfg.GCN_CHANNELS
        self.conv1 = GCNConv(num_features, first)
        self.conv2 = GCNConv(first, second)
        self.lstm = nn.LSTM(second, cfg.LSTM_HIDDEN, batch_first=True)
        self.fc = nn.Linear(cfg.LSTM_HIDDEN, 1)

    # 从图中提取特征，用窗口末时间步预测 SOH。
    def forward(self, data):
        x = torch.relu(self.conv1(data.x, data.edge_index))
        x = torch.relu(self.conv2(x, data.edge_index))
        x, _ = self.lstm(x.reshape(-1, self.window, self.lstm.input_size))
        return self.fc(x[:, -1]).reshape(-1)


# 按电池计算并保存特征与 SOH 的相关系数。
def feature_reports(source, output):
    # 按电池报告相关性，避免混合电池偏移造成虚假的总体相关。
    rows = []
    for battery, frame in source.groupby('battery', sort=False):
        for feature in cfg.FEATURES:
            rows.append(dict(battery=battery, feature=feature, n=len(frame),
                             Pearson=frame[feature].corr(frame.SOH, method='pearson'),
                             Spearman=frame[feature].corr(frame.SOH, method='spearman')))
    table = pd.DataFrame(rows)
    table.to_csv(output/f'source_feature_soh_correlations_{output.parent.name}.csv', index=False, encoding='utf-8-sig')


# 先预测再读取真实标签，保存预测结果和误差。
def evaluate(model, graphs, frame, endpoints, batteries, output, device, prefix='target'):
    model.eval()
    predictions = []
    with torch.no_grad():
        for batch in DataLoader(graphs, batch_size=cfg.TRAIN_BATCH_SIZE, shuffle=False):
            predictions.extend(model(batch.to(device)).cpu().numpy())
    table = frame.loc[endpoints, ['battery', 'cycle']].reset_index(drop=True)
    table['predicted_SOH'] = predictions
    # 此处才读取目标真实 QC；无筛选的全部预测是主要报告结果。
    maps = {b: label_map(batteries[b]) for b in table.battery.unique()}
    table['true_SOH'] = [maps[b][int(c)] for b, c in zip(table.battery, table.cycle)]
    metadata = {'method': cfg.METHOD, 'seed': cfg.RANDOM_SEED} if prefix == 'target' else {}
    for key, value in metadata.items():
        table[key] = value
    tag = output.parent.name
    table.to_csv(output / f'{prefix}_predictions_{tag}.csv', index=False, encoding='utf-8-sig')

    scores = []
    for battery, rows in table.groupby('battery', sort=False):
        true = rows.true_SOH.to_numpy()
        valid = np.isfinite(true) & (true > 0)
        error = (rows.predicted_SOH.to_numpy()[valid] - true[valid]) * 100
        scores.append({
            **metadata, 'battery': battery, 'samples': len(rows),
            'labeled_samples': int(valid.sum()),
            'MAE_percentage_points': np.mean(np.abs(error)),
            'RMSE_percentage_points': np.sqrt(np.mean(error ** 2)),
        })
    scores = pd.DataFrame(scores)
    scores.to_csv(output / f'{prefix}_metrics_{tag}.csv', index=False)
    print(scores.to_string(index=False), flush=True)
    return scores


# 记录相邻循环的 SOH 上升超出容许值的部分。
@torch.no_grad()
def monotonic_metric(model, graphs, batch, prediction, device):
    # 仅记录相邻循环的上升幅度，不参与反向传播。
    pos = torch.nonzero(batch.previous_id >= 0).flatten()
    if not len(pos) or not cfg.MONOTONIC_COEFFICIENT:
        return prediction.new_zeros(())
    previous = [graphs[i] for i in batch.previous_id[pos].tolist()]
    previous_pred = model(Batch.from_data_list(previous).to(device))
    excess = torch.relu(prediction[pos] - previous_pred - cfg.MONOTONIC_MARGIN)
    return excess.sum() / len(prediction)


# 用源域窗口图训练模型并记录每轮损失。
def train_model(source_graphs, device):
    model = GCNModel(cfg.INPUT_DIM, cfg.GRAPH_WINDOW_SIZE).to(device)
    train_loader = DataLoader(source_graphs, batch_size=cfg.TRAIN_BATCH_SIZE, shuffle=True)

    optimizer = torch.optim.Adam(model.parameters(), lr=cfg.LEARNING_RATE, weight_decay=cfg.WEIGHT_DECAY)
    scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=cfg.LR_STEP, gamma=cfg.LR_GAMMA)
    training_history = []

    for epoch in range(cfg.EPOCHS):
        model.train()
        total_loss = 0.0
        total_regression_loss = 0.0
        total_monotonic_loss = 0.0
        sample_count = 0

        for batch_no, batch in enumerate(train_loader, 1):
            batch = batch.to(device)
            optimizer.zero_grad()
            prediction = model(batch)

            regression_loss = (prediction - batch.y).abs().mean()
            monotonic_loss = monotonic_metric(model, source_graphs, batch, prediction, device)
            l1_loss = sum(param.abs().sum() for param in model.parameters())
            loss = regression_loss + cfg.L1_COEFFICIENT * l1_loss
            loss.backward()
            optimizer.step()

            batch_size = len(prediction)
            total_loss += loss.item() * batch_size
            total_regression_loss += regression_loss.item() * batch_size
            total_monotonic_loss += monotonic_loss.item() * batch_size
            sample_count += batch_size

            if cfg.MAX_BATCHES and batch_no >= cfg.MAX_BATCHES:
                break

        scheduler.step()

        average_loss = total_loss / sample_count
        average_mae = total_regression_loss / sample_count
        average_monotonic_loss = total_monotonic_loss / sample_count

        row = {
            'epoch': epoch + 1,
            'total_loss': average_loss,
            'weighted_MAE': average_mae,
            'monotonic_loss': average_monotonic_loss,
        }
        training_history.append(row)
        print(f'Epoch [{epoch + 1}/{cfg.EPOCHS}] - Loss: {average_loss:.6f}, MAE: {average_mae:.6f}', flush=True)
    return model, pd.DataFrame(training_history)


# 执行单组适配、训练和评价，保存结果。
def run_group(group, bat_dict):
    number_source_list, number_target_list = cfg.GROUPS[group]
    output = cfg.RESULTS / group / f'seed_{cfg.RANDOM_SEED}'
    print(f'[{group}] {number_source_list} -> {number_target_list}', flush=True)
    parameter_values = cfg.experiment_config(group)

    # 校验分组并重置随机种子
    if not number_source_list or not number_target_list:
        raise ValueError('源电池与目标电池列表不能为空。')
    if len(set(number_source_list)) != len(number_source_list):
        raise ValueError('源电池列表存在重复。')
    if len(set(number_target_list)) != len(number_target_list):
        raise ValueError('目标电池列表存在重复。')
    if set(number_source_list) & set(number_target_list):
        raise ValueError('源电池与目标电池不能重叠。')
    if cfg.GRAPH_WINDOW_SIZE < 2 or cfg.GRAPH_WINDOW_STRIDE < 1 or cfg.INPUT_DIM != 3 or cfg.EPOCHS < 1:
        raise ValueError('要求 window>=2、stride>=1、input_dim=3、epochs>=1。')

    output.mkdir(parents=True, exist_ok=True)
    random.seed(cfg.RANDOM_SEED)
    np.random.seed(cfg.RANDOM_SEED)
    torch.manual_seed(cfg.RANDOM_SEED)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(cfg.RANDOM_SEED)

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    with (output / f'config_{group}.json').open('w', encoding='utf-8') as stream:
        json.dump(parameter_values, stream, ensure_ascii=False, indent=2)

    # 提取源域和目标域特征

    source, source_rejected = extract_features(bat_dict, number_source_list, with_labels=True)
    target, target_rejected = extract_features(bat_dict, number_target_list, with_labels=False)

    source.to_csv(output / f'source_ic_features_{group}.csv', index=False, encoding='utf-8-sig')
    target.to_csv(output / f'target_ic_features_{group}.csv', index=False, encoding='utf-8-sig')
    rejected_cycles = pd.concat([source_rejected, target_rejected])
    rejected_cycles.to_csv(output / f'rejected_cycles_{group}.csv', index=False, encoding='utf-8-sig')

    # JDA 特征适应

    source_features = source[cfg.FEATURES]
    target_features = target[cfg.FEATURES]
    source_soh = source['SOH'].to_numpy()
    zs, zt, state, history, pseudo = fit_jda(source_features, target_features, source_soh)

    np.savez(output / f'adaptation_state_{group}.npz', **state)
    history.to_csv(output / f'jda_history_{group}.csv', index=False)
    target_pseudo = target.copy()
    target_pseudo['pseudo_SOH'] = pseudo
    target_pseudo.to_csv(output / f'target_pseudo_soh_{group}.csv', index=False, encoding='utf-8-sig')

    # 构建源域图和目标域图

    source_graphs, source_ends = make_graphs(source, zs)
    target_graphs, target_ends = make_graphs(target, zt)
    source_window_features = zs[source_ends]
    target_window_features = zt[target_ends]
    metric_sigma = float(state['metric_sigma'])

    # 等权 JDA，保留与原实验一致的诊断字段。

    distance_squared = mmd_squared(source_window_features, target_window_features, metric_sigma)
    diagnostics = {
        'MMD_before': np.sqrt(distance_squared),
        'MMD_after': np.sqrt(distance_squared),
        'ESS': float(len(source_graphs)),
        'N_source': len(source_graphs),
        'N_target': len(target_graphs),
        'min_weight': 1.0,
        'max_weight': 1.0,
        'mean_weight': 1.0,
        'sigma': metric_sigma,
        'sigma_samples': int(state['metric_sigma_samples']),
    }

    # 保存权重、特征和分布指标

    weights = source.loc[source_ends, ['battery', 'cycle', 'SOH']].copy()
    weights['sample_weight'] = 1.0
    weights['graph_id'] = np.arange(len(weights))
    weights.to_csv(output / f'source_window_weights_{group}.csv', index=False, encoding='utf-8-sig')

    for domain, frame, coords in [('source', source, zs), ('target', target, zt)]:
        latent = frame[['battery', 'cycle']].copy()
        latent[['Feature_1', 'Feature_2', 'Feature_3']] = coords
        latent.to_csv(output / f'{domain}_latent_features_{group}.csv',
                      index=False, encoding='utf-8-sig')

    diagnostics['jda_converged'] = bool(state['converged'])
    diagnostics['method'] = cfg.METHOD
    diagnostics['comparison_note'] = 'MMD describes each feature space; no-DA and JDA use different spaces.'
    with (output / f'adaptation_diagnostics_{group}.json').open('w', encoding='utf-8') as stream:
        json.dump(diagnostics, stream, ensure_ascii=False, indent=2)

    adaptation_metrics = pd.DataFrame([{
        'method': cfg.METHOD,
        'seed': cfg.RANDOM_SEED,
        'MMD_before_weighting': diagnostics['MMD_before'],
        'MMD_after_weighting': diagnostics['MMD_after'],
        'ESS': diagnostics['ESS'],
        'N_source': len(source_graphs),
        'N_target': len(target_graphs),
    }])
    adaptation_metrics.to_csv(output / f'adaptation_metrics_{group}.csv', index=False)

    feature_reports(source, output)

    if not cfg.RUN_TRAINING:
        return

    model, history = train_model(source_graphs, device)
    history.to_csv(output / f'training_history_{group}.csv', index=False)
    torch.save({
        'model_state': model.state_dict(),
        'config': parameter_values,
        'adaptation': {k: v.tolist() if isinstance(v, np.ndarray) else v for k, v in state.items()},
        'feature_names': cfg.FEATURES,
    }, output / f'model_{group}.pth')

    target_scores = evaluate(model, target_graphs, target, target_ends, bat_dict, output, device)
    used = set(number_source_list + number_target_list)
    new_names = [b for b in dict.fromkeys(cfg.new_test_batteries) if b not in used]
    if len(new_names) != len(cfg.new_test_batteries):
        print('new_batteries 中重复或已参与训练/适应的电池已跳过。')

    if new_names:
        new, rejected = extract_features(bat_dict, new_names, with_labels=False)
        new.to_csv(output / f'new_ic_features_{group}.csv', index=False, encoding='utf-8-sig')
        rejected.to_csv(output / f'new_rejected_cycles_{group}.csv', index=False, encoding='utf-8-sig')

        new_z = transform_features(new, state)
        new_graphs, new_ends = make_graphs(new, new_z)
        evaluate(model, new_graphs, new, new_ends, bat_dict, output, device, prefix='new')

    print(f'结果已保存：{output.resolve()}', flush=True)

    target_scores.insert(0, 'group', group)
    target_scores.insert(1, 'source_batteries', '+'.join(number_source_list))
    return target_scores


# 加载数据并按配置运行实验，汇总各组误差。
def main():
    if not cfg.RUN_GROUPS or len(set(cfg.RUN_GROUPS)) != len(cfg.RUN_GROUPS) or set(cfg.RUN_GROUPS) - cfg.GROUPS.keys():
        raise ValueError('请选择 A、B、C、D 中的一个或多个组，不能重复。')
    for group in cfg.RUN_GROUPS:
        src, tgt = cfg.GROUPS[group]
        print(f'{group} 组：{"+".join(src)} -> {"+".join(tgt)}', flush=True)
    print(f'加载 {cfg.DATA_PATH}', flush=True)
    with open(cfg.DATA_PATH, 'rb') as stream:
        batteries = pickle.load(stream)
    needed = {cell for g in cfg.RUN_GROUPS for domain in cfg.GROUPS[g] for cell in domain}
    needed.update(cfg.new_test_batteries)
    missing = needed - batteries.keys()
    if missing:
        raise KeyError(f'数据集缺少电池 {sorted(missing)}')
    selected = {cell: batteries[cell] for cell in needed}
    del batteries
    with threadpool_limits(limits=2):
        scores = [run_group(group, selected) for group in cfg.RUN_GROUPS]
    if cfg.RUN_TRAINING:
        table = pd.concat(scores, ignore_index=True)
        metrics = ['MAE_percentage_points', 'RMSE_percentage_points']
        mean = table[metrics].mean(skipna=False).to_dict()
        summary = pd.concat([table, pd.DataFrame([dict(group='Average', **mean)])],
                            ignore_index=True)
        path = cfg.RESULTS / f"summary_{''.join(cfg.RUN_GROUPS)}_seed_{cfg.RANDOM_SEED}.csv"
        summary.to_csv(path, index=False, encoding='utf-8-sig')
        print(summary[['group', *metrics]].to_string(index=False), flush=True)
        print(f'汇总已保存：{path}', flush=True)


if __name__ == '__main__':
    main()
