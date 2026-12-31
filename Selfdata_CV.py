"""自采三组组内留一。每块电池作为目标一次，每折独立初始化。"""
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
from configs import selfdata as cfg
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


def peak_capacity_window(cell, keys):
    """沿用前两圈/末圈清理，从剩余有效 QC 的最早全局最大值开始保留。"""
    qc = np.asarray(cell['summary']['QC'], dtype=float).ravel()
    if len(qc) != len(keys) or len(keys) <= 3:
        raise ValueError('循环数量不足，或 summary.QC 与循环编号不对应。')
    stop = len(keys) - 1
    eligible = np.flatnonzero(np.isfinite(qc[2:stop]) & (qc[2:stop] > 0)) + 2
    if not len(eligible):
        raise ValueError('裁剪前两圈和末圈后，没有有效的充电容量。')
    start = int(eligible[np.argmax(qc[eligible])])
    return start, stop, float(qc[start])


def smooth_soh(cycles, soh, window):
    """仅平滑曲线副本；连续区段分别滤波，保留各区段的首末实测值。"""
    if window < 1 or window % 2 == 0:
        raise ValueError('SOH 滤波窗口必须为正奇数。')
    cycles = np.asarray(cycles)
    display = np.asarray(soh, dtype=float).copy()
    valid = np.flatnonzero(np.isfinite(display))
    breaks = np.flatnonzero(np.diff(cycles[valid]) != 1) + 1
    for block in np.split(valid, breaks):
        width = min(window, len(block) if len(block) % 2 else len(block) - 1)
        if width < 3:
            continue
        radius = width // 2
        values = display[block]
        padded = np.pad(values, radius, mode='reflect', reflect_type='odd')
        filtered = np.convolve(padded, np.full(width, 1 / width), mode='valid')
        filtered[0], filtered[-1] = values[0], values[-1]
        display[block] = filtered
    return display


# 按首次上穿电压网格的时刻计算容量和 IC 曲线。
def first_crossing_ic(cycle, voltage_range=cfg.VOLTAGE_RANGE, dv=cfg.DV,
                      smooth_window=cfg.SMOOTH_WINDOW, min_current=cfg.MIN_CURRENT):
    """仅用 V、I、t 重建电压片段的相对容量，不读取原始 Qc。

    按原始采样顺序取各电压首次上穿位置；容量在片段下限归零，单位 Ah。
    片段内保留零、负电流的真实贡献，不跨缺失点积分，不加入后续 CV 数据。
    """
    low, high = map(float, voltage_range)
    if not (np.isfinite(low) and np.isfinite(high) and low < high):
        raise ValueError('电压范围必须是有限值且下限小于上限。')
    if not np.isfinite(dv) or dv <= 0:
        raise ValueError('dv 必须为有限正数。')
    if (not isinstance(smooth_window, (int, np.integer))
            or smooth_window < 5 or smooth_window % 2 == 0):
        raise ValueError('smooth_window 必须是 >= 5 的奇数。')
    if not np.isfinite(min_current) or min_current < 0:
        raise ValueError('min_current 必须是有限非负数。')
    if cfg.IC_TIME_UNIT not in ('min', 's'):
        raise ValueError("cfg.IC_TIME_UNIT 只能为 'min' 或 's'。")
    v, current, time = [np.asarray(cycle[k], dtype=float).ravel()
                        for k in ('V', 'I', 't')]
    if len({len(v), len(current), len(time)}) != 1:
        raise ValueError('V、I、t 长度不一致。')
    # 保持采集顺序：不排序或删除中间点，以免错误连接不同数据段。
    finite_t = time[np.isfinite(time)]
    if np.any(np.diff(finite_t) < 0):
        raise ValueError('时间发生回退，请先确认原始数据顺序或时间重置。')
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
    if np.any(np.isnan(t_first)):
        raise ValueError('所选电压区间没有完整的有效上穿数据，不进行外推补齐。')
    if np.any(np.diff(t_first) < 0):
        raise ValueError('首次穿越时间顺序异常。')

    # 仅积分覆盖片段的原始相邻采样点；边界按线性电流的部分区间积分。
    start, stop = int(edge_index[0]), int(edge_index[-1]) + 2
    segment_t, segment_i = time[start:stop], current[start:stop]
    if not (np.isfinite(segment_t).all() and np.isfinite(segment_i).all()
            and np.isfinite(v[start:stop]).all()):
        raise ValueError('电压片段内采样不完整，不能跨缺口积分。')
    dt_hours = np.diff(segment_t) / (60. if cfg.IC_TIME_UNIT == 'min' else 3600.)
    if np.any(dt_hours < 0):
        raise ValueError('片段积分区间时间回退。')
    q = np.r_[0., np.cumsum(.5 * (segment_i[:-1] + segment_i[1:]) * dt_hours)]
    edge = edge_index - start
    weight = (grid - v[edge_index]) / (v[edge_index + 1] - v[edge_index])
    q_first = q[edge] + dt_hours[edge] * (
        segment_i[edge] * weight + .5 * (segment_i[edge+1] - segment_i[edge]) * weight**2)
    q_first -= q_first[0]
    if not np.isfinite(q_first).all() or np.any(np.diff(q_first) < -1e-8):
        raise ValueError('电流积分容量无效或发生回退。')
    ic = savgol_filter(q_first, smooth_window, 3, deriv=1,
                       delta=step, mode='interp')
    return dict(voltage=grid, ic=ic, capacity=q_first,
                crossing_time=t_first, crossing_edge=edge_index)


# 按数值排序并检查重复循环。
def sorted_cycle_keys(cell):
    keys = sorted(cell['cycles'], key=lambda key: int(key))
    if len(set(map(int, keys))) != len(keys):
        raise ValueError('循环编号转换为整数后存在重复。')
    return keys


# 以自采容量峰值或 MIT 参考循环计算 SOH。
def label_map(cell, *, smooth_window=1):
    """计算 SOH；仅显式指定窗口时平滑自采源域标签，评价默认使用实测值。"""
    keys = sorted_cycle_keys(cell)
    qc = np.asarray(cell['summary']['QC'], dtype=float).ravel()
    if len(qc) != len(keys):
        raise ValueError('summary.QC 与 cycles 数量不同，需先确认对应关系。')
    cycle_numbers = [int(key) for key in keys]
    peak = cell.get('peak_soh_reference')
    if peak is not None:
        initial_capacity = peak['charge_capacity_Ah']
    else:
        if cfg.REFERENCE_CYCLE not in cycle_numbers:
            raise ValueError(f'缺少原始第 {cfg.REFERENCE_CYCLE} 循环，无法确定 SOH 参考容量。')
        initial_capacity = float(qc[cycle_numbers.index(cfg.REFERENCE_CYCLE)])
    if not np.isfinite(initial_capacity) or initial_capacity <= 0:
        raise ValueError('SOH 参考充电容量必须为有限正数。')
    soh = qc / initial_capacity
    if peak is not None and smooth_window != 1:
        valid = np.isfinite(soh) & (soh > 0)
        soh = smooth_soh(cycle_numbers, np.where(valid, soh, np.nan), smooth_window)
    return dict(zip(cycle_numbers, map(float, soh)))


# 提取有效循环特征，同时记录被排除的循环。
def extract_features(batteries, names, with_labels=False):
    """提取特征时，with_labels=False 不生成或使用真实 SOH 标签。"""
    rows, rejected = [], []
    for name in names:
        cell = batteries[name]
        labels = label_map(cell, smooth_window=cfg.SOH_TRAIN_LABEL_WINDOW) if with_labels else None
        keys = sorted_cycle_keys(cell)[cfg.SKIP_INITIAL_CYCLES:]
        if cfg.MAX_CYCLES_PER_BATTERY:
            keys = keys[:cfg.MAX_CYCLES_PER_BATTERY]
        accepted = 0
        for key in keys:
            try:
                curve = first_crossing_ic(cell['cycles'][key], cfg.VOLTAGE_RANGE,
                                          cfg.DV, cfg.SMOOTH_WINDOW, cfg.MIN_CURRENT)
                v, ic = curve['voltage'], curve['ic']
                peak = int(np.argmax(ic))
                vc = v - v.mean()
                row = dict(battery=name, cycle=int(key), IC_peak=ic[peak],
                           IC_area=np.trapz(ic, v),
                           deltaQ=curve['capacity'][peak] - curve['capacity'][0],
                           IC_slope=vc @ (ic - ic.mean()) / (vc @ vc),
                           delta_t=np.ptp(curve['crossing_time']),
                           peak_at_boundary=peak in (0, len(v)-1))
                if not np.isfinite([row[f] for f in cfg.FEATURES]).all():
                    raise ValueError('特征含非有限值。')
                if with_labels:
                    row['SOH'] = labels[int(key)]
                    if not np.isfinite(row['SOH']) or row['SOH'] <= 0:
                        raise ValueError('源域 SOH 无效。')
                rows.append(row)
                accepted += 1
            except (ValueError, KeyError) as error:
                rejected.append(dict(battery=name, cycle=int(key), reason=str(error)))
        print(f'{name}: {accepted}/{len(keys)} 个循环特征有效', flush=True)
        if accepted == 0:
            raise ValueError(f'{name} 没有有效特征，请检查电压区间及数据字段。')
    return pd.DataFrame(rows), pd.DataFrame(rejected, columns=['battery', 'cycle', 'reason'])


# 特征处理

# 计算高斯核矩阵。
def rbf(a, b, sigma):
    return np.exp(-cdist(a, b, 'sqeuclidean') / (2 * sigma**2))


# 计算两域的 MMD 平方。
def mmd_squared(a, b, sigma, beta=None):
    w = np.ones(len(a)) if beta is None else np.asarray(beta)
    w = w / w.sum()
    value = w @ rbf(a, a, sigma) @ w + rbf(b, b, sigma).mean()
    value -= 2 * w @ rbf(a, b, sigma).mean(axis=1)
    return float(max(value, 0.))


# 交替更新 JDA 投影和目标域伪标签。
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
    distances = pdist(baseline)
    sigma = float(np.median(distances[distances > 0]))
    edges = np.unique(np.quantile(y_source, np.linspace(0, 1, cfg.SOH_BINS+1)[1:-1]))
    classes = np.digitize(y_source, edges)
    if len(np.unique(classes)) < 2:
        raise ValueError('源 SOH 不能划分成两个非空健康区间。')
    # 用源域近邻估计目标 SOH。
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
                 feature_names=np.asarray(cfg.FEATURES), converged=converged)
    return z[:ns], z[ns:], state, pd.DataFrame(history), pseudo_soh


# 将新电池特征映射到已拟合的 JDA 空间。
def transform_features(frame, state):
    x = frame[cfg.FEATURES].to_numpy(float)
    scaled = (x - state['scaler_mean']) / state['scaler_scale']
    return (scaled - state['center']) @ state['projection']


# 图构建与模型

# 使用连续循环窗口构建图样本。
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
    # 初始化图卷积层、LSTM 和回归层。
    def __init__(self, num_features=cfg.INPUT_DIM, window=cfg.GRAPH_WINDOW_SIZE):
        super().__init__()
        self.window = window
        first, second = cfg.GCN_CHANNELS
        self.conv1 = GCNConv(num_features, first)
        self.conv2 = GCNConv(first, second)
        self.lstm = nn.LSTM(second, cfg.LSTM_HIDDEN, batch_first=True)
        self.fc = nn.Linear(cfg.LSTM_HIDDEN, 1)

    # 预测每个窗口末循环的 SOH。
    def forward(self, data):
        x = torch.relu(self.conv1(data.x, data.edge_index))
        x = torch.relu(self.conv2(x, data.edge_index))
        x, _ = self.lstm(x.reshape(-1, self.window, self.lstm.input_size))
        return self.fc(x[:, -1]).reshape(-1)


def feature_reports(source, output, tag):
    # 按电池报告相关性，避免混合电池偏移造成虚假的总体相关。
    rows = []
    for battery, frame in source.groupby('battery', sort=False):
        for feature in cfg.FEATURES:
            rows.append(dict(battery=battery, feature=feature, n=len(frame),
                             Pearson=frame[feature].corr(frame.SOH, method='pearson'),
                             Spearman=frame[feature].corr(frame.SOH, method='spearman')))
    table = pd.DataFrame(rows)
    table.to_csv(output/f'source_feature_soh_correlations_{tag}.csv', index=False, encoding='utf-8-sig')


# 记录超出容许幅度的 SOH 上升量。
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




# 预测后读取未平滑标签，保存预测、误差和汇总指标。
def evaluate(model, graphs, frame, endpoints, batteries, output, tag, device, seed, prefix='target'):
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
    metadata = dict(method=cfg.METHOD, seed=seed) if prefix == 'target' else {}
    for key, value in metadata.items():
        table[key] = value
    table.to_csv(output / f'{prefix}_predictions_{tag}.csv', index=False, encoding='utf-8-sig')
    scores, records = [], []
    for battery, rows in table.groupby('battery', sort=False):
        valid = np.isfinite(rows.true_SOH) & (rows.true_SOH > 0)
        error = (rows.predicted_SOH[valid] - rows.true_SOH[valid]).to_numpy() * 100
        scores.append(dict(**metadata, battery=battery, samples=len(rows), labeled_samples=len(error),
                           MAE_percentage_points=np.mean(np.abs(error)),
                           RMSE_percentage_points=np.sqrt(np.mean(error**2))))
        error = error[np.isfinite(error)]
        if error.size:
            records.append(dict(battery=battery, samples=len(error),
                                mean_error_percentage_points=float(error.mean()),
                                std_error_percentage_points=float(error.std()),
                                MAE_percentage_points=float(np.abs(error).mean()),
                                RMSE_percentage_points=float(np.sqrt(np.mean(error ** 2)))))
    if records:
        pd.DataFrame(records).to_csv(output / f'{prefix}_error_statistics_{tag}.csv',
                                     index=False, encoding='utf-8-sig')
    scores = pd.DataFrame(scores)
    scores.to_csv(output / f'{prefix}_metrics_{tag}.csv', index=False)
    print(scores.to_string(index=False), flush=True)
    return scores


# 按需加载电池，按容量峰值裁剪自采数据并保留原循环编号。
def load_batteries(requested_batteries):
    dataset_batteries = {
        'MIT': [name for name in requested_batteries if not name.startswith('self_c')],
        'self': [name for name in requested_batteries if name.startswith('self_c')],
    }
    bat_dict = {}
    for dataset_name, names in dataset_batteries.items():
        if not names:
            continue
        data_path = cfg.DATA_PATHS[dataset_name]
        print(f'加载 {dataset_name}: {data_path}；选择电池 {names}', flush=True)
        if not Path(data_path).is_file():
            raise FileNotFoundError(f'缺少 {data_path}，请按 README.md 中的数据格式准备文件。')
        with open(data_path, 'rb') as stream:
            dataset = pickle.load(stream)
        missing = [name for name in names if name not in dataset]
        if missing:
            raise KeyError(f'{dataset_name} 中找不到电池 {missing}；可用编号：{list(dataset)}')
        for name in names:
            bat_dict[name] = dataset[name]
        del dataset
    # 沿用前两圈和末圈裁剪；自采电池再截去自身容量峰值之前的循环。

    for battery_name, cell in bat_dict.items():
        keys = sorted_cycle_keys(cell)
        if len(keys) <= 3:
            raise ValueError(f'{battery_name} 循环数不足，无法去掉前两个和最后一个循环。')
        start, stop = 2, len(keys) - 1
        if battery_name.startswith('self_c'):
            start, stop, peak_capacity = peak_capacity_window(cell, keys)
            cell['peak_soh_reference'] = {
                'cycle': int(keys[start]), 'charge_capacity_Ah': peak_capacity,
            }
        kept_keys = keys[start:stop]
        trimmed_summary = {}
        for field, value in cell['summary'].items():
            values = np.asarray(value).ravel()
            if len(values) != len(keys):
                raise ValueError(f'{battery_name} 的 summary.{field} 与循环数不对应。')
            trimmed_summary[field] = values[start:stop].copy()
        cell['cycles'] = {key: cell['cycles'][key] for key in kept_keys}
        cell['summary'] = trimmed_summary
        print(f'{battery_name}: {len(keys)} -> {len(kept_keys)} 个循环，'
              f'保留原循环号 {kept_keys[0]}—{kept_keys[-1]}', flush=True)
    return bat_dict


# 独立完成一折训练并保存模型和数值结果。
def run_group(number_source_list, number_target_list, output, cells):
    seed = cfg.RANDOM_SEED
    parameter_values = cfg.experiment_config(number_source_list, number_target_list)
    tag = cfg.output_tag(number_source_list, number_target_list)
    if set(number_source_list) & set(number_target_list):
        raise ValueError('源域和目标域不能重叠。')
    if not number_source_list or not number_target_list:
        raise ValueError('源电池与目标电池列表不能为空。')
    if len(set(number_target_list)) != len(number_target_list):
        raise ValueError('目标电池列表存在重复。')
    if cfg.GRAPH_WINDOW_SIZE < 2 or cfg.GRAPH_WINDOW_STRIDE < 1 or cfg.INPUT_DIM != 3 or cfg.EPOCHS < 1:
        raise ValueError('要求 window>=2、stride>=1、input_dim=3、epochs>=1。')
    output.mkdir(parents=True, exist_ok=True)
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    bat_dict = {name: cells[name] for name in number_source_list + number_target_list}
    parameter_values['self_peak_soh_references'] = {
        name: cell['peak_soh_reference'] for name, cell in bat_dict.items()
        if 'peak_soh_reference' in cell
    }
    with (output / f'config_{tag}.json').open('w', encoding='utf-8') as stream:
        json.dump(parameter_values, stream, ensure_ascii=False, indent=2)

    source, source_rejected = extract_features(bat_dict, number_source_list, with_labels=True)
    target, target_rejected = extract_features(bat_dict, number_target_list, with_labels=False)

    source.to_csv(output / f'source_ic_features_{tag}.csv', index=False, encoding='utf-8-sig')
    target.to_csv(output / f'target_ic_features_{tag}.csv', index=False, encoding='utf-8-sig')
    rejected_cycles = pd.concat([source_rejected, target_rejected])
    rejected_cycles.to_csv(output / f'rejected_cycles_{tag}.csv', index=False, encoding='utf-8-sig')

    # JDA 特征适应

    source_features = source[cfg.FEATURES]
    target_features = target[cfg.FEATURES]
    source_soh = source['SOH'].to_numpy()
    zs, zt, state, history, pseudo = fit_jda(source_features, target_features, source_soh)

    np.savez(output / f'adaptation_state_{tag}.npz', **state)
    history.to_csv(output / f'jda_history_{tag}.csv', index=False)
    target_pseudo = target.copy()
    target_pseudo['pseudo_SOH'] = pseudo
    target_pseudo.to_csv(output / f'target_pseudo_soh_{tag}.csv', index=False, encoding='utf-8-sig')

    # 构建源域图和目标域图

    source_graphs, source_ends = make_graphs(source, zs)
    target_graphs, target_ends = make_graphs(target, zt)
    source_window_features = zs[source_ends]
    target_window_features = zt[target_ends]
    metric_sigma = float(state['metric_sigma'])

    # 不做 KMM，所有源域窗口权重为 1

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
    }
    weights = source.loc[source_ends, ['battery', 'cycle', 'SOH']].copy()
    weights['sample_weight'] = 1.0
    weights['graph_id'] = np.arange(len(weights))
    weights.to_csv(output / f'source_window_weights_{tag}.csv', index=False, encoding='utf-8-sig')

    for domain, frame, coords in [('source', source, zs), ('target', target, zt)]:
        latent = frame[['battery', 'cycle']].copy()
        latent[['Feature_1', 'Feature_2', 'Feature_3']] = coords
        latent.to_csv(output / f'{domain}_latent_features_{tag}.csv', index=False, encoding='utf-8-sig')
    diagnostics['jda_converged'] = bool(state['converged'])
    diagnostics['method'] = cfg.METHOD
    diagnostics['comparison_note'] = 'MMD describes each feature space; no-DA and JDA use different spaces.'
    with (output / f'adaptation_diagnostics_{tag}.json').open('w', encoding='utf-8') as stream:
        json.dump(diagnostics, stream, ensure_ascii=False, indent=2)

    adaptation_metrics = pd.DataFrame([{
        'method': cfg.METHOD,
        'seed': seed,
        'MMD_before_weighting': diagnostics['MMD_before'],
        'MMD_after_weighting': diagnostics['MMD_after'],
        'ESS': diagnostics['ESS'],
        'N_source': len(source_graphs),
        'N_target': len(target_graphs),
    }])
    adaptation_metrics.to_csv(output / f'adaptation_metrics_{tag}.csv', index=False)
    feature_reports(source, output, tag)
    if not cfg.RUN_TRAINING:
        return

    model, history = train_model(source_graphs, device)
    history.to_csv(output / f'training_history_{tag}.csv', index=False)
    torch.save({
        'model_state': model.state_dict(),
        'config': parameter_values,
        'adaptation': {k: v.tolist() if isinstance(v, np.ndarray) else v for k, v in state.items()},
        'feature_names': cfg.FEATURES,
    }, output / f'model_{tag}.pth')
    scores = evaluate(model, target_graphs, target, target_ends, bat_dict, output, tag, device, seed)
    print(f'结果已保存：{output}', flush=True)
    return scores


def folds():
    for group, ids in enumerate(cfg.CV_GROUPS, 1):
        names = [f'self_c{i}' for i in ids]
        for target in names:
            yield group, [name for name in names if name != target], target


def main():
    tasks = list(folds())
    names = [target for _, _, target in tasks]
    if len(names) != len(set(names)) or any(not source for _, source, _ in tasks):
        raise ValueError('每组至少需要两块电池，电池编号不能重复。')
    root = cfg.RESULTS / 'Selfdata_CV' / f'seed_{cfg.RANDOM_SEED}'
    cells = load_batteries(names)
    rows = []
    with threadpool_limits(limits=2):
        for i, (group, source, target) in enumerate(tasks, 1):
            print(f'[{i}/{len(tasks)}] {source} -> {target}', flush=True)
            scores = run_group(source, [target], root / target, cells)
            if scores is not None:
                rows.append(scores.assign(group=group, source='+'.join(source)))
    if rows:
        table = pd.concat(rows, ignore_index=True)
        table.to_csv(root / 'per_battery.csv', index=False)
        metrics = ['MAE_percentage_points', 'RMSE_percentage_points']
        summary = table.groupby('group')[metrics].mean()
        summary.loc['all'] = table[metrics].mean()
        summary.to_csv(root / 'summary.csv')
        print(summary)


if __name__ == '__main__':
    main()
