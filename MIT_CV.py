"""MIT 三批次留一工况验证。每次从头训练所有折，只汇总本次结果。"""
import os
import sys
from pathlib import Path
from configs import mit_cv as cfg
import pickle
import random
import warnings

conda_bin = Path(sys.prefix) / 'Library' / 'bin'
dll_handle = os.add_dll_directory(str(conda_bin)) if os.name == 'nt' and conda_bin.is_dir() else None

import numpy as np
import pandas as pd
from scipy.linalg import eigh
from scipy.signal import savgol_filter
from sklearn.preprocessing import StandardScaler
from sklearn.neighbors import KNeighborsRegressor
from threadpoolctl import threadpool_limits
import torch
import torch.nn as nn
from torch_geometric.nn import GCNConv
from torch_geometric.data import Data
from torch_geometric.loader import DataLoader


# 统一工况名称，合并带有旧后缀的同名工况。
def policy_name(name):
    suffix = '-newstructure'
    return name[:-len(suffix)] if name.endswith(suffix) else name


def build_folds(strategies):
    """每折留出同批次一种工况，其余电池全部进入源域。"""
    by_batch = {batch: {} for batch in cfg.BATCHES}
    seen = set()
    for name, batteries in strategies.items():
        for battery in batteries:
            batch, sep, number = battery.partition('c')
            if batch not in by_batch or not sep or not number.isdigit() or battery in seen:
                raise ValueError(f'策略表存在无效或重复的电池编号：{battery}')
            seen.add(battery)
            by_batch[batch].setdefault(policy_name(name), []).append(battery)
    folds = []
    for batch, policies in by_batch.items():
        if len(policies) < 2:
            raise ValueError(f'{batch} 至少需要两种工况。')
        all_batteries = {b for cells in policies.values() for b in cells}
        for i, (policy, targets) in enumerate(policies.items(), 1):
            sources = all_batteries - set(targets)
            if not sources:
                raise ValueError(f'{batch} 没有可用的其他工况作为源域。')
            folds.append(dict(
                fold_id=f'{batch}_p{i:02d}', batch=batch, target_policy=policy,
                source_batteries=sorted(sources, key=lambda b: int(b.split('c')[1])),
                target_batteries=sorted(targets, key=lambda b: int(b.split('c')[1]))))
    return folds



# IC 特征与域适应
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


# 按数值排列并检查循环编号。
def sorted_cycle_keys(cell):
    keys = sorted(cell['cycles'], key=lambda key: int(key))
    if len(set(map(int, keys))) != len(keys):
        raise ValueError('循环编号转换为整数后存在重复。')
    return keys


def label_map(cell):
    """按排序后位置对应整循环充电容量 QC，避免 cycle 从 0/1 开始的错位。"""
    keys = sorted_cycle_keys(cell)
    qc = np.asarray(cell['summary']['QC'], dtype=float).ravel()
    if len(qc) != len(keys):
        raise ValueError('summary.QC 与 cycles 数量不同，需先确认对应关系。')
    if not np.isfinite(cfg.INITIAL_CAPACITY_AH) or cfg.INITIAL_CAPACITY_AH <= 0:
        raise ValueError('初始容量必须为有限正数。')
    return {int(key): float(value / cfg.INITIAL_CAPACITY_AH) for key, value in zip(keys, qc)}


def filter_soh_labels(raw_labels, settings):
    """逐电池检测异常，短段插值须有前后有效且连续的循环。"""
    cycles = np.array(list(raw_labels), dtype=int)
    raw = np.array(list(raw_labels.values()), dtype=float)
    raw_valid = np.isfinite(raw) & (raw > 0)
    above_limit = raw_valid & (raw > settings['max_soh'])
    within_limit = raw_valid & ~above_limit
    baseline = np.where(within_limit, raw, np.nan)
    outlier = above_limit.copy()

    half_window = settings['half_window_cycles']
    left = np.searchsorted(cycles, cycles - half_window)
    right = np.searchsorted(cycles, cycles + half_window, side='right')
    for index in np.flatnonzero(within_limit):
        neighbors = np.concatenate((baseline[left[index]:index], baseline[index + 1:right[index]]))
        neighbors = neighbors[np.isfinite(neighbors)]
        if len(neighbors) < settings['min_neighbors']:
            continue
        median = np.median(neighbors)
        mad = np.median(np.abs(neighbors - median))
        threshold = max(settings['min_deviation'], settings['mad_multiplier'] * 1.4826 * mad)
        outlier[index] = abs(raw[index] - median) > threshold

    filtered = np.where(raw_valid & ~outlier, raw, np.nan)
    status = np.full(len(raw), 'unchanged', dtype=object)
    status[~raw_valid] = 'invalid_raw'
    status[outlier] = 'excluded_outlier'
    indices = np.flatnonzero(outlier)
    if len(indices):
        breaks = np.flatnonzero(np.diff(indices) > 1) + 1
        for span in np.split(indices, breaks):
            if len(span) > settings['max_interpolated_cycles']:
                continue
            before, after = span[0] - 1, span[-1] + 1
            if before < 0 or after >= len(raw):
                continue
            if cycles[after] - cycles[before] != len(span) + 1:
                continue
            if not np.isfinite(filtered[[before, after]]).all():
                continue
            filtered[span] = np.interp(cycles[span], cycles[[before, after]], filtered[[before, after]])
            status[span] = 'interpolated_outlier'

    return dict(zip(cycles, filtered)), dict(zip(cycles, status))


def extract_features(batteries, names):
    """每块电池仅计算一次无标签 IC 特征，不读取真实容量。"""
    features = {}
    for name in names:
        cell = batteries[name]
        rows = []
        keys = sorted_cycle_keys(cell)[cfg.SKIP_INITIAL_CYCLES:]
        for key in keys:
            cycle = int(key)
            try:
                curve = first_crossing_ic(cell['cycles'][key], cfg.VOLTAGE_RANGE,
                                          cfg.DV, cfg.SMOOTH_WINDOW, cfg.MIN_CURRENT)
                v, ic = curve['voltage'], curve['ic']
                peak = int(np.argmax(ic))
                vc = v - v.mean()
                row = dict(battery=name, cycle=cycle, IC_peak=ic[peak],
                           IC_area=np.trapz(ic, v),
                           deltaQ=curve['capacity'][peak] - curve['capacity'][0],
                           IC_slope=vc @ (ic - ic.mean()) / (vc @ vc),
                           delta_t=np.ptp(curve['crossing_time']),
                           peak_at_boundary=peak in (0, len(v)-1))
                if not np.isfinite([row[f] for f in cfg.FEATURES]).all():
                    raise ValueError('特征含非有限值。')
                rows.append(row)
            except (ValueError, KeyError):
                continue
        print(f'{name}: {len(rows)}/{len(keys)} 个循环特征有效', flush=True)
        if not rows:
            raise ValueError(f'{name} 没有有效特征，请检查电压区间及数据字段。')
        features[name] = pd.DataFrame(rows)
    return features


def source_frame(batteries, features, names):
    """只为当前折的源电池附加滤波标签，保留原始循环编号。"""
    frames = []
    for name in names:
        labels, _ = filter_soh_labels(label_map(batteries[name]), cfg.SOH_FILTER)
        frame = features[name]
        soh = frame.cycle.map(labels)
        valid = np.isfinite(soh) & (soh > 0)
        if not valid.any():
            raise ValueError(f'{name} 没有有效的源域标签。')
        frames.append(frame.assign(SOH=soh).loc[valid])
    return pd.concat(frames, ignore_index=True)


# 迭代更新 JDA 投影和目标域伪标签。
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
    edges = np.unique(np.quantile(y_source, np.linspace(0, 1, cfg.SOH_BINS+1)[1:-1]))
    classes = np.digitize(y_source, edges)
    if len(np.unique(classes)) < 2:
        raise ValueError('源 SOH 不能划分成两个非空健康区间。')
    # 根据源域近邻估计目标 SOH。
    def pseudo(a, b):
        return KNeighborsRegressor(n_neighbors=min(cfg.NEIGHBORS, ns),
                                   weights='distance').fit(a, y_source).predict(b)
    target_classes = np.digitize(pseudo(xs, xt), edges)
    covariance = xc.T @ xc / (len(xc)-1)
    denominator = covariance + 1e-9 * np.eye(xc.shape[1])
    converged = False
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
        target_classes = updated
        if change == 0:
            converged = True
            break
    if not converged:
        warnings.warn('JDA 达到迭代上限，伪标签仍变化；使用最后一次投影，并记录未收敛状态。')
    state = dict(scaler_mean=scaler.mean_, scaler_scale=scaler.scale_, center=center,
                 projection=projection, bin_edges=edges, converged=converged)
    return z[:ns], z[ns:], state


# 每块电池独立构建连续循环窗口图。
def make_graphs(frame, coordinates):
    graphs, endpoints = [], []
    edge = torch.tensor([[j, j+1] for j in range(cfg.GRAPH_WINDOW_SIZE-1)] +
                        [[j+1, j] for j in range(cfg.GRAPH_WINDOW_SIZE-1)], dtype=torch.long).T.contiguous()
    for _, group in frame.groupby('battery', sort=False):
        indices = group.index.to_numpy()
        for start in range(0, len(indices)-cfg.GRAPH_WINDOW_SIZE+1, cfg.GRAPH_WINDOW_STRIDE):
            ids = indices[start:start+cfg.GRAPH_WINDOW_SIZE]
            cycles = frame.loc[ids, 'cycle'].to_numpy()
            if not np.all(np.diff(cycles) == 1):
                continue
            last = int(ids[-1])
            graph = Data(x=torch.tensor(coordinates[ids], dtype=torch.float32), edge_index=edge,
                         y=torch.tensor([float(frame.loc[last, 'SOH']) if 'SOH' in frame else 0.]))
            graphs.append(graph)
            endpoints.append(last)
    if not graphs:
        raise ValueError('没有完整连续循环窗口。')
    return graphs, np.asarray(endpoints, dtype=int)


# 图卷积提取循环特征，LSTM 回归窗口末端的 SOH。
class GCNModel(nn.Module):
    # 初始化图卷积、LSTM 和输出层。
    def __init__(self, num_features=cfg.INPUT_DIM, window=cfg.GRAPH_WINDOW_SIZE):
        super().__init__()
        self.window = window
        first, second = cfg.GCN_CHANNELS
        self.conv1 = GCNConv(num_features, first)
        self.conv2 = GCNConv(first, second)
        self.lstm = nn.LSTM(second, cfg.LSTM_HIDDEN, batch_first=True)
        self.fc = nn.Linear(cfg.LSTM_HIDDEN, 1)

    # 预测各窗口末循环的 SOH。
    def forward(self, data):
        x = torch.relu(self.conv1(data.x, data.edge_index))
        x = torch.relu(self.conv2(x, data.edge_index))
        x, _ = self.lstm(x.reshape(-1, self.window, self.lstm.input_size))
        return self.fc(x[:, -1]).reshape(-1)


# 每折独立初始化网络，训练结束后只保存最终模型。
def train_model(source_graphs, device):
    model = GCNModel().to(device)
    train_loader = DataLoader(source_graphs, batch_size=cfg.TRAIN_BATCH_SIZE,
                              shuffle=True)

    # 定义优化器和学习率调整器
    optimizer = torch.optim.Adam(model.parameters(), lr=cfg.LEARNING_RATE, weight_decay=cfg.WEIGHT_DECAY)
    scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=cfg.LR_STEP, gamma=cfg.LR_GAMMA)

    for epoch in range(cfg.EPOCHS):
        model.train()
        total_loss = 0.0
        sample_count = 0
        for batch in train_loader:
            batch = batch.to(device)
            optimizer.zero_grad()
            prediction = model(batch)

            regression_loss = (prediction - batch.y).abs().mean()
            l1_loss = sum(param.abs().sum() for param in model.parameters())
            loss = regression_loss + cfg.L1_COEFFICIENT * l1_loss

            loss.backward()
            optimizer.step()

            batch_size = len(prediction)
            total_loss += loss.item() * batch_size
            sample_count += batch_size
        scheduler.step()
        print(f'Epoch {epoch + 1}/{cfg.EPOCHS}  Loss {total_loss / sample_count:.6f}', flush=True)
    return model


# 保存模型参数、实验设置和投影状态。
def save_model(model, state, config, output, tag):
    adaptation_state = {}
    for name, value in state.items():
        if isinstance(value, np.ndarray):
            adaptation_state[name] = value.tolist()
        else:
            adaptation_state[name] = value

    model_data = {
        'model_state': model.state_dict(),
        'config': config,
        'adaptation': adaptation_state,
        'feature_names': cfg.FEATURES,
    }
    torch.save(model_data, output / f'model_{tag}.pth')


# 完成预测后读取真实标签并记录滤波状态。
def predict_target(model, target_graphs, target, target_ends, batteries, device,
                   method, output, tag, soh_filter=None):
    test_loader = DataLoader(target_graphs, batch_size=cfg.TRAIN_BATCH_SIZE, shuffle=False)
    predictions_test = []

    model.eval()
    with torch.no_grad():
        for data in test_loader:
            data = data.to(device)
            prediction = model(data)
            predictions_test.extend(prediction.cpu().numpy())

    predictions_test = np.array(predictions_test)
    target_results = target.loc[target_ends, ['battery', 'cycle']].reset_index(drop=True)
    target_results['predicted_SOH'] = predictions_test

    # 目标域 SOH 仅在所有预测完成后读取和滤波，用于评估。
    raw_labels = {battery: label_map(batteries[battery])
                  for battery in target_results['battery'].unique()}
    pairs = list(zip(target_results['battery'], target_results['cycle']))
    if soh_filter is not None:
        filtered, status = {}, {}
        for battery, labels in raw_labels.items():
            filtered[battery], status[battery] = filter_soh_labels(labels, soh_filter)
        target_results['true_SOH'] = [filtered[battery][cycle] for battery, cycle in pairs]
        target_results['raw_true_SOH'] = [raw_labels[battery][cycle] for battery, cycle in pairs]
        target_results['soh_filter_status'] = [status[battery][cycle] for battery, cycle in pairs]
    else:
        target_results['true_SOH'] = [raw_labels[battery][cycle] for battery, cycle in pairs]
    target_results['method'] = method
    target_results['seed'] = cfg.RANDOM_SEED
    target_results.to_csv(output / f'target_predictions_{tag}.csv', index=False, encoding='utf-8-sig')
    return target_results


# 按目标电池计算 MAE 和 RMSE，单位为百分点。
def score_target(target_results, method, output, tag):
    target_scores = []
    filtered = 'soh_filter_status' in target_results

    for battery, battery_results in target_results.groupby('battery', sort=False):
        actual_values = battery_results['true_SOH'].to_numpy()
        predictions = battery_results['predicted_SOH'].to_numpy()

        valid = np.isfinite(actual_values) & (actual_values > 0)
        error_test = (predictions[valid] - actual_values[valid]) * 100
        abs_error_test = np.abs(error_test)
        MAE = np.mean(abs_error_test) if len(error_test) else np.nan
        RMSE = np.sqrt(np.mean(error_test ** 2)) if len(error_test) else np.nan

        target_scores.append({
            'method': method,
            'seed': cfg.RANDOM_SEED,
            'battery': battery,
            'samples': len(battery_results),
            'labeled_samples': int(valid.sum()),
            'MAE_percentage_points': MAE,
            'RMSE_percentage_points': RMSE,
        })

        if filtered:
            status = battery_results['soh_filter_status']
            target_scores[-1]['interpolated_SOH_samples'] = int((status == 'interpolated_outlier').sum())
            target_scores[-1]['excluded_SOH_outliers'] = int((status == 'excluded_outlier').sum())

    target_scores = pd.DataFrame(target_scores)
    target_scores.to_csv(output / f'target_metrics_{tag}.csv', index=False)
    print(target_scores.to_string(index=False), flush=True)
    return target_scores


def run_fold(fold, batteries, features, device):
    """同批次其余工况用于训练，留出工况的真实标签只用于预测后评价。"""
    tag = fold['fold_id']
    output = cfg.RESULTS / tag
    output.mkdir(parents=True, exist_ok=True)
    random.seed(cfg.RANDOM_SEED)
    np.random.seed(cfg.RANDOM_SEED)
    torch.manual_seed(cfg.RANDOM_SEED)
    source = source_frame(batteries, features, fold['source_batteries'])
    target = pd.concat([features[b] for b in fold['target_batteries']], ignore_index=True)
    zs, zt, state = fit_jda(source[cfg.FEATURES], target[cfg.FEATURES], source.SOH.to_numpy())
    source_graphs, _ = make_graphs(source, zs)
    target_graphs, ends = make_graphs(target, zt)
    model = train_model(source_graphs, device)
    settings = {k.lower(): v for k, v in vars(cfg).items() if k.isupper()
                and k not in ('STRATEGIES', 'ROOT', 'RESULTS', 'DATA_PATH')}
    settings.update(fold, method='JDA', data_path=str(cfg.DATA_PATH))
    save_model(model, state, settings, output, tag)
    predictions = predict_target(model, target_graphs, target, ends, batteries, device,
                                 'JDA', output, tag, cfg.SOH_FILTER)
    scores = score_target(predictions, 'JDA', output, tag)
    expected = set(fold['target_batteries'])
    actual = set(scores.loc[scores.labeled_samples > 0, 'battery'])
    if actual != expected:
        raise ValueError(f'{tag} 缺少有效评价 {expected - actual}')
    return scores.assign(batch=fold['batch'], fold_id=tag, policy=fold['target_policy'],
                         jda_converged=state['converged'])


def summarize(scores):
    """先按电池、再按折分别计算等权平均，单位为 SOH 百分点。"""
    metrics = ['MAE_percentage_points', 'RMSE_percentage_points']
    rows = []
    for batch in (*cfg.BATCHES, 'all'):
        cells = scores if batch == 'all' else scores[scores.batch == batch]
        folds = cells.groupby('fold_id')[metrics].mean()
        rows.append(dict(batch=batch, folds=len(folds), batteries=len(cells),
                         **folds.mean().add_prefix('fold_macro_').to_dict(),
                         **cells[metrics].mean().add_prefix('battery_macro_').to_dict()))
    return pd.DataFrame(rows)


def main():
    folds = build_folds(cfg.STRATEGIES)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f'{len(folds)} 折，设备 {device}，加载 {cfg.DATA_PATH}', flush=True)
    with cfg.DATA_PATH.open('rb') as stream:
        batteries = pickle.load(stream)
    scores = []
    with threadpool_limits(limits=2):
        names = [b for fold in folds for b in fold['target_batteries']]
        features = extract_features(batteries, names)
        for i, fold in enumerate(folds, 1):
            print(f"[{i}/{len(folds)}] {fold['fold_id']} {fold['target_policy']}", flush=True)
            scores.append(run_fold(fold, batteries, features, device))
    summary = summarize(pd.concat(scores, ignore_index=True))
    summary.to_csv(cfg.RESULTS / 'summary.csv', index=False)
    print(summary.to_string(index=False))


if __name__ == '__main__':
    main()
