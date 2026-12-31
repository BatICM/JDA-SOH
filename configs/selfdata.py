"""自采数据组内留一 JDA 训练参数。"""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
METHOD = 'JDA'
RESULTS = ROOT / 'results'
DATA_PATHS = {
    'self': str(ROOT / 'data' / 'self_data_merged.pkl'),
    'MIT': str(ROOT / 'data' / 'batch123_merged.pkl'),
}

# 各组内轮流留出一块目标电池
CV_GROUPS = ((0, 2, 6), (1, 4, 8), (3, 5, 7))

# 特征提取与容量基准
VOLTAGE_RANGE = (3.31, 3.41)  # 首次上穿电压区间，单位 V
DV = 0.002  # 电压网格间隔，单位 V
SMOOTH_WINDOW = 9  # IC 平滑窗口，奇数
MIN_CURRENT = 0.05  # 有效充电电流阈值
REFERENCE_CYCLE = 50  # MIT 沿用原第 50 圈；自采电池用各自容量峰值圈。
SOH_TRAIN_LABEL_WINDOW = 21  # 仅自采源域训练标签：居中滑动平均（圈），1 表示关闭。
IC_TIME_UNIT = 'min'  # 当前数据 t 为分钟；I 按安培直接积分
SKIP_INITIAL_CYCLES = 0
FEATURES = ['IC_peak', 'IC_area', 'deltaQ', 'IC_slope', 'delta_t']

# 图窗口与域适配
GRAPH_WINDOW_SIZE = 5  # 每个图包含的连续循环数
GRAPH_WINDOW_STRIDE = 1  # 滑动窗口步长
INPUT_DIM = 3  # 三组统一使用 3 维输入
SOH_BINS = 4  # 源 SOH 分箱数
JDA_REGULARIZATION = 0.1
JDA_MAX_ITER = 500  # 伪标签分组稳定则提前停止，否则使用最后一次投影
NEIGHBORS = 5

# 网络和训练
GCN_CHANNELS = (80, 40)
LSTM_HIDDEN = 10
LR_STEP = 30
LR_GAMMA = 0.5
TRAIN_BATCH_SIZE = 16
EPOCHS = 100
LEARNING_RATE = 0.00035
WEIGHT_DECAY = 0.0001
MONOTONIC_COEFFICIENT = 0.1  # 仅控制单调性指标的记录，不计入损失。
MONOTONIC_MARGIN = 0.002
L1_COEFFICIENT = 0.0015
RANDOM_SEED = 42
MAX_CYCLES_PER_BATTERY = 0  # 0 表示使用所有循环；仅手动测试时设为小值
MAX_BATCHES = 0  # 0 表示训练所有批次；仅手动测试时设为小值
RUN_TRAINING = True  # False 时只提取特征并完成域适配


def output_tag(source, target):
    tag = f"src_{'-'.join(source)}__tgt_{'-'.join(target)}"
    return tag


def experiment_config(source, target):
    """记录当前训练使用的分组、数据路径和模型参数。"""
    return {
        'method': METHOD,
        'protocol': ('offline_domain_adaptation_with_target_capacity_based_crop'
                     if any(name.startswith('self_c') for name in target)
                     else 'offline_unsupervised_domain_adaptation'),
        'target_capacity_used_for_cycle_selection': any(
            name.startswith('self_c') for name in target),
        'data_paths': DATA_PATHS,
        'source_batteries': source,
        'target_batteries': target,
        'voltage_range': VOLTAGE_RANGE,
        'dv': DV,
        'smooth_window': SMOOTH_WINDOW,
        'min_current': MIN_CURRENT,
        'initial_capacity_reference_cycle': (None if any(name.startswith('self_c') for name in
            source + target) else REFERENCE_CYCLE),
        'mit_reference_cycle': REFERENCE_CYCLE,
        'initial_capacity_definition': 'self_peak_QC_after_head_tail_trim;MIT_QC_at_original_reference_cycle',
        'soh_capacity_source': 'summary.QC',
        'soh_train_label_smoothing': {
            'method': 'centered_moving_average', 'window_cycles': SOH_TRAIN_LABEL_WINDOW,
            'scope': 'self_source_only',
        },
        'target_evaluation_soh': 'unsmoothed',
        'ic_time_unit': IC_TIME_UNIT,
        'ic_current_unit': 'A',
        'deltaQ_definition': 'integral_I_dt_from_V_low_to_IC_peak_Ah',
        'skip_initial_cycles': SKIP_INITIAL_CYCLES,
        'window': GRAPH_WINDOW_SIZE,
        'stride': GRAPH_WINDOW_STRIDE,
        'input_dim': INPUT_DIM,
        'soh_bins': SOH_BINS,
        'jda_regularization': JDA_REGULARIZATION,
        'jda_iterations': JDA_MAX_ITER,
        'neighbors': NEIGHBORS,
        'gcn_channels': GCN_CHANNELS, 'lstm_hidden': LSTM_HIDDEN,
        'lr_step': LR_STEP, 'lr_gamma': LR_GAMMA,
        'batch_size': TRAIN_BATCH_SIZE,
        'epochs': EPOCHS,
        'learning_rate': LEARNING_RATE,
        'weight_decay': WEIGHT_DECAY,
        'monotonic_coefficient': MONOTONIC_COEFFICIENT,
        'monotonic_margin': MONOTONIC_MARGIN,
        'l1_coefficient': L1_COEFFICIENT,
        'seed': RANDOM_SEED,
        'max_cycles_per_battery': MAX_CYCLES_PER_BATTERY,
        'max_batches': MAX_BATCHES,
    }
