"""四组 JDA 实验的公共参数。修改后重新运行相应脚本。"""
from pathlib import Path

# 每行依次为组号、源域电池列表、目标域电池列表。
GROUPS = {
    'A': (['b2c22', 'b2c23'], ['b2c25']),
    'B': (['b2c26', 'b2c29'], ['b2c31']),
    'C': (['b2c20', 'b2c21'], ['b2c26']),
    'D': (['b2c27', 'b2c24'], ['b2c23']),
}
RUN_GROUPS = ('A', 'B', 'C', 'D')  # 只跑 A 组时改为 ('A',)

# 数据文件及结果目录
METHOD = 'JDA'
ROOT = Path(__file__).resolve().parents[1]
DATA_PATH = str(ROOT / 'data' / 'batch123_merged.pkl')
RESULTS = ROOT / 'results' / 'MIT_main'
new_test_batteries = []  # 未参与适应的新电池，没有则保留空列表


# IC 特征提取
VOLTAGE_RANGE = (3.31, 3.41)  # 首次上穿电压区间，单位 V
DV = 0.002  # 电压网格间隔，单位 V
SMOOTH_WINDOW = 9  # IC 平滑窗口，奇数
MIN_CURRENT = 0.05  # 有效充电电流阈值
INITIAL_CAPACITY_AH = 1.1  # 所有电池统一使用的初始容量，单位 Ah
IC_TIME_UNIT = 'min'  # 当前数据 t 为分钟；I 按安培直接积分
SKIP_INITIAL_CYCLES = 0
FEATURES = ['IC_peak', 'IC_area', 'deltaQ', 'IC_slope', 'delta_t']

# 图窗口和 JDA 适配
GRAPH_WINDOW_SIZE = 5  # 每个图包含的连续循环数
GRAPH_WINDOW_STRIDE = 1  # 滑动窗口步长
INPUT_DIM = 3  # 四组统一使用 3 维输入
SOH_BINS = 4  # 源 SOH 分箱数
JDA_REGULARIZATION = 0.1
JDA_MAX_ITER = 500  # 伪标签分组稳定则提前停止，否则使用最后一次投影
NEIGHBORS = 5
MMD_BLOCK_SIZE = 1024  # 诊断核矩阵按块累加，约 8 MiB/块
MMD_SIGMA_MAX_SAMPLES = 4096  # 大样本只抽取部分 PCA 特征估计诊断带宽

# GCN-LSTM 与训练
GCN_CHANNELS = (80, 40)
LSTM_HIDDEN = 10
LR_STEP = 30
LR_GAMMA = 0.5
TRAIN_BATCH_SIZE = 16
EPOCHS = 100
LEARNING_RATE = 0.00035
WEIGHT_DECAY = 0.0001
MONOTONIC_COEFFICIENT = 0.1  # 非零时记录单调性指标，不计入训练损失
MONOTONIC_MARGIN = 0.002
L1_COEFFICIENT = 1e-05
RANDOM_SEED = 42
MAX_CYCLES_PER_BATTERY = 0  # 0 表示使用所有循环；仅手动测试时设为小值
MAX_BATCHES = 0  # 0 表示训练所有批次；仅手动测试时设为小值
RUN_TRAINING = True  # False：只做特征处理和分布适配

# 四联图始终读取全部分组，RUN_GROUPS 仅控制本次训练。
FIGSIZE = (8.9, 5.7)
DPI = 400
FONT = 'Times New Roman'
FONT_SIZE = 11.5
NEGATIVE, POSITIVE = '#f17868', '#38a6a6'
TRUE_COLOR, PRED_COLOR = '#182638', '#285a88'


def experiment_config(group):
    """将本组实际使用的参数写入模型和 JSON 所需的字典。"""
    
    number_source_list, number_target_list = GROUPS[group]
    return {
        'group': group,
        'method': METHOD,
        'protocol': 'offline_unsupervised_domain_adaptation',
        'data_path': DATA_PATH,
        'source_batteries': number_source_list,
        'target_batteries': number_target_list,
        'new_batteries': new_test_batteries,
        'voltage_range': VOLTAGE_RANGE,
        'dv': DV,
        'smooth_window': SMOOTH_WINDOW,
        'min_current': MIN_CURRENT,
        'initial_capacity_Ah': INITIAL_CAPACITY_AH,
        'soh_capacity_source': 'summary.QC',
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
        'gcn_channels': GCN_CHANNELS,
        'lstm_hidden': LSTM_HIDDEN,
        'lr_step': LR_STEP,
        'lr_gamma': LR_GAMMA,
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
