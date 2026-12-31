"""MIT 批内留一充电工况验证。每次只用同一批次的其他工况训练。"""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA_PATH = ROOT / 'data' / 'batch123_merged.pkl'
RESULTS = ROOT / 'results' / 'MIT_CV'
# 每次运行依次遍历三个批次，批次之间不混用电池。
EPOCHS = 100
BATCHES = ('b1', 'b2', 'b3')

# 特征提取与 SOH 滤波。保留原始标签和异常值处理记录。
VOLTAGE_RANGE = (3.31, 3.41)  # 首次上穿电压区间，单位 V
DV = 0.002  # 电压网格间隔，单位 V
SMOOTH_WINDOW = 9  # IC 平滑窗口，奇数
MIN_CURRENT = 0.05  # 有效充电电流阈值
INITIAL_CAPACITY_AH = 1.1  # 所有电池统一使用的初始容量，单位 Ah
SOH_FILTER = {
    'method': 'hampel',
    'half_window_cycles': 5,
    'min_neighbors': 5,
    'mad_multiplier': 4.5,
    'min_deviation': 0.01,  # SOH 比例，等于 1 个百分点
    'max_soh': 1.02,  # 本数据集的 QC / 1.1 Ah 异常高值筛查界限
    'max_interpolated_cycles': 3,
}
IC_TIME_UNIT = 'min'  # 当前数据 t 为分钟；I 按安培直接积分
SKIP_INITIAL_CYCLES = 0
FEATURES = ['IC_peak', 'IC_area', 'deltaQ', 'IC_slope', 'delta_t']

# 图窗口与域适配
GRAPH_WINDOW_SIZE = 5  # 每个图包含的连续循环数
GRAPH_WINDOW_STRIDE = 1  # 滑动窗口步长
INPUT_DIM = 3  # GCN-LSTM 输入维度
SOH_BINS = 4  # 源 SOH 分箱数
JDA_REGULARIZATION = 0.1
JDA_MAX_ITER = 500  # 伪标签分组稳定则提前停止，否则使用最后一次投影
NEIGHBORS = 5

# 网络、优化器及运行参数
GCN_CHANNELS = (80, 40)
LSTM_HIDDEN = 10
LR_STEP = 30
LR_GAMMA = 0.5
TRAIN_BATCH_SIZE = 16
LEARNING_RATE = 0.00035
WEIGHT_DECAY = 0.0001
L1_COEFFICIENT = 1e-05
RANDOM_SEED = 42


# MIT 数据集工况表。按原编号确定批次，折号由工况首次出现顺序决定。
STRATEGIES = {'3.6C(80%)-3.6C-newstructure': ['b1c0', 'b1c1', 'b1c2'],
 '4C(80%)-4C-newstructure': ['b1c3', 'b1c4'],
 '4.4C(80%)-4.4C-newstructure': ['b1c5'],
 '4.8C(80%)-4.8C-newstructure': ['b1c6', 'b1c7', 'b3c7', 'b3c10', 'b3c16', 'b3c45'],
 '5.4C(40%)-3.6C-newstructure': ['b1c9'],
 '5.4C(50%)-3C-newstructure': ['b1c11'],
 '5.4C(60%)-3C-newstructure': ['b1c14', 'b1c15'],
 '5.4C(60%)-3.6C-newstructure': ['b1c16', 'b1c17'],
 '5.4C(70%)-3C-newstructure': ['b1c18', 'b1c19'],
 '5.4C(80%)-5.4C-newstructure': ['b1c20', 'b1c21'],
 '6C(30%)-3.6C-newstructure': ['b1c23'],
 '6C(40%)-3C-newstructure': ['b1c24', 'b1c25'],
 '6C(40%)-3.6C-newstructure': ['b1c26', 'b1c27'],
 '6C(50%)-3C-newstructure': ['b1c28', 'b1c29'],
 '6C(50%)-3.6C-newstructure': ['b1c30', 'b1c31'],
 '6C(60%)-3C-newstructure': ['b1c32', 'b1c33'],
 '7C(30%)-3.6C-newstructure': ['b1c34', 'b1c35'],
 '7C(40%)-3C-newstructure': ['b1c36', 'b1c37'],
 '7C(40%)-3.6C-newstructure': ['b1c38', 'b1c39'],
 '8C(15%)-3.6C-newstructure': ['b1c40', 'b1c41'],
 '8C(25%)-3.6C-newstructure': ['b1c42', 'b1c43'],
 '8C(35%)-3.6C-newstructure': ['b1c44', 'b1c45'],
 '1C(4%)-6C': ['b2c0'],
 '2C(10%)-6C': ['b2c1'],
 '2C(2%)-5C': ['b2c2'],
 '2C(7%)-5.5C': ['b2c3'],
 '3.6C(22%)-5.5C': ['b2c4'],
 '3.6C(2%)-4.85C': ['b2c5'],
 '3.6C(30%)-6C': ['b2c6'],
 '3.6C(9%)-5C': ['b2c10'],
 '4C(13%)-5C': ['b2c11'],
 '4C(31%)-5': ['b2c12'],
 '4C(40%)-6C': ['b2c13'],
 '4C(4%)-4.85C': ['b2c14'],
 '4.4C(24%)-5C': ['b2c17'],
 '4.4C(47%)-5.5C': ['b2c18'],
 '4.4C(55%)-6C': ['b2c19'],
 '4.4C(8%)-4.85C': ['b2c20'],
 '4.65C(19%)-4.85C': ['b2c21'],
 '4.65C(44%)-5C': ['b2c22'],
 '4.65C(69%)-6C': ['b2c23'],
 '4.8C(80%)-4.8C': ['b2c24', 'b2c25', 'b2c26'],
 '4.9C(27%)-4.75C': ['b2c27'],
 '4.9C(61%)-4.5C': ['b2c28'],
 '4.9C(69%)-4.25C': ['b2c29'],
 '5.2C(10%)-4.75C': ['b2c30'],
 '5.2C(37%)-4.5C': ['b2c31'],
 '5.2C(50%)-4.25C': ['b2c32'],
 '5.2C(58%)-4C': ['b2c33'],
 '5.2C(66%)-3.5C': ['b2c34'],
 '5.2C(71%)-3C': ['b2c35'],
 '5.6C(25%)-4.5C': ['b2c36'],
 '5.6C(38%)-4.25C': ['b2c37'],
 '5.6C(47%)-4C': ['b2c38'],
 '5.6C(58%)-3.5C': ['b2c39'],
 '5.6C(5%)-4.75C': ['b2c40'],
 '5.6C(65%)-3C': ['b2c41'],
 '6C(20%)-4.5C': ['b2c42'],
 '6C(31%)-4.25C': ['b2c43'],
 '6C(40%)-4C': ['b2c44'],
 '6C(4%)-4.75C': ['b2c45'],
 '6C(52%)-3.5C': ['b2c46'],
 '6C(60%)-3C': ['b2c47'],
 '5C(67%)-4C-newstructure': ['b3c0', 'b3c8', 'b3c20', 'b3c24', 'b3c33', 'b3c38'],
 '5.3C(54%)-4C-newstructure': ['b3c1', 'b3c9', 'b3c17', 'b3c25', 'b3c30', 'b3c34', 'b3c39', 'b3c44'],
 '5.6C(36%)-4.3C-newstructure': ['b3c3', 'b3c5', 'b3c12', 'b3c14', 'b3c19', 'b3c27', 'b3c36', 'b3c41'],
 '5.6C(19%)-4.6C-newstructure': ['b3c4', 'b3c11', 'b3c13', 'b3c18', 'b3c26', 'b3c35', 'b3c40'],
 '3.7C(31%)-5.9C-newstructure': ['b3c6', 'b3c21', 'b3c28'],
 '5.9C(15%)-4.6C-newstructure': ['b3c15', 'b3c29'],
 '5.9C(60%)-3.1C-newstructure': ['b3c22', 'b3c31']}
