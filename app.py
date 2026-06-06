import gradio as gr
import torch
import joblib
import numpy as np
import soundfile as sf
import onnxruntime as ort
import torch.nn as nn
import torch.nn.functional as F
import pandas as pd
from pathlib import Path
import re as _re
import librosa
import librosa.display
import matplotlib

matplotlib.use("Agg")  # 保证在后台（如服务器环境）无 GUI 正常画图
import matplotlib.pyplot as plt


# ==========================================
# 1. 复制你的网络结构定义 (很重要！)
# ==========================================
# 注意：你需要把你在 Kaggle 写的 LightProtoSSM, SelectiveSSM, VectorizedMLPProbes 等类的定义贴在这里
# 只有定义了这些类，torch.load 才能成功反序列化
class VectorizedMLPProbes(nn.Module):
    def __init__(self, probe_models):
        super().__init__()
        self.valid_classes = sorted(probe_models.keys())
        V = len(self.valid_classes)
        if V == 0:
            self.weights = nn.ParameterList()
            self.biases = nn.ParameterList()
            self.n_layers = 0
            return

        sample = probe_models[self.valid_classes[0]]
        self.n_layers = len(sample.coefs_)
        self.weights = nn.ParameterList()
        self.biases = nn.ParameterList()

        for layer_idx in range(self.n_layers):
            W = np.stack([probe_models[c].coefs_[layer_idx]
                          for c in self.valid_classes], axis=0)
            b = np.stack([probe_models[c].intercepts_[layer_idx]
                          for c in self.valid_classes], axis=0)
            self.weights.append(nn.Parameter(
                torch.tensor(W, dtype=torch.float32), requires_grad=False))
            self.biases.append(nn.Parameter(
                torch.tensor(b, dtype=torch.float32), requires_grad=False))

    def forward(self, x):
        h = x
        for i in range(self.n_layers):
            h = torch.bmm(h, self.weights[i]) + self.biases[i].unsqueeze(1)
            if i < self.n_layers - 1:
                h = torch.relu(h)
        return h.squeeze(-1)


class SelectiveSSM(nn.Module):
    def __init__(self, d_model, d_state=16, d_conv=4):
        super().__init__()
        self.d_model = d_model
        self.d_state = d_state
        self.in_proj = nn.Linear(d_model, 2 * d_model, bias=False)
        self.conv1d = nn.Conv1d(
            d_model, d_model, d_conv, padding=d_conv - 1, groups=d_model
        )
        self.dt_proj = nn.Linear(d_model, d_model, bias=True)

        A = torch.arange(1, d_state + 1, dtype=torch.float32).unsqueeze(0).expand(
            d_model, -1
        )
        self.A_log = nn.Parameter(torch.log(A))
        self.D = nn.Parameter(torch.ones(d_model))
        self.B_proj = nn.Linear(d_model, d_state, bias=False)
        self.C_proj = nn.Linear(d_model, d_state, bias=False)
        self.out_proj = nn.Linear(d_model, d_model, bias=False)

    def forward(self, x):
        B_sz, T, D = x.shape
        xz = self.in_proj(x)
        x_ssm, z = xz.chunk(2, dim=-1)

        x_conv = self.conv1d(x_ssm.transpose(1, 2))[:, :, :T].transpose(1, 2)
        x_conv = F.silu(x_conv)

        dt = F.softplus(self.dt_proj(x_conv))
        A = -torch.exp(self.A_log)
        B = self.B_proj(x_conv)
        C = self.C_proj(x_conv)

        h = torch.zeros(B_sz, D, self.d_state)
        ys = []

        for t in range(T):
            dA = torch.exp(A[None] * dt[:, t, :, None])
            dB = dt[:, t, :, None] * B[:, t, None, :]
            h = h * dA + x[:, t, :, None] * dB
            ys.append((h * C[:, t, None, :]).sum(-1))

        y = torch.stack(ys, dim=1)
        return y + x * self.D[None, None, :]


class LightProtoSSM(nn.Module):
    def __init__(
            self,
            d_input=1536,
            d_model=128,
            d_state=16,
            n_classes=234,
            n_windows=12,
            dropout=0.15,
            n_sites=20,
            meta_dim=16,
            use_cross_attn=True,
            cross_attn_heads=2,
    ):
        super().__init__()

        self.n_classes = n_classes
        self.n_windows = n_windows
        self.use_cross_attn = use_cross_attn

        self.input_proj = nn.Sequential(
            nn.Linear(d_input, d_model),
            nn.LayerNorm(d_model),
            nn.GELU(),
            nn.Dropout(dropout),
        )

        self.pos_enc = nn.Parameter(torch.randn(1, n_windows, d_model) * 0.02)
        self.site_emb = nn.Embedding(n_sites, meta_dim)
        self.hour_emb = nn.Embedding(24, meta_dim)
        self.meta_proj = nn.Linear(2 * meta_dim, d_model)

        self.ssm_fwd = nn.ModuleList(
            [SelectiveSSM(d_model, d_state) for _ in range(2)]
        )
        self.ssm_bwd = nn.ModuleList(
            [SelectiveSSM(d_model, d_state) for _ in range(2)]
        )
        self.ssm_merge = nn.ModuleList(
            [nn.Linear(2 * d_model, d_model) for _ in range(2)]
        )
        self.ssm_norm = nn.ModuleList(
            [nn.LayerNorm(d_model) for _ in range(2)]
        )
        self.drop = nn.Dropout(dropout)

        if use_cross_attn:
            self.cross_attn = nn.ModuleList(
                [
                    nn.MultiheadAttention(
                        d_model,
                        num_heads=cross_attn_heads,
                        dropout=dropout,
                        batch_first=True,
                    )
                    for _ in range(2)
                ]
            )
            self.cross_norm = nn.ModuleList(
                [nn.LayerNorm(d_model) for _ in range(2)]
            )

        self.prototypes = nn.Parameter(
            torch.randn(n_classes, d_model) * 0.02
        )
        self.proto_temp = nn.Parameter(torch.tensor(5.0))
        self.class_bias = nn.Parameter(torch.zeros(n_classes))
        self.fusion_alpha = nn.Parameter(torch.zeros(n_classes))

    def init_prototypes(self, emb_tensor, labels_tensor):
        with torch.no_grad():
            h = self.input_proj(emb_tensor)
            for c in range(self.n_classes):
                mask = labels_tensor[:, c] > 0.5
                if mask.sum() > 0:
                    self.prototypes.data[c] = F.normalize(
                        h[mask].mean(0), dim=0
                    )

    def forward(self, emb, perch_logits=None, site_ids=None, hours=None):
        B, T, _ = emb.shape

        h = self.input_proj(emb) + self.pos_enc[:, :T, :]

        if site_ids is not None and hours is not None:
            meta = self.meta_proj(
                torch.cat(
                    [self.site_emb(site_ids), self.hour_emb(hours)], dim=-1
                )
            )
            h = h + meta[:, None, :]

        for i, (fwd, bwd, merge, norm) in enumerate(
                zip(
                    self.ssm_fwd,
                    self.ssm_bwd,
                    self.ssm_merge,
                    self.ssm_norm,
                )
        ):
            res = h
            h_f = fwd(h)
            h_b = bwd(h.flip(1)).flip(1)

            h = self.drop(merge(torch.cat([h_f, h_b], dim=-1)))
            h = norm(h + res)

            if self.use_cross_attn:
                attn_out, _ = self.cross_attn[i](h, h, h)
                h = self.cross_norm[i](h + attn_out)

        h_n = F.normalize(h, dim=-1)
        p_n = F.normalize(self.prototypes, dim=-1)

        sim = (
                torch.matmul(h_n, p_n.T)
                * F.softplus(self.proto_temp)
                + self.class_bias[None, None, :]
        )

        if perch_logits is not None:
            alpha = torch.sigmoid(self.fusion_alpha)[None, None, :]
            out = alpha * sim + (1 - alpha) * perch_logits
        else:
            out = sim

        return out

    def count_parameters(self):
        return sum(p.numel() for p in self.parameters() if p.requires_grad)


class ResidualSSM(nn.Module):
    def __init__(self, d_input=1536, d_scores=234,
                 d_model=64, d_state=8,
                 n_classes=234, n_windows=12,
                 dropout=0.1, n_sites=20, meta_dim=8):
        super().__init__()
        self.n_classes = n_classes

        self.input_proj = nn.Sequential(
            nn.Linear(d_input + d_scores, d_model),
            nn.LayerNorm(d_model), nn.GELU(), nn.Dropout(dropout))

        self.site_emb = nn.Embedding(n_sites, meta_dim)
        self.hour_emb = nn.Embedding(24, meta_dim)
        self.meta_proj = nn.Linear(2 * meta_dim, d_model)
        self.pos_enc = nn.Parameter(
            torch.randn(1, n_windows, d_model) * 0.02)

        self.ssm_fwd = SelectiveSSM(d_model, d_state)
        self.ssm_bwd = SelectiveSSM(d_model, d_state)
        self.ssm_merge = nn.Linear(2 * d_model, d_model)
        self.ssm_norm = nn.LayerNorm(d_model)
        self.ssm_drop = nn.Dropout(dropout)

        self.output_head = nn.Linear(d_model, n_classes)
        nn.init.zeros_(self.output_head.weight)
        nn.init.zeros_(self.output_head.bias)

    def forward(self, emb, first_pass, site_ids=None, hours=None):
        B, T, _ = emb.shape
        x = torch.cat([emb, first_pass], dim=-1)
        h = self.input_proj(x) + self.pos_enc[:, :T, :]

        if site_ids is not None and hours is not None:
            meta = self.meta_proj(torch.cat(
                [self.site_emb(site_ids.clamp(0, self.site_emb.num_embeddings - 1)),
                 self.hour_emb(hours.clamp(0, 23))], dim=-1))
            h = h + meta.unsqueeze(1)

        res = h
        h_f = self.ssm_fwd(h)
        h_b = self.ssm_bwd(h.flip(1)).flip(1)
        h = self.ssm_drop(self.ssm_merge(
            torch.cat([h_f, h_b], dim=-1)))
        h = self.ssm_norm(h + res)

        return self.output_head(h)

    def count_parameters(self):
        return sum(p.numel() for p in self.parameters()
                   if p.requires_grad)


# ==========================================
# 2. 全局加载模型权重 (避免每次预测都重新加载)
# ==========================================
print("正在加载后处理资产...")
# 导入从 Kaggle 下载的资产包
assets = joblib.load("weights/post_processing_assets.pkl")
sample_sub = pd.read_csv("data/sample_submission.csv")
PRIMARY_LABELS = sample_sub.columns[1:].tolist()
# 完美的变成了全局变量！
PER_CLASS_THRESHOLDS = assets["PER_CLASS_THRESHOLDS"]
temperatures = assets["temperatures"]
raw_labels = assets["PRIMARY_LABELS"]
if hasattr(raw_labels, "tolist"):
    raw_labels = raw_labels.tolist()
PRIMARY_LABELS = [str(x[0]) if isinstance(x, (list, tuple)) else str(x) for x in raw_labels]

print(f"资产加载成功！共包含 {len(PRIMARY_LABELS)} 个物种，平均阈值为: {PER_CLASS_THRESHOLDS.mean():.3f}")

print("正在加载模型权重...")
# 加载 Perch
so = ort.SessionOptions()
so.intra_op_num_threads = 4
perch_session = ort.InferenceSession("perch_onnx/perch_v2.onnx", sess_options=so, providers=["CPUExecutionProvider"])
perch_input_name = perch_session.get_inputs()[0].name
ONNX_OUT_MAP    = {o.name: i for i, o in enumerate(perch_session.get_outputs())}
bc_labels = (pd.read_csv("data/labels.csv")
             .reset_index()
             .rename(columns={"index": "bc_index", "inat2024_fsd50k": "scientific_name"}))
NO_LABEL = len(bc_labels)
taxonomy = pd.read_csv("data/taxonomy.csv")
mapping = (taxonomy
           .merge(bc_labels.rename(columns={"scientific_name": "scientific_name"}),
                  on="scientific_name", how="left"))
lbl2bc = mapping.set_index("primary_label")["bc_index"]
# =========================================================
# 【安全重构】Perch 索引映射与防御性降维对齐
# =========================================================
# 确保 PRIMARY_LABELS 是干净的字符串列表
if hasattr(PRIMARY_LABELS, "tolist"):
    PRIMARY_LABELS = PRIMARY_LABELS.tolist()
PRIMARY_LABELS = [str(x[0]) if isinstance(x, (list, tuple)) else str(x) for x in PRIMARY_LABELS]

# 重新建立一个绝对安全的映射字典
lbl2bc_dict = lbl2bc.to_dict() if hasattr(lbl2bc, "to_dict") else dict(lbl2bc)

# 定义未映射物种的哨兵值 (Google Perch 词表长度为 14795)
NO_LABEL = len(bc_labels) if 'bc_labels' in locals() else 14795

BC_INDICES_LIST = []
for c in PRIMARY_LABELS:
    # 防御性取值：如果在字典里找不到，或者取出来是空值(NaN)，统一归为 NO_LABEL
    val = lbl2bc_dict.get(c, NO_LABEL)
    if pd.isna(val):
        val = NO_LABEL
    BC_INDICES_LIST.append(int(val))

# 生成最终的对齐掩码阵列
BC_INDICES    = np.array(BC_INDICES_LIST, dtype=np.int32)
MAPPED_MASK   = BC_INDICES != NO_LABEL
MAPPED_POS    = np.where(MAPPED_MASK)[0].astype(np.int32)
MAPPED_BC_IDX = BC_INDICES[MAPPED_MASK].astype(np.int32)
N_CLASSES     = len(PRIMARY_LABELS)
print(f"✅ 索引映射成功！234种鸟中有 {MAPPED_MASK.sum()} 种直接对应 Perch Logit，其余 {N_CLASSES - MAPPED_MASK.sum()} 种将通过 Genus Proxy 注入信号。")


label_to_idx   = {c: i for i, c in enumerate(PRIMARY_LABELS)}
proxy_map = {}
UNMAPPED_POS  = np.where(~MAPPED_MASK)[0].astype(np.int32)
unmapped_df = taxonomy[
    taxonomy["primary_label"].isin([PRIMARY_LABELS[i] for i in UNMAPPED_POS])
].copy()
for _, row in unmapped_df.iterrows():
    target = row["primary_label"]
    sci = str(row["scientific_name"])
    genus = sci.split()[0]

    hits = bc_labels[
        bc_labels["scientific_name"]
        .astype(str)
        .str.match(rf"^{_re.escape(genus)}\s", na=False)
    ]

    if len(hits) > 0:
        proxy_map[label_to_idx[target]] = hits["bc_index"].astype(int).tolist()
CLASS_NAME_MAP = taxonomy.set_index("primary_label")["class_name"].to_dict()
# Restrict proxies to taxa where genus-level similarity is biologically meaningful.
PROXY_TAXA = {"Amphibia", "Insecta", "Aves"}
proxy_map = {
    idx: bc_idxs
    for idx, bc_idxs in proxy_map.items()
    if CLASS_NAME_MAP.get(PRIMARY_LABELS[idx]) in PROXY_TAXA
}

# 加载你的第一阶段 SSM
proto_model = LightProtoSSM(n_classes=234, n_sites=20, use_cross_attn=True)
# =========================================================
# 修复 SWA 带来的 module. 前缀不匹配问题
# =========================================================
state_dict = torch.load("weights/light_proto_ssm_weight.pth", map_location="cpu")

# 创建一个新的、去掉了 'module.' 前缀的字典
clean_state_dict = {}
for k, v in state_dict.items():
    if k.startswith("module."):
        clean_state_dict[k[7:]] = v  # 去掉前缀的 "module."（正好7个字符）
    elif k == "n_averaged":
        continue  # 跳过 SWA 特有的计数键
    else:
        clean_state_dict[k] = v

# 重新加载清洗后的权重
proto_model.load_state_dict(clean_state_dict)
print("✅ LightProtoSSM 权重成功加载（已自动修正 SWA 前缀）！")
proto_model.eval()

# 加载 MLP 和 Scaler
mlp_bundle = joblib.load("weights/mlp_probes_bundle.pkl")
probe_models = mlp_bundle["probe_models"]
emb_scaler = mlp_bundle["emb_scaler"]
emb_pca = mlp_bundle["emb_pca"]
alpha_blend = mlp_bundle["alpha_blend"]

# 加载 第二阶段 误差修正 SSM
res_model = ResidualSSM(n_classes=234)
res_model.load_state_dict(torch.load("weights/residual_ssm_weight.pth", map_location="cpu"))
res_model.eval()

print("模型加载完毕！")

# ==========================================
# 3. 定义推理管线 (后端逻辑)
# ==========================================

# 常量定义 (需与你 Kaggle 中的保持一致)
SR = 32_000
FILE_SAMPLES = 60 * SR
WINDOW_SAMPLES = 5 * SR
N_WINDOWS = 12
N_CLASSES = len(PRIMARY_LABELS)

ENSEMBLE_W = 0.5
CORRECTION_W = 0.30


def apply_mlp_probes_vectorized(emb_test, scores_test, probe_models,
                                scaler, pca, alpha_blend=0.4):
    if len(probe_models) == 0:
        return scores_test.copy()

    emb_s = scaler.transform(emb_test)
    Z_test = pca.transform(emb_s).astype(np.float32)

    valid_classes = sorted(probe_models.keys())
    V = len(valid_classes)
    N = len(scores_test)

    raw = scores_test[:, valid_classes].T
    n_files = N // N_WINDOWS
    raw_view = raw.reshape(V, n_files, N_WINDOWS)
    prev = np.concatenate([raw_view[:, :, :1], raw_view[:, :, :-1]], axis=2).reshape(V, N)
    nxt = np.concatenate([raw_view[:, :, 1:], raw_view[:, :, -1:]], axis=2).reshape(V, N)
    mean = np.repeat(raw_view.mean(axis=2), N_WINDOWS, axis=1)
    mx = np.repeat(raw_view.max(axis=2), N_WINDOWS, axis=1)
    std = np.repeat(raw_view.std(axis=2), N_WINDOWS, axis=1)

    scalar_feats = np.stack([raw, prev, nxt, mean, mx, std], axis=-1).astype(np.float32)

    Z_expanded = np.broadcast_to(Z_test, (V, N, Z_test.shape[1]))

    X_all = np.concatenate(
        [Z_expanded.astype(np.float32), scalar_feats], axis=-1)

    vec_probe = VectorizedMLPProbes(probe_models)
    vec_probe.eval()
    with torch.no_grad():
        preds = vec_probe(torch.tensor(X_all)).numpy()

    result = scores_test.copy()
    base_valid = scores_test[:, valid_classes]
    result[:, valid_classes] = (
            (1.0 - alpha_blend) * base_valid +
            alpha_blend * preds.T
    )
    return result


def file_confidence_scale(probs, n_windows=12, top_k=2, power=0.4):
    N, C = probs.shape
    assert N % n_windows == 0

    view = probs.reshape(-1, n_windows, C)
    sorted_v = np.sort(view, axis=1)
    top_k_mean = sorted_v[:, -top_k:, :].mean(axis=1, keepdims=True)

    scale = np.power(top_k_mean, power)
    scaled = view * scale

    return scaled.reshape(N, C)


def rank_aware_scaling(probs, n_windows=12, power=0.4):
    N, C = probs.shape
    assert N % n_windows == 0, f"Expected multiple of {n_windows}, got {N}"

    view = probs.reshape(-1, n_windows, C)
    file_max = view.max(axis=1, keepdims=True)

    scale = np.power(file_max, power)
    scaled = view * scale

    return scaled.reshape(N, C)


def adaptive_delta_smooth(probs, n_windows=12, base_alpha=0.20):
    N, C = probs.shape
    assert N % n_windows == 0, f"Expected multiple of {n_windows}, got {N}"

    result = probs.copy()
    view = probs.reshape(-1, n_windows, C)
    out = result.reshape(-1, n_windows, C)

    for t in range(n_windows):

        conf = view[:, t, :].max(axis=-1, keepdims=True)

        alpha = base_alpha * (1.0 - conf)

        if t == 0:
            neighbor_avg = (view[:, t, :] + view[:, t + 1, :]) / 2.0
        elif t == n_windows - 1:
            neighbor_avg = (view[:, t - 1, :] + view[:, t, :]) / 2.0
        else:
            neighbor_avg = (view[:, t - 1, :] + view[:, t + 1, :]) / 2.0

        out[:, t, :] = (1.0 - alpha) * view[:, t, :] + alpha * neighbor_avg

    return result


def apply_per_class_thresholds(scores, thresholds):
    C = scores.shape[1]
    assert C == len(thresholds)
    scaled = np.copy(scores)
    for c in range(C):
        t = thresholds[c]
        above = scores[:, c] > t
        scaled[above, c] = 0.5 + 0.5 * (scores[above, c] - t) / (1 - t + 1e-8)
        scaled[~above, c] = 0.5 * scores[~above, c] / (t + 1e-8)
    return np.clip(scaled, 0.0, 1.0)


def generate_mel_spectrogram(y, sr=32000):
    """
    接收音频数组，生成梅尔频谱图，并保存为临时图像路径返回
    """
    # 1. 计算梅尔频谱 (参数采用 BirdCLEF 比赛常用的标准配置)
    S = librosa.feature.melspectrogram(
        y=y, sr=sr, n_fft=2048, hop_length=512, n_mels=128, fmin=50, fmax=15000
    )
    # 2. 将幅度转换为分贝对数刻度 (dB)
    S_dB = librosa.power_to_db(S, ref=np.max)

    # 3. 开始用 matplotlib 绘图
    plt.figure(figsize=(10, 3.5))
    librosa.display.specshow(
        S_dB,
        sr=sr,
        hop_length=512,
        x_axis="time",
        y_axis="mel",
        fmin=50,
        fmax=15000,
        cmap="viridis",
    )

    plt.colorbar(format="%+2.0f dB")
    plt.title("Mel Spectrogram")
    plt.tight_layout()

    # 4. 保存为本地临时图片
    plot_path = "temp_mel_spec.png"
    plt.savefig(plot_path, dpi=150)
    plt.close()  # 释放内存，防止 matplotlib 内存泄漏

    return plot_path

# =========================================================
# 【新增】构建从代码/数字 到 真实鸟名的映射字典
# =========================================================
print("正在构建鸟类真实名称映射表...")

# 1. 尝试读取本地的 taxonomy.csv
# (如果你的路径不同，请修改这里的 BASE / "taxonomy.csv")
try:
    taxonomy_df = pd.read_csv("data/taxonomy.csv")  # 或者你定义的 BASE / "taxonomy.csv"

    # 建立【缩放代码 -> 英文通用名】的字典。例如: 'watjac1' -> 'Wattled Jacana'
    code_to_name = taxonomy_df.set_index("primary_label")["common_name"].to_dict()

    # 顺便建立一个【学名 -> 英文通用名】的字典，用来做双重兜底防线
    sci_to_name = taxonomy_df.set_index("scientific_name")["common_name"].to_dict()
except Exception as e:
    print(f"⚠️ 读取 taxonomy.csv 失败，请检查路径！错误信息: {e}")
    code_to_name = {}
    sci_to_name = {}

# 2. 如果预测出来的是纯数字（比如 24279），利用 bc_labels 转换为学名，再转为真实名
try:
    # 假设你全局已经加载了官方的 bc_labels.csv（包含 bc_index 和 scientific_name）
    # 建立【数字索引 -> 真实通用名】的字典
    bc_idx_to_name = {}
    if "bc_labels" in locals() or "bc_labels" in globals():
        for _, row in bc_labels.iterrows():
            idx_num = int(row["bc_index"])
            sci_name = str(row["scientific_name"])
            # 通过学名二次桥接拿到通用名
            bc_idx_to_name[str(idx_num)] = sci_to_name.get(sci_name, sci_name)
except Exception as e:
    print(f"⚠️ 构建数字索引映射失败: {e}")
    bc_idx_to_name = {}

def predict_bird(audio_filepath):
    """
    处理单条音频文件，执行两阶段 SSM 预测与后处理，返回 Gradio 所需的字典格式。
    """
    if audio_filepath is None:
        return {"未上传音频": 1.0}

    # ==========================================
    # [1] 读取并预处理音频
    # ==========================================
    y, sr = sf.read(audio_filepath, dtype="float32", always_2d=False)

    # 转为单声道
    if y.ndim == 2:
        y = y.mean(axis=1)
    spec_image_path = generate_mel_spectrogram(y, sr=SR)
    # 截断或填充至严格 60 秒
    if len(y) < FILE_SAMPLES:
        y = np.pad(y, (0, FILE_SAMPLES - len(y)))
    else:
        y = y[:FILE_SAMPLES]

    # 重塑为 12 个 5 秒的窗口: [12, 160000]
    x = y.reshape(N_WINDOWS, WINDOW_SAMPLES).astype(np.float32)

    # ==========================================
    # [2] Perch ONNX 提取特征
    # ==========================================
    # 注意: perch_session 是外部全局初始化的 ONNX Session
    outs = perch_session.run(None, {perch_input_name: x})
    raw_logits = outs[ONNX_OUT_MAP["label"]].astype(np.float32)  # 原始形状: [12, 14795]
    emb = outs[ONNX_OUT_MAP["embedding"]].astype(np.float32)  # 形状: [12, 1536]

    # --- 新增：将 14795 维降维映射到比赛的 234 维 ---
    perch_logits = np.zeros((N_WINDOWS, N_CLASSES), dtype=np.float32)

    # 1. 直接映射已知的物种 (MAPPED_POS 和 MAPPED_BC_IDX 需保证已加载)
    perch_logits[:, MAPPED_POS] = raw_logits[:, MAPPED_BC_IDX]

    # 2. 补全未映射物种的 Genus Proxy（属级代理）信号
    for pos_idx, bc_idxs in proxy_map.items():
        bc_arr = np.array(bc_idxs, dtype=np.int32)
        perch_logits[:, pos_idx] = raw_logits[:, bc_arr].max(axis=1)
    # --------------------------------------------------

    # 此时 perch_logits 完美变为了 [12, 234] 维度

    # 为 SSM 增加 Batch 维度 (Batch = 1 个文件)
    emb_t = torch.tensor(emb, dtype=torch.float32).unsqueeze(0)  # [1, 12, 1536]
    logits_t = torch.tensor(perch_logits, dtype=torch.float32).unsqueeze(
        0
    )  # [1, 12, 234] 完美对齐！

    # 构造默认的 Site 和 Hour 先验
    site_t = torch.tensor([0], dtype=torch.long)
    hour_t = torch.tensor([12], dtype=torch.long)

    # ==========================================
    # [3] 跑 Pass 1 (LightProtoSSM + MLP)
    # ==========================================
    # 1. 跑 SSM 模型
    with torch.no_grad():
        # .numpy()[0] 是为了去掉 Batch 维度，恢复到 [12, 234]
        proto_out = proto_model(emb_t, logits_t, site_ids=site_t, hours=hour_t).numpy()[0]

    # 2. 跑 MLP 模型
    mlp_out = apply_mlp_probes_vectorized(
        emb, perch_logits, probe_models, emb_scaler, emb_pca, alpha_blend
    )

    # 3. 线性融合
    first_pass = ENSEMBLE_W * proto_out + (1.0 - ENSEMBLE_W) * mlp_out

    # ==========================================
    # [4] 跑 Pass 2 (ResidualSSM)
    # ==========================================
    first_pass_t = torch.tensor(first_pass, dtype=torch.float32).unsqueeze(0)

    with torch.no_grad():
        correction = res_model(emb_t, first_pass_t, site_ids=site_t, hours=hour_t).numpy()[0]

    final_logits = first_pass + CORRECTION_W * correction

    # ==========================================
    # [5] 后处理管线
    # ==========================================
    # 1. 温度缩放 (temperatures 需从打包文件中加载或在代码顶层定义)
    CLASS_NAME_MAP = taxonomy.set_index("primary_label")["class_name"].to_dict()
    TEXTURE_TAXA = {"Amphibia", "Insecta"}
    temperatures = np.ones(N_CLASSES, dtype=np.float32)
    for ci, label in enumerate(PRIMARY_LABELS):
        cls = CLASS_NAME_MAP.get(label, "Aves")
        if cls in TEXTURE_TAXA:
            temperatures[ci] = 0.95
        else:
            temperatures[ci] = 1.10

    n_texture = (temperatures < 1.0).sum()
    n_event = (temperatures > 1.0).sum()
    print(f"✅ Temperatures: {n_event} event species (T=1.10), {n_texture} texture species (T=0.95)")
    final_logits = final_logits / temperatures[None, :]

    # 2. Sigmoid 转换为概率
    probs = 1.0 / (1.0 + np.exp(-np.clip(final_logits, -30, 30)))

    # 3. 施加自定义的缩放和平滑策略 (直接调用你 Kaggle 中的原函数)
    probs = file_confidence_scale(probs, n_windows=N_WINDOWS, top_k=2, power=0.4)
    probs = rank_aware_scaling(probs, n_windows=N_WINDOWS, power=0.4)
    probs = adaptive_delta_smooth(probs, n_windows=N_WINDOWS, base_alpha=0.20)
    probs = np.clip(probs, 0.0, 1.0)
    # 4. 等位回归阈值锐化 (PER_CLASS_THRESHOLDS 需作为全局变量提供)
    probs = apply_per_class_thresholds(probs, PER_CLASS_THRESHOLDS)

    # 5. 文件级汇总：取 12 个窗口中每类鸟的最大概率
    file_probs = probs.max(axis=0)

    # [6] 构造 Gradio 字典（带真实 bird 名字转换）
    flat_probs = [float(p) for p in file_probs.flatten()]
    top_5_idx = np.argsort(flat_probs)[-5:][::-1]

    result_dict = {}
    for idx in top_5_idx:
        raw_label = PRIMARY_LABELS[idx]
        final_key = (
            str(raw_label).replace("[", "").replace("]", "").replace("'", "").strip()
        )

        # 获取对应的概率值
        final_val = float(flat_probs[idx])

        # --- 【核心新增：在这里把代码转化为人类可读名字】 ---
        if final_key.isdigit():
            # 1. 如果是纯数字，去数字桥接字典里查
            readable_name = bc_idx_to_name.get(
                final_key, f"Unknown Species ({final_key})"
            )
        else:
            # 2. 如果是英文字母缩写代码（如 grekis），去 taxonomy 字典里查通用名
            readable_name = code_to_name.get(final_key, final_key)
        # --------------------------------------------------

        # 只把概率大于 0.05 (5%) 的鸟展示出来，防止低置信度噪音刷屏
        if final_val > 0.05:
            # 💡 注意：这里塞入字典的键变成了翻译后的 readable_name
            result_dict[readable_name] = final_val

    return result_dict, spec_image_path


# ==========================================
# 4. 构建 Gradio 前端 UI
# ==========================================
with gr.Blocks(theme=gr.themes.Soft()) as demo:
    gr.Markdown("# 🦜 BirdCLEF 2026 鸟类声音识别演示 (两阶段 SSM 架构)")
    gr.Markdown("上传一段录音，模型将结合局部音频特征与空间-时间先验，识别出概率最高的鸟类物种。")

    with gr.Row():
        with gr.Column():
            # 左侧：音频输入
            audio_input = gr.Audio(type="filepath", label="输入音频", sources=["upload", "microphone"])
            submit_btn = gr.Button("开始识别", variant="primary")
            spec_output = gr.Image(label="声音特征：梅尔频谱图 (Mel Spectrogram)", type="filepath")
        with gr.Column():
            # 右侧：分类结果展示条
            label_output = gr.Label(num_top_classes=5, label="物种预测概率 (Top-5)")

    # 绑定点击事件：输入 audio_input，经过 predict_bird 函数，输出到 label_output
    submit_btn.click(
        fn=predict_bird,
        inputs=audio_input,
        outputs=[label_output, spec_output],  # 绑定输出到两个组件
    )

# 启动服务
if __name__ == "__main__":
    demo.launch(server_name="0.0.0.0", server_port=7860, share=False)
