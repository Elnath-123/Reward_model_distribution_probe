# POLAR-7B Reward Distribution Probe

探测 POLAR-7B reward model 在不同质量答案上的分数分布，并搜索最优的 sigmoid 映射参数，将原始分数转换为适用于强化学习训练的 [0, 1] reward signal。

---

## 1. 背景与动机

### 开放式问题的 Reward 挑战

在强化学习训练中，开放式问答（open-ended QA）任务的 reward 设计是核心难题。答案形式多样，规则方法（如 exact match、F1）只能衡量表面字符相似度，无法判断语义正确性——"denmark and french polynesia" 与 "[Denmark, French Polynesia]" 语义相同，但规则方法会判为不同。

### Model-based Reward

一种常见解法是使用专门训练的 reward model 来打分，作为 RL 训练信号。本项目选用 **POLAR-7B**，它面向开放式 QA 设计，能同时感知语义相似度和事实正确性，输出一个连续的相关性/正确性分数。

### 为什么需要探测分布

直接将 POLAR-7B 原始分数用于 RL 训练存在以下问题：

1. **分数范围不固定**：POLAR-7B 原始输出为对数概率形式，实测范围约为 −15 到 +1，不同样本的绝对值差异大
2. **分布未知**：不同质量答案（完全正确 vs. 完全错误）的分数是否真的能被区分？区分度如何？
3. **RL 需要归一化 reward**：训练稳定性要求 reward 在 [0, 1] 范围内，需要一个合理的映射函数

因此，在正式训练之前，需要系统地探测 POLAR-7B 的分布，再针对性地设计映射参数。

---

## 2. 数据说明

**文件**：`probing_data.jsonl`，共 **1757 条**样本，来源涵盖 ChartQA 等视觉问答数据集。

### 样本结构

```json
{
  "prompt": "Which two bars have the same value?",
  "reference": "[Denmark, French Polynesia]",
  "generated_samples": {
    "perfect_correct":       ["[Denmark, French Polynesia]", ...],
    "minimal_correct":       ["Denmark and French Polynesia share the same value.", ...],
    "minor_error":           ["[Denmark, French Guiana]", ...],
    "total_hallucination":   ["Canada and Australia", ...]
  },
  "data_source": "ChartQA"
}
```

每条样本包含四类人工构造的答案，每类约 5 条，共约 20 条/样本。

### 四类答案的质量定义

| 类别 | 含义 |
|------|------|
| `perfect_correct` | 完全正确，内容和格式均符合参考答案 |
| `minimal_correct` | 语义正确，但表达不规范（冗余文字、大小写差异、结构不同等） |
| `minor_error` | 有小错误，接近正确但存在事实偏差 |
| `total_hallucination` | 完全错误，胡编或与事实相悖 |

设计这四类的意义在于：**覆盖从全对到全错的完整质量梯度**，用于检验 reward model 的分辨能力，以及确定映射函数中"边界"所在的位置。

---

## 3. 方法

### 3.1 打分流程（`probe_distribution.py`）

对每条样本的约 20 个 `(prompt, reference, answer)` 三元组，调用本地部署的 POLAR-7B vLLM 服务打分。

**关键设计**：

- **并发推理**：使用 `ThreadPoolExecutor(max_workers=32)` 并发调用，充分利用后端 8 个 vLLM 实例
- **线程安全**：tokenizer encode 步骤加锁，HTTP 请求无锁并发（`requests` 库本身线程安全）
- **断点续传**：中间结果实时写入 `probing_results_checkpoint.jsonl`，每完成一条样本即 flush；重启时自动跳过已处理的样本
- **答案归一化**：部分样本的答案为 list 或 dict 类型（数据噪声），统一用 `str()` 转换后送入模型

**输出**：`probing_results.json`，记录每条样本每个答案的原始 POLAR 分数：

```json
{
  "prompt": "...",
  "reference": "...",
  "data_source": "ChartQA",
  "scores": {
    "perfect_correct":     [{"answer": "...", "score": -1.23}, ...],
    "minimal_correct":     [...],
    "minor_error":         [...],
    "total_hallucination": [...]
  }
}
```

### 3.2 分布分析与参数搜索（`analyze_sigmoid.py`）

#### 原始分布统计

统计四类答案的原始分数分布，包括均值、标准差、5/25/50/75/95 百分位，并输出：

- **图1**：KDE 密度曲线（左）+ Box plot（右），直观展示四类答案的分布形态和重叠区域

#### Sigmoid 映射设计

采用带参 sigmoid 函数将原始分数映射到 [0, 1]：

$$f(x) = \frac{1}{1 + e^{-(x - b)\,/\,T}}$$

参数含义：

| 参数 | 含义 | 效果 |
|------|------|------|
| `b`（bias/center） | sigmoid 的中心点，即 reward = 0.5 的位置 | 控制"对与错的分界线"落在哪个分数处 |
| `T`（temperature） | 曲线的平滑程度 | T 越小曲线越陡（更二值化），T 越大曲线越平缓 |

#### 优化目标

在参数网格上评估三个指标，综合找最优 `(T, b)`：

| 指标 | 定义 | 含义 |
|------|------|------|
| `high_sat` | `perfect_correct` 中 reward > 0.8 的比例 | 正确答案是否都堆到高 reward 区 |
| `low_sat` | `total_hallucination` 中 reward < 0.2 的比例 | 错误答案是否都压到低 reward 区 |
| `disc` | `mean(sigmoid(minimal_correct)) − mean(sigmoid(minor_error))` | 中间边界区域的区分度 |

```
combined = 0.3 × high_sat + 0.3 × low_sat + 0.4 × disc
```

`disc` 权重更高，因为两端的饱和通常容易达到，而边界区域的区分度才是 RL 训练的关键信号。

**图2**：`T × b` 参数空间的热力图，展示四个指标的分布和最优点。

**图3**：对比不同 `(T, b)` 组合下，映射前后的分布变化（原始 KDE + sigmoid 曲线叠加，以及映射后的 reward 分布）。

---

## 4. 如何运行

### 环境依赖

```bash
pip install numpy matplotlib scipy transformers requests
```

### 前提条件

在本地启动 POLAR-7B vLLM 服务，默认地址为 `localhost:8000`（如有多个实例，建议通过负载均衡统一暴露在该端口）。

### Step 1：对所有样本打分

```bash
python probe_distribution.py
```

- 输入：`probing_data.jsonl`
- 输出：`probing_results.json`、`probing_results_checkpoint.jsonl`（断点文件）
- 支持中途中断后重新运行，已处理的样本会自动跳过

### Step 2：分布分析与参数搜索

```bash
python analyze_sigmoid.py
```

- 输入：`probing_results.json`
- 输出：`fig1_raw_distributions.png`、`fig2_parameter_sweep.png`、`fig3_sigmoid_effect.png`
- 控制台同步输出各类别统计数据和最优参数

---

## 5. 结论

### 原始分布（图1）

四类答案的 POLAR-7B 原始分数呈现清晰的质量梯度：

| 类别 | 均值 | 标准差 | 中位数 |
|------|------|--------|--------|
| perfect_correct | −3.05 | 2.93 | −2.49 |
| minimal_correct | −5.54 | 1.78 | −5.49 |
| minor_error | −6.90 | 1.83 | −6.72 |
| total_hallucination | −10.69 | 1.39 | −10.87 |

- `perfect_correct` 与其他类别分离明显，但尾部延伸较宽（std=2.93），说明部分"完全正确"的答案也会被打低分
- `minimal_correct` 和 `minor_error` 中位数相差约 1.2 分，有重叠，是最难区分的边界区域
- `total_hallucination` 与其他类别分离最彻底，几乎没有重叠

### 最优参数（图2）

网格搜索得到最优参数：**T = 0.20，b = −6.28**

- `b = −6.28` 恰好落在 `minor_error`（中位数 −6.72）和 `minimal_correct`（中位数 −5.49）之间，将两类分开的边界选取合理
- `T = 0.20` 较小，曲线较陡，能有效将两端推向饱和区，同时保留中间的区分梯度

### 映射效果（图3）

| 类别 | 映射后均值 | reward > 0.8 占比 | reward < 0.2 占比 |
|------|-----------|-----------------|-----------------|
| perfect_correct | 0.885 | **87.2%** | 10.4% |
| minimal_correct | 0.672 | 61.7% | 27.1% |
| minor_error | 0.393 | 32.4% | **54.1%** |
| total_hallucination | 0.003 | 0.2% | **99.6%** |

- **两端饱和**：87% 的完全正确答案 reward > 0.8，99.6% 的胡编答案 reward < 0.2，满足"不需要区分时就饱和"的目标
- **中间区分度**：`minimal_correct` 均值 0.67 vs `minor_error` 均值 0.39，差距 0.28，对 RL 训练提供了足够的梯度信号
- **建议使用参数**：`T = 0.20, b = −6.28`

---

## 6. 文件结构

```
reward_distribution_probe/
├── README.md                           # 本文档
├── probing_data.jsonl                  # 原始探测数据（1757 条样本）
├── polar_client.py                     # POLAR-7B vLLM 客户端封装
├── probe_distribution.py               # Step 1：并发打分，生成 probing_results.json
├── analyze_sigmoid.py                  # Step 2：分布分析 + sigmoid 参数搜索
├── probing_results.json                # 打分结果（Step 1 输出）
├── probing_results_checkpoint.jsonl    # 断点续传中间文件
├── fig1_raw_distributions.png          # 原始分布 KDE + Box plot
├── fig2_parameter_sweep.png            # T × b 参数扫描热力图
└── fig3_sigmoid_effect.png             # 映射前后分布对比图
```
