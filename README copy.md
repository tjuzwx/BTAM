# BATM：双层可加 Taylor 模型

本仓库实现大论文第三章的 BATM（Bilevel Additive Taylor Model），并按照附录三整理复现入口。实现范围只包括 BATM；BIAM 不在本仓库的代码、配置和实验范围内。

当前代码已对齐论文中的概念编码、Taylor–Tucker 预测头、首层正则和双层样本加权流程。论文表格中的数值是原文报告值，本仓库没有声称已经重新计算或逐项复现这些数值。真实数据版本、部分预处理细节和原始划分索引未随论文提供，因此严格复现仍需取得与论文相同的数据制品。

## 模型实现口径

输入特征先被划分为互不重叠的特征组。每组使用独立的 `p_l→64→64→32→1` 感知机编码为一个标量概念，隐藏层采用 LeakyReLU，标量输出层为线性层。代码不默认加入 Dropout、BatchNorm 或可学习的标准化仿射参数。

每个训练轮次开始时，模型以当前概念编码器对完整下层训练集做一次无梯度前向，重新计算概念均值和总体标准差；该统计量在本轮固定，并用于 meta、tune 和 test。标准化后训练概念均值为零，因此 Taylor 展开中心固定为 `z0=0`。最佳检查点同时保存相应统计量。

预测头实现论文式（3-5）和式（3-6）：

\[
h_N(z)=b_0+\sum_{k=1}^{N}\mathcal M^{[k]}
\times_2\Delta z^\top\cdots\times_{k+1}\Delta z^\top .
\]

每一阶都有彼此独立的 Tucker 核心张量、输出因子和各输入模因子；“共享秩 `r=8`”只表示各模秩的数值相同，不表示跨阶共享参数。公式中不加入阶乘，也不施加张量对称约束。以 Airbnb 的 `L=6、o=1、N=3、r=8` 为例，Taylor–Tucker 头含偏置共 4,985 个参数，测试会核对该数值。

正则项严格作用于各概念编码器的第一层权重：

\[
\mathcal R(w)=\frac12\sum_l\lVert W_l^{(0)}\rVert_F^2.
\]

它是连续的 L2 收缩，不是能产生精确零值的稀疏选择算子。Taylor 多项式也不是函数 ANOVA 意义下唯一可辨识的主效应/交互分解。主配置中 `L=6、r=8` 也不构成 `r<L` 的低秩压缩，因此本仓库将 Tucker 准确描述为高阶系数张量的结构化重参数化。

上层权重网络为 `1→32→16→1`，隐藏层使用 ReLU，输出使用 Sigmoid。完整 BATM 只输入当前样本的标量任务损失；标签和概念仅用于 `BATM-CondWeight` 消融。下层方向对 `loss→weight` 路径停止梯度，不直接反传 `v(loss)×loss` 中的权重导数。

每个训练批次依次执行：

1. 从 lower-train 与 meta 采样相同大小的批次。
2. 在当前真实下层参数上计算逐样本损失和权重。
3. 权重对下层损失停止梯度，执行一步虚拟下层更新；虚拟参数不覆盖真实模型。
4. 用虚拟下层参数计算 meta 损失并更新上层网络。
5. 使用同一份旧损失和更新后的上层网络重新计算权重。
6. 在原下层参数位置执行实际下层更新。

权重不按批内权重和归一化，实现的是 `batch_mean(v_i × grad_i)`。推理只使用下层模型、预处理制品和保存的概念统计量，不需要上层网络或 meta 数据。

## 主实验配置

| 项目           |                    主配置 | 说明                                     |
| -------------- | ------------------------: | ---------------------------------------- |
| 上层初始学习率 |                  `1e-3` | Adam，默认`betas`，`weight_decay=0`  |
| 下层初始学习率 |                  `1e-4` | AdamW，默认`betas`，`weight_decay=0` |
| 学习率调度     |                        无 | 论文只给出初始学习率                     |
| 批次大小       |                    `64` | 补充搜索空间为`{32,64,128}`            |
| 最大训练轮数   |                   `200` | 每轮评估一次 tune 任务损失               |
| 早停 patience  |                    `20` | `min_delta=0`，恢复最佳检查点          |
| Taylor 阶数    |                   `N=3` | 主配置固定，不做动态阶数调度             |
| Tucker 秩      |                   `r=8` | 输出模和各输入模均取 8                   |
| 概念编码器     |              `64-64-32` | LeakyReLU，最后投影到标量                |
| 权重网络       |                 `32-16` | ReLU，最后接标量 Sigmoid                 |
| 正则系数搜索   | `{1e-4,1e-3,1e-2,1e-1}` | 每个外层划分只按 tune 损失选择           |
| 回归损失       |                  平方损失 | 报告 MSE 和 R²                          |
| 分类损失       |                    交叉熵 | 报告 Accuracy 和 Macro-F1                |

论文没有明确优化器、初始化、调度器和早停指标。为形成可执行契约，本实现固定为：下层 AdamW、上层 Adam、无调度、tune 任务损失早停；概念/权重 MLP 隐藏层使用 Kaiming 初始化，输出层使用 Xavier 初始化，Tucker 核心与因子使用 Xavier normal，所有偏置为零。以上选择会写入解析后的配置和源码指纹，不应误称为论文原文给定。

## 环境配置

论文报告的参考硬件与软件环境为：Ubuntu 20.04 LTS、Intel Xeon Platinum 8175M、128 GB 内存、NVIDIA RTX A6000 48 GB、CUDA 12.1、PyTorch 2.1.0。论文没有给出 Python 和其余依赖的精确版本，本仓库为复现固定 Python 3.10 及相容依赖。

推荐使用 Conda：

```bash
conda env create -f environment.yml
conda activate batm
```

也可使用 `venv`。CUDA 12.1 环境建议先从 PyTorch 官方索引安装 GPU 轮子，再安装其余依赖：

```bash
python3.10 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install torch==2.1.0 torchvision==0.16.0 --index-url https://download.pytorch.org/whl/cu121
python -m pip install -r requirements.txt
```

CPU 或 macOS 可以直接执行：

```bash
python -m pip install -r requirements.txt
```

运行测试：

```bash
python -m pytest -q
```

## 固定随机种子

主实验使用以下 10 个独立种子：

```text
185, 30, 0, 780, 854, 52, 91, 1, 414, 382
```

这些种子同时控制 Python、NumPy、PyTorch CPU/CUDA、DataLoader、数据划分、噪声注入、下采样、PCA 随机求解和谱聚类。默认开启 PyTorch 确定性算法；不同 GPU、CUDA/cuDNN 或 BLAS 实现之间仍可能出现浮点舍入差异。

最终统计先得到每个种子的结果，再计算 10 个种子结果的均值和样本标准差，即 `numpy.std(ddof=1)`。CME 和 ADNI 先在单个种子内平均 5 个外层折，再跨 10 个种子均值计算样本标准差；原始逐折结果仍单独保存。

## 数据划分与无泄漏约束

分类任务使用按干净标签分层的 `lower_train:meta:tune:test=7:1:1:1`。类别不平衡只对 lower-train 按干净标签无放回下采样，随后才注入标签噪声；meta、tune 和 test 始终保留自然分布与干净标签。MNIST 将 `{0,1,2,3,4}` 设为少数类，将 `{5,6,7,8,9}` 设为多数类。

Airbnb 和仿真回归对每个种子保留 10% 外层测试集，其余样本按 `7:1:1` 分成 lower-train、meta 和 tune，等价于总样本的 `70%:10%:10%:10%`。CME 和 ADNI 对每个种子执行打乱的 5 折外层交叉验证；每个外层折中的非测试样本再按 `7:1:1` 划分。

所有特征标准化、目标标准化、缺失值填充、独热编码、PCA 和自动相关性谱聚类只在当前 lower-train 上拟合，再原样应用到其余三个子集。回归训练目标先按 lower-train 统计量标准化，再只对 lower-train 注入 `N(3,3²)` 偏移污染。主结果的 MSE 位于标准化目标尺度，同时额外保存逆变换后的原尺度 MSE；R² 不受线性尺度变换影响。

每个折都会保存 `split_manifest.json`，其中索引是合并后数据集中的稳定零基样本序号。四个基础划分必须互斥并完整覆盖原始数据。若训练不平衡场景发生下采样，实际保留的 lower-train 索引会额外写入 `data_manipulation.json`，基础划分索引不会被覆盖。

## 数据来源与严格等价策略

大型数据不会提交到匿名仓库。代码只在显式运行相应实验时下载或读取数据，缓存目录已经被 `.gitignore` 排除。

| 数据集        | 论文使用规格                                                        | 下载或申请入口                                                                                                                                        | 本仓库处理方式                                                                                               |
| ------------- | ------------------------------------------------------------------- | ----------------------------------------------------------------------------------------------------------------------------------------------------- | ------------------------------------------------------------------------------------------------------------ |
| MNIST         | 70,000 张，28×28，10 类；PCA 128 维，10 个自动概念组               | [Hugging Face：ylecun/mnist](https://huggingface.co/datasets/ylecun/mnist)                                                                             | 可直接自动下载；合并官方 train/test 后重新按运行种子四分                                                     |
| CelebAMask-HQ | 30,000 张；Smiling 二分类；冻结 ResNet-50；训练集 PCA 128 维；12 组 | [CelebAMask-HQ](https://github.com/switchablenorms/CelebAMask-HQ)；                                                                                    | 使用包含 40 个 CelebA 属性的 HF 数据，取标准属性序号 31 的 Smiling；数据卡与许可信息不完整，使用前须自行核验 |
| Airbnb        | 275,598×126；价格回归；人工 6 组                                   | [kraina/airbnb](https://huggingface.co/datasets/kraina/airbnb)                                                                                         | 候选数据约 51.7k 行且字段规模不符，不是论文等价数据；默认拒绝                                                |
| CME           | 137×21；飞行速度回归；自动 6 组                                    | [NASA CDAW CME Catalog](https://cdaw.gsfc.nasa.gov/CME_list/)                                                                                          | 未找到可核验的 137×21 HF 制品；NASA 目录也不是论文处理后的表格，默认拒绝                                    |
| ADNI          | 795×326；ADAS-Cog 13 回归；自动 16 组                              | [ADNI 官方数据申请](https://adni.loni.usc.edu/data-samples/access-data/)；[HF 候选：Yugendharan/ADNI](https://huggingface.co/datasets/Yugendharan/ADNI) | 官方数据需申请；HF 候选是原始影像压缩包，不是论文的 795×326 基线表，默认拒绝                                |

用户提供的 [v-xchen-v/celebamask_hq](https://huggingface.co/datasets/v-xchen-v/celebamask_hq) 只有图像，不含论文任务所需的 Smiling 属性，因此代码没有把它作为默认来源。

Airbnb、CME 和 ADNI 的论文等价本地制品采用 NPZ 接口：

```text
x: float32，形状分别为 (275598,126)、(137,21)、(795,326)
y: float32，形状为 (n,)
concept_groups: 可选对象数组；Airbnb 必须提供人工六组索引
```

ADNI 原始表格预处理辅助函数位于 `data/adni_preprocess.py`：连续变量只用训练集中位数填充并标准化，类别变量独热编码且未知类别忽略，缺失指示器被保留。为了严格检查论文的 326 维输入，推荐先在数据授权环境中完成预处理并导出上述 NPZ；数据本身不要提交仓库。

相似或代理数据只有在命令中显式加入 `--allow-surrogate-data` 才会加载。此时 `result.json` 中的 `paper_equivalent` 固定为 `false`，结果不得与论文表格直接比较。对于没有同构表格接口的 ADNI 原始影像候选，即使允许代理也会给出明确错误。

## 运行方式

先运行不下载真实数据的最小检查：

```bash
python main.py --config configs/smoke_config.yaml
```

运行 10 种子仿真回归主配置：

```bash
python main.py --config configs/default_config.yaml
```

运行仿真分类 `20%` 对称标签噪声与 `1:10` 不平衡场景：

```bash
python main.py --config configs/synthetic_classification.yaml
```

运行 MNIST 类依赖噪声场景。代码按论文固定映射分别以 `0.7r1` 和 `0.3r1` 翻转到两个目标类别：

```bash
python main.py --config configs/mnist_noise20_imbalance10.yaml
```

运行 CelebAMask-HQ。首次运行会下载大量图像并缓存冻结 ResNet-50 特征：

```bash
python main.py --config configs/celebamask_hq_noise20_imbalance10.yaml
```

使用论文等价的本地表格制品：

```bash
python experiments/tabular_experiment.py \
  --config configs/default_config.yaml \
  --dataset airbnb \
  --local-path /absolute/path/to/airbnb.npz \
  --output outputs/airbnb
```

仅验证代理数据接口，不用于论文对比：

```bash
python experiments/tabular_experiment.py \
  --config configs/default_config.yaml \
  --dataset airbnb \
  --dataset-id kraina/airbnb \
  --target-column price \
  --allow-surrogate-data \
  --output outputs/airbnb_surrogate
```

论文 λ 网格、污染敏感性和组件消融入口分别为：

```bash
python experiments/automl_search.py --config configs/default_config.yaml
python experiments/val_noise_sensitivity.py --config configs/default_config.yaml
python experiments/ablation.py --config configs/default_config.yaml
```

消融脚本覆盖完整 BATM、`N=1`、`N=2`、`NoUpper`、`NoConcept`、`NoTucker`、`BATM⁻` 和 `CondWeight`。论文组件消融场景应固定为 Airbnb `r1=30%`，MNIST/CelebAMask-HQ `r1=20%、r2=1:10`。

## 输出文件

每次运行都会生成以下结构：

```text
outputs/<experiment>/
├── resolved_config.json
├── summary.json
└── seed_<seed>/
    ├── result.json
    └── fold_<k>/
        ├── split_manifest.json
        ├── run_config.json
        ├── preprocessing.json
        ├── data_manipulation.json
        ├── lambda_search.json
        ├── result.json
        ├── test_predictions.csv
        └── lambda_<value>/
            ├── best.pt
            ├── last.pt
            └── history.json
```

`resolved_config.json` 保存实际种子、完整超参数、运行设备、PyTorch/NumPy 版本和 BATM 源码 SHA-256 指纹。`best.pt` 保存最佳下层模型、上层模型、概念统计量、λ、种子和早停信息；`last.pt` 保存最后一轮状态。`test_predictions.csv` 保存稳定样本 ID、真值、预测值；回归同时保存标准化尺度和原尺度数值，分类同时保存预测类别、logits 和概率。`summary.json` 同时保留逐种子、逐折结果及均值和样本标准差，并包含 `paper_table_recomputed=false` 标记。

## 项目结构

```text
models/                         概念编码器、Tucker/完整 Taylor 头
optimizer/bilevel_optimizer.py  上层网络与一步可微双层更新
data/                           四分索引、仿真、HF 与严格本地数据接口
experiments/                    网格、敏感性、校准、稳定性和消融入口
configs/                        主配置、图像场景和最小检查配置
tests/                          模型、双层更新、划分、早停和端到端测试
main.py                         多种子训练、选择、测试与汇总入口
environment.yml                CUDA 12.1 Conda 环境
requirements.txt               固定 Python 依赖
CONTEXT.md                      BATM 术语和实验角色定义
```

## 已知复现边界

- 论文没有给出原始 10 个运行种子、回归交叉验证折数、内部划分比例、优化器、初始化、调度器、早停指标、PCA 求解器、谱聚类细节和精确数据版本。本仓库采用本 README 中的显式契约，不把这些补充决定冒充为论文原文。
- 用户已确认使用 10 个新固定种子、Airbnb/仿真回归 10% 外层测试、CME/ADNI 每种子 5 折、折内 `7:1:1`、样本标准差、每轮概念统计和上述优化器/初始化方案。
- Airbnb、CME、ADNI 没有发现与论文样本数和特征数同时匹配的公开 Hugging Face 制品；在取得相同处理后数据之前，无法验证论文真实回归表。
- CelebAMask-HQ 的 HF 数据卡和许可证信息不完整；公开图像版本、属性对齐及许可应由使用者在正式实验前核验。
- 自动相关性分组实现使用训练特征绝对 Pearson 相关矩阵和 scikit-learn 谱聚类。论文只说明“相关性聚类/谱聚类”，没有给出所有算法参数。
- GPU 上的完全逐位一致性不作保证。复现报告应同时保留环境、源码指纹、数据哈希、HF revision、划分索引和原始逐折结果。
