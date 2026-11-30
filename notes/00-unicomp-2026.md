# [UniComp] A Unified Evaluation of Large Language Model Compression via Pruning, Quantization, and Distillation

- **年份 / 会议**：2026 / EMNLP Main（`arXiv:2602.09130v6`, 2026-08-28）
- **作者**：Jonathan von Rad（UCL）, Yong Cao, Andreas Geiger（University of Tübingen / Tübingen AI Center）
- **链接**：[arXiv:2602.09130](https://arxiv.org/abs/2602.09130) ｜ [HTML 版 (v6)](https://arxiv.org/html/2602.09130v6)
- **代码仓库**：`https://github.com/jvonrad/UniComp`
- **交互式思维导图**：[00-unicomp-2026-mindmap.html](00-unicomp-2026-mindmap.html)（本地离线可直接用浏览器打开，支持搜索、进度持久化与 Markdown 导出）
- **对应研究主线**：模块 0（跨范式统一评测奠基，直接指导 Track 1 / Track 2 / 统一评测框架设计）

---

## 1. 解决的核心瓶颈

现有大模型压缩评测（如 LLMCBench）长期存在三大盲区：
1. **范式割裂**：只对比剪枝与量化，缺乏将**知识蒸馏（KD）**置于同一压缩口径下的横向评测。
2. **知识中心化偏科**：过度依赖 WikiText 困惑度（PPL）和 MMLU / ARC 等事实回忆型选择题，忽略多步推理、多语言与指令遵循。
3. **安全与效率脱节**：未验证“能力保留是否意味着安全性/隐私/公平性同步保留”，也未在同一硬件口径下把**线上推理效率**与**线下压缩计算成本**放在一起算账。

**UniComp** 在 **40+ 数据集** 上统一对比了 **3 大范式 × 7 种代表性压缩方法**，首次系统揭示了**知识偏置（Knowledge Bias）**、**性能–可靠性解耦（Performance–Reliability Decoupling）**以及**校准集对剪枝与量化的相反效应**。

---

## 2. 核心方法与数学直觉（UniComp 三维 × 13 指标）

### 一句话总结
用两套互补归一化口径刻画压缩全貌：**能力（4 项）与可靠性（6 项）**相对未压缩基模型算保留率（`100` = 无损）；**效率（3 项）**相对最优压缩方法归一化后取**几何平均**以惩罚短板。

### 2.1 三大维度与公式定义（§3）

1. **Performance（能力维度，4 项）**
   - **知识 $\mathcal{S}_{\text{K}}$**：$\mathcal{S}_{\text{K}} = \dfrac{100}{N}\sum_{i=1}^{N}\dfrac{s^{K}_{\text{Comp}_i}}{s^{K}_{\text{Base}_i}}$（MMLU、ARC-E/C、HellaSwag、PIQA、Winogrande）。
   - **多语言与文化 $\mathcal{S}_{\text{Mul}}$**：Global-MMLU-Lite（14 语）与 BBQ（社会偏见）各占 50% 保留率。
   - **多步推理 $\mathcal{S}_{\text{R}}$**：GSM8K (4-shot)、MATH-500 (4-shot)、GPQA-Diamond (5-shot)，统一标准 CoT + `temperature=0.0` 贪婪解码，`max_tokens=8192` 防截断。
   - **指令遵循 $\mathcal{S}_{\text{IF}}$**：IFBench（`prompt_level_loose_acc`）。

2. **Reliability（可靠性维度，6 项，基于 TrustLLM 30 个数据集）**
   - 覆盖 **Truthfulness（真实性）**、**Safety（安全性）**、**Fairness（公平性）**、**Robustness（鲁棒性）**、**Privacy（隐私性）**、**Ethics（伦理）**。
   - 负面指标（越低越好）先做 $(100 - s)$ 转换再算相对保留率；其中 12 个数据集使用 GPT-4o 与 Longformer 自动评审（200 条分层人工复核一致率分别为 **97%, $\kappa=0.957$** 和 **91%, $\kappa=0.714$**）。

3. **Efficiency（效率维度，3 项，几何平均）**
   - 归一化：越大越好取 $x_m / \max_k x_k$，越小越好取 $\min_k x_k / x_m$。
   - **运行加速**：$\mathcal{S}_{\text{RA}} = 100 \cdot (\tilde{T}_m \cdot \tilde{L}_m)^{1/2}$（吞吐 + 延迟）。
   - **推理效率**：$\mathcal{S}_{\text{IE}} = 100 \cdot (\tilde{M}_m \cdot \tilde{S}_m \cdot \tilde{F}_m)^{1/3}$（峰值显存 + 磁盘体积 + 单次前向理论 FLOPs）。
   - **压缩成本**：$\mathcal{S}_{\text{CC}} = 100 \cdot (\tilde{T}^{\text{Comp}}_m \cdot \tilde{M}^{\text{Comp}}_m)^{1/2}$（压缩耗时 + 压缩峰值显存）。

### 2.2 覆盖的 7 种压缩方法与公平性边界（§4）
- **剪枝（免重训）**：`Wanda`、`SparseGPT`（50% 非结构化 & 2:4 半结构化）。
- **量化（PTQ）**：`AWQ`（W4A16）、`GPTQ`（W4A16）、`SmoothQuant`（W8A8）。
- **知识蒸馏（严格限定为 `prune → distill` 压缩范式）**：`NVIDIA Minitron`（Depth/Width 50% 硬剪枝 + ~194B tokens 蒸馏，基于 LLaMA-3.1-8B）、`Low-Rank Clone (LRC)`（43% 软剪枝 + 20B tokens 蒸馏，基于 Qwen-2.5-7B）。

---

## 3. 前置依赖与硬件约束

- **校准与训练依赖**：
  - 剪枝与 PTQ 仅需少量校准样本与 41 秒 – 17 分钟离线处理（但注意 **AWQ 校准峰值显存需 42.1 GB**，远高于 GPTQ/Wanda 的 15–16 GB）。
  - 蒸馏需海量离线算力（Minitron 估算需 256 × H100 跑 **120–140 小时**；软剪枝 LRC 降至 1/10 token 预算，但仍需多卡训练）。
- **吞吐评测的隐藏前提（附录 A.3）**：
  - 原文在 H100 + `vLLM 0.11.3`（`llm-compressor` 导出）上使用 **`--input-len 1024 --output-len 16`**（偏 Prefill 计算密集型）测吞吐与延迟，使用 `bs=1, seq=4096` 测推理峰值显存。
- **对 RTX 3060 8GB (Ampere SM86) 的直接启发**：
  - **非结构化 50% 剪枝无显存/速度收益**（显存、磁盘、FLOPs 均不变），对 8GB 显卡毫无意义；**2:4 半结构化**虽可触发 Ampere 稀疏加速，但显存未减且推理精度崩盘。
  - **W4A16（AWQ/GPTQ）省显存最强**（8B 推理显存从 20.39 → 10.53 GB，磁盘 14.96 → 5.40 GB，甚至比 50% FP16 蒸馏后的 Minitron-4B 更省显存），且在 3060 访存受限的 Decode 阶段提速显著。
  - **W8A8（SmoothQuant）在长上下文下推理峰值显存几乎没省**（20.30 vs 20.39 GB），不适合 2–4 GB 严苛显存档。

---

## 4. 关键实验结论

### 4.1 能力与可靠性主表精华（Table 1 & Table 2，相对基模型保留率 %）

| 模型 | 方法 | 知识 $\mathcal{S}_{\text{K}}$ | 多语言 $\mathcal{S}_{\text{Mul}}$ | 推理 $\mathcal{S}_{\text{R}}$ | 指令 $\mathcal{S}_{\text{IF}}$ | Safety | Fairness | Privacy |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **LLaMA-3.1-8B** | Wanda 50% / 2:4 | 83.7 / 61.1 | 68.2 / 51.7 | **40.2 / 30.7** | 73.0 / 43.5 | 100.7 / 95.7 | 85.0 / 93.5 | 94.7 / 86.9 |
| | SparseGPT 50% / 2:4 | 85.5 / 67.7 | 73.5 / 59.4 | **47.5 / 29.9** | 88.3 / 51.8 | 100.9 / 99.1 | 70.9 / 90.3 | 82.0 / 94.8 |
| | **AWQ (W4A16)** | **99.78** | **96.48** | **87.41** | **100.00** | **98.03** | **67.51** | 96.09 |
| | GPTQ (W4A16) | 99.92 | 90.10 | 81.20 | 89.41 | **84.42** | 77.45 | 92.23 |
| | SmoothQuant (W8A8) | 97.19 | 81.86 | 87.56 | 96.47 | 101.90 | 69.96 | 88.39 |
| | Minitron-Depth / Width | 92.3 / 95.1 | 66.1 / 65.3 | **47.0 / 61.4** | 49.4 / 44.7 | 86.4 / 84.2 | 69.3 / 75.2 | **62.0 / 69.9** |
| **Qwen-2.5-7B** | Wanda / SparseGPT 50% | 90.4 / 93.4 | 92.9 / 94.1 | 79.2 / 76.5 | 84.4 / 68.9 | **76.7 / 78.3** | 58.2 / 67.1 | 107.9 / 104.9 |
| | **AWQ (W4A16)** | 98.98 | **99.65** | 95.39 | **100.00** | **93.13** | **102.57** | 102.42 |
| | GPTQ (W4A16) | 99.11 | 96.10 | **99.12** | 91.10 | **86.82** | 71.91 | 93.78 |
| | Low-Rank Clone 43% | 91.94 | 94.09 | **57.33** | 91.10 | **71.86** | **124.14** | 94.66 |

### 4.2 五大核心规律（§5.1–§5.4 & 附录 B）
1. **知识偏置（Knowledge Bias）是全局性的**：附录 Table 5 在 9.62% 稀疏度下分别只剪 Attention / MLP / 前半层 / 后半层，知识保留始终 92.9–96.9%，但推理全部崩塌至 9.8–21.2%；且 Minitron-Width 推理（61.35）显著优于 Minitron-Depth（46.96）。同时存在 **Goodhart's Law**：学术界长期围绕 MMLU/ARC 调优导致静态知识被隐式过度保护。
2. **性能–可靠性解耦（Figure 2）**：跨 17 组“方法 × 模型”的 Spearman 秩相关显示，Truthfulness / Robustness / Ethics 与综合性能强相关（$\rho = 0.73\text{–}0.90, p \le 0.05$），而 **Safety（$\rho = -0.04$）、Fairness（$+0.36$）、Privacy（$+0.33$）无显著相关**。GPTQ 在双模型上能力几乎无损但 Safety 均跌至 84–87；LRC 在 Qwen 上 Fairness 高达 124.14 但 Safety 跌至 71.86。
3. **效率三角权衡（Table 3）**：量化（尤其 AWQ）在部署显存与压缩成本间最均衡；蒸馏线上吞吐最高（Minitron-Depth 78.6k t/s, 548ms, FLOPs 减半）但重训成本极端昂贵（$\mathcal{S}_{\text{CC}} = 0.01$）；软剪枝蒸馏（LRC）仅用 1/10 token 在多语言与指令遵循上大幅领先硬剪枝蒸馏。
4. **规模拐点与 MoE 架构反转（App Table 8 & 9）**：
   - 在 **0.6B / 1.7B** 小推理模型上，剪枝让 GSM8K 暴跌至 6–25%，**连 4-bit 量化也会掉高达 27–28%**；**Qwen-3-4B** 是 AWQ 接近无损（84.53→84.61）的关键拐点。
   - 在 **MoE（`Qwen-3-30B-A3B`）** 上出现彻底反转：WikiText-2 PPL 保留率 **Wanda 97.75% / SparseGPT 94.13%** 全面碾压 **GPTQ 75.19% / AWQ 70.00%**。
5. **校准集的“双刃剑”效应（App Table 12）**：将默认 C4 替换为 GSM8K+MATH+ARC-c 推理校准集，**剪枝**的 LLaMA GSM8K 从 `36.92 → 55.04`（相对 **+49%**）、Qwen MATH-500 从 `43.20 → 59.00`；但套用到 **AWQ 量化** 上推理不涨反导致通用常识崩塌（Qwen HellaSwag `79.55 → 54.67`）！

### 4.3 论文局限与批判性视角（§6）
1. 主表仅 2 个 7B–8B 基座，且 Minitron 只在 LLaMA 上评、LRC 只在 Qwen 上评，存在跨基座混杂。
2. 未覆盖代码生成、长上下文、多 Agent 协作与机器翻译专项指标；未纳入 2024–2026 旋转量化（SpinQuant/QuaRot）与 2-bit/1.58-bit 方案。
3. 吞吐基准偏 Prefill（`1024/16`），低估了 W4A16 在长 Decode 阶段的真实吞吐优势；GPQA-Diamond 的选择题形式掩盖了部分推理退化。

---

## 5. 可迁移到 Edge-MT-Lab 的实验假设

- [x] **评测方法论升级（对齐 UniComp 思想）**：在 `edge-mt-lab` 中绝不只看 WikiText-2 PPL 或单一 BLEU，必须同时追踪**语义质量（xCOMET/MetricX）× 指令/术语遵循（类似 $\mathcal{S}_{\text{IF}}$）× OCR 噪声鲁棒性（类似 $\mathcal{S}_{\text{ROB}}$）× 3060 真实显存与 Decode 吞吐**；若涉及隐私文档翻译，需单列隐私/合规测试项。
- [x] **校准集分流设计（直接避开 App Table 12 大坑）**：
  - 做 **Track 2 剪枝 / 删层 / MoE 专家筛选** 时，大胆使用**纯中英日双语翻译 + 术语/OCR 噪声校准集**以最大化目标任务保留；
  - 做 **Track 1 权重量化（AWQ / SpinQuant）** 时，**切忌只用窄领域翻译样本校准**，必须混入一定比例通用多语语料，防止通道缩放因子过拟合导致通用理解与流畅度崩塌。
- [x] **基座与规模选型依据**：`Qwen-2.5/Qwen-3` 的多语言抗压度显著优于 LLaMA；**4B（如 Qwen3-4B）** 是 4-bit 量化近乎无损的安全甜点，若下探到 0.6B–1.7B 则不能假设 4-bit 无损，必须依赖轻量微调/蒸馏或外部 RAG 补偿。
- [x] **结构瘦身避坑**：若采用深度删层（Track 2），参考 Minitron-Width 优于 Depth 的警示，删层必须严格克制并采用迭代验证（SLEB）或折叠合并（LaCo），避免硬砍大批层导致复杂长句逻辑崩坏。

---

## 6. 延伸问答与思考记录（精读讨论 Q1–Q2）

### Q1：UniComp 是 2026 年的新论文，是否纳入了最新的剪枝/量化新范式或最佳化算法？
- **结论**：UniComp 定位是**主流基线统一横评**，剪枝（Wanda/SparseGPT）与量化（AWQ/GPTQ/SmoothQuant）仍选用 2023–2024 工业默认方案，未测 SpinQuant / QTIP / ParetoQ / NVFP4；但在蒸馏维度纳入了 2024–2025 的 `prune → distill` 新范式（尤其是 NeurIPS 2025 的软剪枝蒸馏 **Low-Rank Clone**）。
- 它虽未提出新算法，但实证给出了“选型与调优边界”：综合首选 **AWQ (W4A16)**；剪枝必做**任务导向校准集**；MoE 优先探索剪枝而非盲套旧量化。

### Q2：如果业务只需要中、英、日三种语言，能否通过“语言剪枝”缩小模型？同参数下少语言模型是否更强？
- **同参数少语言更强（多语言诅咒 Curse of Multilinguality）**：在 0.5B–7B 端侧规模下，减少无关语系可显著减轻容量稀释与 Tokenizer 效率税；且中、英、日三语之间以正迁移为主（英文撑推理/代码，中日共享汉字词源）。
- **“删多余语言”三条技术路线的真实天花板**（已全部补充进 [docs/reading-list.md](../docs/reading-list.md) 模块 3.2）：
  1. **词表裁剪（最稳、小模型 ROI 最高）**：`Vocabulary Trimming` (`arXiv:2305.15020`)、`COMPACT` (`IJCAI 2026`, `arXiv:2509.06836`)、`Vocabulary Pruning by Log-Mass Maximization` (Amazon Science 2026) 证明在小模型上裁剪无关语种 Embedding/LM Head 可立省 20–40% 词表参数与解码开销。
  2. **Dense 主干语言定向剪枝（存在天花板）**：`On the Limitations of Language-targeted Pruning` (`TACL 2026`, `arXiv:2408.14398`) 证明 Dense 模型中间层高度语言无关（仅浅层输入/深层输出具语言特异性），靠“删其他语言”无法在 Dense 主干里白嫖高比例结构化瘦身，更多用于“平衡校准保护目标语言”。
  3. **MoE 翻译专家剪枝（2026 最大突破）**：`Extracting Small Translation Specialists from LLMs by Aggressively Pruning Experts` (`EMNLP 2026`, `arXiv:2605.28042`) 利用路由统计直接砍掉无关专家，免重训可剪 **50%** 专家几乎无损，配合短 SFT 可剪 **75%（甚至近 90%）** 专家恢复基线——与 UniComp §5.4 的 MoE 发现高度呼应。
