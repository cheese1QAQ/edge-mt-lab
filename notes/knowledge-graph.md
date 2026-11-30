# Edge-MT-Lab 跨论文知识图谱（持续演进）

本文件用于将 [论文精读笔记库](README.md) 中**已精读论文**的核心概念、因果机制、实验证据与待验证假设编织成统一的**跨论文知识图谱**，随着每篇论文精读完成持续增量维护。

> **当前已纳入图谱的精读论文（2 篇）**：
> 1. `[Survey-24]` [A Survey on Model Compression for LLMs](00-llm-compression-survey-2024.md)（TACL 2024, `arXiv:2308.07633`）
> 2. `[UniComp-26]` [UniComp: Unified Compression Evaluation](00-unicomp-2026.md)（EMNLP 2026, `arXiv:2602.09130`）
>
> *同步关联待读前沿分支*：语言/词表/MoE 专家剪枝（`COMPACT`、`TACL 2026 Language-targeted Pruning`、`EMNLP 2026 MoE Translation Specialists` 等，见 [reading-list.md](../docs/reading-list.md) 模块 3.2）。

---

## 一、核心概念与跨论文因果知识图谱

```mermaid
flowchart TD
    ROOT["Edge-MT-Lab 核心约束: RTX 3060 8GB / LLM 2~4 GB / 中英日翻译 + OCR 共存"]

    ROOT --> WALL1["硬件瓶颈一: 显存墙 (权重 / KV Cache / 训练激活) [Survey-24]"]
    ROOT --> WALL2["硬件瓶颈二: 速度墙 (Prefill 算力受限 vs Decode 带宽受限) [Survey-24]"]
    ROOT --> EVAL["评测照妖镜: 拒绝单一 PPL/MMLU 陷阱 [Survey-24 + UniComp-26]"]

    EVAL --> KB["知识偏置 Knowledge Bias: 事实保留但推理/多语言/指令骤降 [UniComp-26]"]
    EVAL --> DEC["性能-可靠性解耦: 能力分无法预测 Safety/Fairness/Privacy [UniComp-26]"]
    EVAL --> EFF["硬件真实账单: 区分线上加速/显存与线下压缩成本 [Survey-24 + UniComp-26]"]

    WALL1 --> P_QUANT["权重量化 Quantization"]
    WALL2 --> P_QUANT
    WALL1 --> P_PRUNE["剪枝 Pruning"]
    WALL1 --> P_KD["知识蒸馏 KD (含 prune->distill)"]
    WALL1 --> P_LR["低秩分解 & 词表/架构瘦身"]

    P_QUANT --> Q_WO["W4A16 仅权重量化 (AWQ/GPTQ): Decode 提速 + 显存减半 [Survey-24 + UniComp-26]"]
    P_QUANT --> Q_WA["W8A8 / W4A4 (SmoothQuant/SpinQuant): 驯服激活离群值, 长文显存省幅弱于 W4A16 [Survey-24 + UniComp-26]"]
    P_QUANT --> Q_KV["KV Cache 量化 (KIVI/KVQuant): Key 按通道, Value 按 token [Survey-24]"]
    Q_WO --> Q_RISK["实证警示: 4B 为近无损拐点; 0.6B-1.7B 仍掉 30%; GPTQ 安全跌至 84-87 [UniComp-26]"]

    P_PRUNE --> PR_UN["非结构化 50% (Wanda/SparseGPT): 通用 GPU 零显存/速度收益 [Survey-24 + UniComp-26]"]
    P_PRUNE --> PR_24["2:4 半结构化: Ampere 硬件提速但推理崩塌 [UniComp-26]"]
    P_PRUNE --> PR_STR["结构化剪枝 (Depth vs Width): Width 推理远优于 Depth [UniComp-26]"]
    P_PRUNE --> PR_MOE["MoE 架构反转: 剪枝 97.8% 碾压旧量化 70-75% [UniComp-26] -> MoE 翻译专家剪枝 (待读)"]

    P_KD --> KD_HARD["硬剪枝+蒸馏 (Minitron): 吞吐最高但重训天价, 隐私退化 [UniComp-26]"]
    P_KD --> KD_SOFT["软剪枝+蒸馏 (Low-Rank Clone): 1/10 token 保多语言/指令, 但安全跌至 71.9 [UniComp-26]"]
    P_KD --> KD_LOSS["白盒/黑盒蒸馏技法: Reverse KL (MINILLM) / On-Policy (GKD) [Survey-24]"]

    P_LR --> LR_SVD["激活感知低秩分解 (ASVD/SVD-LLM): 产物仍稠密, 正交叠加量化 [Survey-24]"]
    P_LR --> LR_VOCAB["中英日词表裁剪 (AdaptiVocab/COMPACT/VT): 斩除小模型 20-40% 词表税 (待读)"]
    P_LR --> LR_MLA["架构替换 (TransMLA/DeepEncoder): 先 FP16 对齐再统一量化 [Survey-24 延伸]"]

    CALIB["校准集双刃剑 Calibration Data [Survey-24 Remark 4 -> UniComp-26 实证拆分]"]
    CALIB -->|"正收益 +49%"| PR_UN
    CALIB -->|"窄分布过拟合: 常识崩塌 -25pp"| Q_WO
```

---

## 二、跨论文核心结论演进与碰撞矩阵

随着论文越读越多，下表专门记录**新论文如何验证、细化甚至推翻旧论文的认知**：

| 核心议题 | `[Survey-24]` (2024 综述认知) | `[UniComp-26]` (2026 实证细化/修正) | 对 `Edge-MT-Lab` 的直接决策 |
| :--- | :--- | :--- | :--- |
| **评测指标设计** | 提出效率 6 指标（含 MFU/实测加速）+ 能力 4 关（PPL/Zero-shot/Reasoning/IF） | 揭示 **Goodhart's Law 知识偏置**（只剪任意局部模块，知识仍留 93–97% 而推理全崩）与 **性能–安全解耦**（Safety $\rho = -0.04$） | `edge-mt-lab bench` 除 xCOMET 外，必测术语遵循、OCR 噪声鲁棒与真机 Decode tok/s；拒绝用 PPL 代表翻译质量 |
| **校准集的作用** | Remark 4：定性指出 PTQ 和剪枝都依赖校准集分布 | **重大分化（App Table 12）**：任务校准集让**剪枝** GSM8K 相对 **+49%**；但同套窄校准集让 **AWQ 量化**通用常识暴跌（HellaSwag `-24.9`） | Track 2 剪枝/删层用纯双语翻译校准；Track 1 量化必须用**通用多语 + 翻译混合校准集**防通道缩放过拟合 |
| **剪枝 vs 量化 vs 蒸馏** | 综述分别总结四范式，尚缺同一基座统一横评 | 统一口径证明：**W4A16 (AWQ)** 综合最优且显存甚至低于 50% 蒸馏模型；非结构化剪枝几乎零硬件收益；蒸馏线上最快但成本极高且可靠性飘忽 | RTX 3060 8GB 主力方案锚定 **W4A16/低比特量化 + 词表裁剪 + 外部 RAG**；不碰非结构化剪枝 |
| **硬剪枝蒸馏 vs 软剪枝蒸馏** | Remark 2：指出“结构化剪枝 + KD”是黄金组合 | 进一步拆出 **Width > Depth**（减层重创推理），且**软剪枝蒸馏（LRC）仅需 1/10 token** 即可在多语言与指令遵循上大幅胜出 | 若在 Track 2 做剪枝蒸馏，优先保留层数/宽度或软初始化，谨慎大段删层 |
| **小模型与架构差异** | 提醒跨论文不能直接比不同尺寸基座 | 量化揭示 **4B 是 4-bit 近无损拐点**（0.6B–1.7B 量化仍掉 ~28%）；**MoE 架构彻底反转**（剪枝 97.8% 胜过旧量化 70–75%） | 3.0 GB 档重点押注 **Qwen3-4B @ 4-bit** 与 **Qwen3-8B @ 2.5~3-bit** 对比；若引入 MoE 则优先评估专家剪枝 |
| **多语言与语种裁剪** | 未专门展开多语言压缩不公平性 | 证实存在**英语偏置**（LLaMA 比 Qwen 退化更重），但高/低资源非英语之间无一致额外差距 | 基座优先选 **Qwen 系列**（多语言抗压远强于 LLaMA）；下一步重点精读词表裁剪与 MoE 翻译专家剪枝 |

---

## 三、待并入的知识图谱节点槽位（后续精读维护清单）

下次精读完以下模块的论文后，直接在本文件增补对应边与对照矩阵行：
- [ ] **模块 1（基座架构）**：`Qwen3`（152K 词表与思考/非思考双模式）、`DeepSeek-V2/R1`（MLA 低秩 KV 与 R1→Qwen 蒸馏）、`TransMLA`
- [ ] **模块 2（前沿量化）**：`SpinQuant`（学习正交旋转）、`QTIP`（2-bit 网格量化）、`ParetoQ`（极低比特缩放律相变）、`EvoPress` / `BitStack`（逐层混合精度与弹性显存）
- [ ] **模块 3（语言/词表/逐层瘦身）**：`SLEB`、`AdaptiVocab`、`COMPACT`、`On the Limitations of Language-targeted Pruning`、`Extracting Small Translation Specialists (MoE)`
- [ ] **模块 4–6（推理系统 × 翻译补偿 × OCR 共存）**：`MARLIN`、`KIVI`、`PyramidKV`、`kNN-MT`、`RAGtrans`、`TranslateGemma`、`DeepSeek-OCR`、`PaddleOCR-VL`
