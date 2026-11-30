# 论文精读笔记库

本目录用于系统沉淀 [前沿文献精读清单](../docs/reading-list.md) 中的论文笔记与技术拆解，并通过 [跨论文知识图谱](knowledge-graph.md) 持续串联各篇论文的核心结论与演进脉络。

## 命名规范

推荐按 `<module>-<short-name>-<year>.md` 存放，例如：
- `01-qwen3-2025.md`
- `01-transmla-2025.md`
- `02-spinquant-2025.md`
- `02-paretoq-2025.md`
- `03-adaptivocab-2025.md`
- `04-marlin-2024.md`
- `05-ragtrans-2024.md`
- `06-deepseek-ocr-2025.md`

使用 [统一论文笔记模板](templates/paper-note.md) 开始新笔记。

## 阅读进度追踪（核心 🔴 精读优先）

| 模块 | 论文 | 链接 | 状态 | 笔记文件 |
| :---: | :--- | :--- | :---: | :--- |
| 0 | A Survey on Model Compression for LLMs | [arXiv:2308.07633](https://arxiv.org/abs/2308.07633) | `[x]` 已读 | [00-llm-compression-survey-2024.md](00-llm-compression-survey-2024.md) · [交互脑图](00-llm-compression-survey-2024-mindmap.html) |
| 0 | UniComp Unified Compression Eval | [arXiv:2602.09130](https://arxiv.org/abs/2602.09130) | `[x]` 已读 | [00-unicomp-2026.md](00-unicomp-2026.md) · [交互脑图](00-unicomp-2026-mindmap.html) |
| 1 | Qwen3 Technical Report | [arXiv:2505.09388](https://arxiv.org/abs/2505.09388) | `[ ]` 待读 | - |
| 1 | DeepSeek-V2 (MLA + MoE) | [arXiv:2405.04434](https://arxiv.org/abs/2405.04434) | `[ ]` 待读 | - |
| 1 | DeepSeek-R1 (RL & Distillation) | [arXiv:2501.12948](https://arxiv.org/abs/2501.12948) | `[ ]` 待读 | - |
| 1 | TransMLA | [arXiv:2502.07864](https://arxiv.org/abs/2502.07864) | `[ ]` 待读 | - |
| 2 | SmoothQuant | [arXiv:2211.10438](https://arxiv.org/abs/2211.10438) | `[ ]` 待读 | - |
| 2 | AWQ | [arXiv:2306.00978](https://arxiv.org/abs/2306.00978) | `[ ]` 待读 | - |
| 2 | QLoRA | [arXiv:2305.14314](https://arxiv.org/abs/2305.14314) | `[ ]` 待读 | - |
| 2 | SpinQuant | [arXiv:2405.16406](https://arxiv.org/abs/2405.16406) | `[ ]` 待读 | - |
| 2 | QTIP | [arXiv:2406.11235](https://arxiv.org/abs/2406.11235) | `[ ]` 待读 | - |
| 2 | ParetoQ | [arXiv:2502.02631](https://arxiv.org/abs/2502.02631) | `[ ]` 待读 | - |
| 2 | EvoPress (逐层进化混合压缩) | [arXiv:2410.14649](https://arxiv.org/abs/2410.14649) | `[ ]` 待读 | - |
| 2 | BitStack (单权重动态弹性显存) | [arXiv:2410.23918](https://arxiv.org/abs/2410.23918) | `[ ]` 待读 | - |
| 2 | Prune-then-Quantize or Quantize-then-Prune? | [arXiv:2603.18426](https://arxiv.org/abs/2603.18426) | `[ ]` 待读 | - |
| 3 | SLEB (迭代式逐层消除) | [arXiv:2402.09025](https://arxiv.org/abs/2402.09025) | `[ ]` 待读 | - |
| 3 | Minitron Pruning & Distillation | [arXiv:2407.14679](https://arxiv.org/abs/2407.14679) | `[ ]` 待读 | - |
| 3 | SVD-LLM V2 | [arXiv:2503.12340](https://arxiv.org/abs/2503.12340) | `[ ]` 待读 | - |
| 3 | AdaptiVocab | [arXiv:2503.19693](https://arxiv.org/abs/2503.19693) | `[ ]` 待读 | - |
| 3 | Extracting Small Translation Specialists (MoE 专家剪枝) | [arXiv:2605.28042](https://arxiv.org/abs/2605.28042) | `[ ]` 待读 | - |
| 3 | COMPACT (词表 + FFN 联合剪枝) | [arXiv:2509.06836](https://arxiv.org/abs/2509.06836) | `[ ]` 待读 | - |
| 3 | On the Limitations of Language-targeted Pruning | [arXiv:2408.14398](https://arxiv.org/abs/2408.14398) | `[ ]` 待读 | - |
| 3 | Vocabulary Pruning by Log-Mass Maximization | [Amazon Science (2026)](https://www.amazon.science/publications/which-tokens-can-a-device-afford-to-score-vocabulary-pruning-by-log-mass-maximization) | `[ ]` 待读 | - |
| 3 | Vocabulary Trimming (多语言词表裁剪) | [arXiv:2305.15020](https://arxiv.org/abs/2305.15020) | `[ ]` 待读 | - |
| 4 | MARLIN (Ampere 4-bit Kernel) | [arXiv:2408.11743](https://arxiv.org/abs/2408.11743) | `[ ]` 待读 | - |
| 4 | SGLang (RadixAttention) | [arXiv:2312.07104](https://arxiv.org/abs/2312.07104) | `[ ]` 待读 | - |
| 4 | KIVI (2-bit KV Cache) | [arXiv:2402.02750](https://arxiv.org/abs/2402.02750) | `[ ]` 待读 | - |
| 4 | PyramidKV (金字塔逐层 KV 分配) | [arXiv:2406.02069](https://arxiv.org/abs/2406.02069) | `[ ]` 待读 | - |
| 4 | EAGLE-3 | [arXiv:2503.01840](https://arxiv.org/abs/2503.01840) | `[ ]` 待读 | - |
| 5 | ALMA / Seed-X / TranslateGemma | [arXiv:2601.09012](https://arxiv.org/abs/2601.09012) | `[ ]` 待读 | - |
| 5 | kNN-MT / RAGtrans / Terminology | [arXiv:2412.04342](https://arxiv.org/abs/2412.04342) | `[ ]` 待读 | - |
| 5 | xCOMET | [arXiv:2310.10482](https://arxiv.org/abs/2310.10482) | `[ ]` 待读 | - |
| 6 | DeepSeek-OCR | [arXiv:2510.18234](https://arxiv.org/abs/2510.18234) | `[ ]` 待读 | - |
| 6 | PaddleOCR-VL | [arXiv:2510.14528](https://arxiv.org/abs/2510.14528) | `[ ]` 待读 | - |
