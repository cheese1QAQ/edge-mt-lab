# Edge-MT-Lab 可扩展可视化知识图谱与知识库（`knowledge_base/`）

本目录是整个研究实验室的**统一可维护知识图谱与知识库**。采用 **「结构化 YAML 知识源 + Python 校验编译器 + 单文件离线可视化应用」** 架构——以后每精读一篇新论文，只需新增一个 YAML 文件并执行 `make kb`，所有论文的概念、算法、实验数据与跨论文关联都会自动合并到**同一个可视化知识库**中，无需修改任何 HTML/JS 代码。

---

## 目录结构

```text
knowledge_base/
├── ontology.yaml                          # 统一本体：8 类节点、8 种语义关系、8 大知识域
├── concepts/                              # 跨论文复用的底层共享概念与瓶颈节点
│   └── core-llm-efficiency.yaml
├── papers/                                # 【增量维护区】每篇已读论文对应一个独立 YAML
│   ├── _template.yaml                     # 新论文标准模板（下划线开头，构建器自动忽略）
│   └── 00-llm-compression-survey-2024.yaml
└── dist/                                  # `make kb` 自动编译生成的产物（请随 PR 一并提交）
    ├── knowledge-graph.json               # 合并校验后的统一图谱 JSON（可供脚本/RAG 消费）
    └── index.html                         # 零 CDN 依赖的离线多视图可视化应用（双击即开）
```

---

## 以后读完新论文，如何维护同一个可视化知识库？（3 步法）

### 第 1 步：复制模板新建论文 YAML
按 `notes/README.md` 相同的 `<module>-<short-name>-<year>.yaml` 命名规则复制模板：

```bash
cp knowledge_base/papers/_template.yaml knowledge_base/papers/02-smoothquant-2023.yaml
```

### 第 2 步：填写新论文知识并复用已有节点 ID
- **复用已有节点自动合并**：若新论文补充了已有概念或算法（例如 `bottleneck:activation-outliers`、`method:smoothquant`、`method:awq`），只需填写**相同的 `id`**。编译器会自动：
  - 将新论文追加到 `source_papers`（形成跨论文溯源）；
  - 去重合并 `key_details`、`tags`、`references` 与补充讲解；
  - 校验 `type` 与 `domain` 一致性，防止本体污染。
- **建立跨论文语义连边**：在 `edges` 中使用 `solves` / `combines_with` / `inspires` / `mitigates` / `tradeoff_with` 等关系，把新论文的方法与既有瓶颈或前序方法连起来（例如 `method:spinquant --inspires--> method:quip`）。
- **追加实验基准**：在 `benchmarks` 中填写新论文关键结果，自动汇入可视化页面的「论文与实验矩阵」。

### 第 3 步：一键校验并重新生成可视化知识库

```bash
make kb          # 校验 YAML、跨论文合并并生成 dist/knowledge-graph.json 与 dist/index.html
make check       # 运行 ruff + mypy --strict + pytest（含知识库引用完整性与产物同步测试）
```

完成后直接在浏览器双击打开 [`knowledge_base/dist/index.html`](dist/index.html) 即可体验更新后的统一知识图谱！

---

## 可视化知识库内置 4 大联动视图

1. **🕸️ 知识图谱（Graph View）**：支持「分域鸟瞰（大库不打结）」与「力导向关系网络（节点可拖拽）」双布局切换；点击/悬停节点高亮 1-hop 邻域与中文语义关系标签；支持按论文、节点类型、标签（盲点/Colab/3060/免重训）实时筛选。
2. **📚 知识库卡片（Catalog View）**：按知识域分组浏览与全文检索所有知识卡片，支持一键图谱定位。
3. **📊 论文与实验矩阵（Papers & Benchmarks）**：按论文总览入库文献与一键隔离单篇子图，下方汇总跨论文实验对照表。
4. **⚡ 盲点扫盲路径（Study Checklist）**：按优先级串联高频核心盲点，支持本地 `localStorage` 持久化勾选进度。
