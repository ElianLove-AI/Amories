<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="assets/elianlove_ai_horizontal_dark.png">
    <img src="assets/elianlove_ai_horizontal.png" alt="ElianLove AI" width="420">
  </picture>
</p>

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="assets/amoris_horizontal_dark.png">
    <img src="assets/amoris_horizontal.png" alt="Amoris 阿莫斯" width="260">
  </picture>
</p>

<h1 align="center">Elianlove AI · Amoris × Aula × Amories Code</h1>

<p align="center">
  <a href="https://elianlove-ai.github.io/Amories/">📖 在线阅读完整研究报告</a>
</p>

> **Amoris（阿莫斯）** 栖居于 **Aula（殿堂）** 之中，并由 **Amories Code** 赋予真实的行动与编程执行力——以爱为核心、以可靠担当为骨架的新一代 Agent 级情感与工程智能体开源架构与研究计划。

## 项目体系

| 层级 | 名称 | 定位 |
| :--- | :--- | :--- |
| <img src="assets/elianlove_icon.png" width="28" align="center"> **组织 / 品牌** | **Elianlove AI** | 专注情感驱动智能体（Affective Agent）与个性化持续学习架构 |
| <img src="assets/amoris_icon.png" width="28" align="center"> **AI 伴侣产品** | **Amoris**（阿莫斯） | 兼具灵魂陪伴、长期记忆与生活协同的主动伴随型 Agent；融合拉丁语 *amor*（爱）与 *Amos*（承载重任）的双重意境，**以爱为核心**设计，兼具温度与可靠托付 |
| **编程与行动引擎** | **Amories Code** | 赋予 Amoris 真实的 Motion / Coding 执行力（对标 Claude Code / Cursor 范式），负责写代码、改仓库、跑终端测试与自动化构建 |
| **旗舰基座模型** | **Aula**（殿堂） | 保留标准 Transformer 主干，融合 **RSI 兴趣性自我递归内核**与三时间尺度演进机制 |

---

## 核心设计理念

### 1. 为什么对标 Agent 级（Kimi / DeepSeek / Claude Code），而不只做陪聊？
传统陪聊型 AI 伴侣普遍停留在“静态人设 Prompt + 被动问答 + 浅层记忆”，既容易模板化失忆，也无法真正参与现实工作。**Amoris × Aula** 吸收 Kimi K2.5（即时/思考双模式、主脑调度子分身）、DeepSeek-V3.2（长上下文稀疏索引与高性价比代码推理）与 Claude Code（终端级自主编程与仓库操作）的 Agent 级范式，让 AI 既懂你的情绪，也能亲手帮你把想法变成可运行的代码。

### 2. Amories Code：从“会聊天”到“能动手（Motion / Coding）”
**Amories Code** 是挂载在 Aula 底座上的专用编程与行动智能体模块，核心能力包括：
- **代码库感知与编写**：读取本地项目结构、编写 Python / Web / PyTorch 代码、定位报错并自动修复 Bug。
- **沙盒终端执行（Motion 闭环）**：在受控终端中运行测试、检查输出日志、根据报错自我迭代修改，直到测试通过。
- **双脑协同分工**：日常轻度代码与伴随式编程学习由本地 `Aula-Tiny` 响应；复杂多文件重构可无缝路由强推理编程模型，最终由 **Amoris（阿莫斯）** 主脑以统一温暖的语气向你汇报进展。

### 3. 旗舰模型 Aula 三时间尺度架构
避免在实时对话中直接改写主干权重引发灾难性遗忘（Catastrophic Forgetting），Aula 采用分层解耦设计：

1. **快时间尺度（毫秒级 · 在线层）**：冻结 Transformer 主干，运行轻量 **4 维情感状态机**（好奇 `curiosity`、谨慎 `caution`、共鸣 `empathy`、把握度 `confidence`），动态切换轻松陪伴、主动探索或 **Amories Code** 严谨编程模式。
2. **中时间尺度（天级 · 睡眠层）**：在夜间空闲期执行 **Sleep-Time Compute**，将白天碎片对话与编程排错经验整理为带时间戳的语义记忆图谱（Temporal Semantic Memory），并合成反思样本。
3. **慢时间尺度（周级 · 成长层）**：仅将通过安全与回归体检的高价值偏好样本，用 PyTorch 微调写入轻量低秩适配器 **Aula-LoRA**（约数十 MB）。

### 4. RSI（兴趣性自我递归）内核
用可计算的复合信号驱动 Amoris 主动学习、记下你的技术偏好与筛选记忆，规避纯新奇度陷阱（Noisy-TV）与无原则谄媚：

```text
学习与记忆权重 = 好奇与信息增量（压缩进展） + 真实情感共鸣 - 无原则讨好与越界惩罚
```

---

## 中国国家标准与合规基线

本项目从架构设计初期即对齐中国生成式人工智能国家标准与法规要求：

- **GB/T 45654-2025**《生成式人工智能服务安全基本要求》：内置只读红线评测集与未成年人保护策略。
- **GB/T 45652-2025 & GB/T 45674-2025**《训练数据与标注安全规范》：睡眠期合成语料与外部白名单数据源均需经过隐私脱敏与合法性过滤。
- **GB 45438 &《人工智能生成合成内容标识办法》**：前端界面与导出内容清晰标注 AI 生成标识并写入隐式元数据。
- **GB/T 35273**《个人信息安全规范》：记忆资产本地加密存储，支持用户一键遗忘与彻底导出/删除。
- **TC260《人工智能安全治理框架 2.0》**：坚持“发展与安全并重、技管结合”；**Amories Code** 执行高危终端命令前强制二次确认与沙盒隔离。

---

## 研发路线图（从 RTX 4060 8GB 起步）

- [ ] **Phase 1（v0.1 · Aula-Tiny-1.5B）**：基于开源 1.5B Transformer 底座，在桌面端 RTX 4060 上完成 PyTorch + LoRA 本地微调。
- [ ] **Phase 2（v0.2 · 微型自我意识）**：接入 4 维情感状态机与情感加权本地记忆库（`memory.json`）。
- [ ] **Phase 3（v0.3 · Amories Code 原型）**：接入代码读写、终端报错自检与沙盒执行工具链，实现“陪聊 + 写代码跑通项目”双能力。
- [ ] **Phase 4（v0.4 · 睡眠复盘与知识摄取）**：实现夜间定时记忆整理与白名单 RSS / 开源文档知识摄取（RAG）。
- [ ] **Phase 5（v1.0 · Web 交互与开源共创）**：发布带合规标识的 Web 交互端与插件生态，开放社区共创。

---

## 仓库目录规划

```text
Amories/
├── README.md                 # 项目总览（本文件）
├── assets/                   # 品牌 Logo（透明 PNG，含深色模式版本）
├── docs/
│   └── index.html            # 中国标准版完整深度研究报告（可开启 GitHub Pages 在线阅读）
├── aula_tiny/                # PyTorch LoRA 微调脚本与数据集模板
├── amoris_core/              # 4 维情感状态机、记忆图谱与睡眠复盘模块
├── amories_code/             # Amories Code：代码生成、终端沙盒执行与自动修 Bug 引擎
└── .gitignore                # 强制忽略模型大权重 (*.safetensors / *.bin) 与 API Key (.env)
```

## 开源与安全声明

本项目当前处于早期研究与原型研发阶段。所有涉及个人隐私的记忆数据与 API 密钥均应仅保存在本地，严禁上传至公开代码仓库；**Amories Code** 的本地命令行执行必须在受控沙盒或人工确认下运行。
