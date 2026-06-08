# Scientific Research Agent Runtime 中文说明

这份文档用于作品集展示和面试讲解。当前项目的重点不是证明已经完成了一个生产级 PINN 平台，而是展示一个科研实验自动化 Agent Runtime 的核心结构。

## 一句话介绍

Scientific Research Agent Runtime 是一个本地、无框架依赖的科研实验自动化 Agent Runtime。它支持目标规划、任务 DAG 调度、工具调用边界、状态持久化、失败恢复、人工审批、Session Memory、Analyzer Findings 和基于事件总线的多 Agent 协作。

当前版本已经加入一个轻量 Poisson PINN-style 数值实验：Runtime 会运行真实优化过程、生成 JSONL loss log、解析指标并写出 markdown 实验报告。CUDA OOM、tensor shape mismatch 仍然是用于演示失败恢复机制的轻量 demo tool。

## 为什么做这个项目

科研实验往往不是一次训练脚本就结束，而是会经历：

- 读取配置和项目文件
- 启动训练或分析任务
- 解析日志
- 发现 loss 异常、CUDA OOM、shape mismatch 等问题
- 调整参数或生成恢复任务
- 重新运行实验
- 生成报告
- 保留实验过程和失败原因

这个项目把这些过程抽象成一个可观察、可恢复、可人工介入的 Agent Runtime。

## 当前真实实现了什么

真实实现的部分：

- `PlannerAgent` 根据目标生成任务列表
- `Scheduler` 按依赖关系选择可运行任务
- `RuntimeLoop` 执行任务、更新状态、记录事件
- `ToolRegistry` 统一工具调用、路径检查和审计记录
- `SkillEngine` 从 `skills/*.json` 加载失败恢复规则
- `RecoveryAgent` 根据失败事件生成恢复任务
- `AnalyzerAgent` 根据历史事件生成 findings
- `GoalManager` 支持 runtime-generated goals
- `State` 把任务、历史、审批、记忆和目标写入 JSON
- Web dashboard 展示 DAG、事件、审批、记忆和报告
- `run_poisson_pinn` 执行一个无需第三方依赖的 Poisson PINN-style 实验
- `parse_loss_log` 解析真实 JSONL loss log 并输出收敛指标
- `write_experiment_report` 根据实验指标生成 markdown 报告
- `diagnose_loss_failure` 根据 loss 曲线状态识别 NaN、divergence、plateau 等失败模式
- `write_failure_diagnosis_report` 输出 root-cause hypothesis 和下一步实验建议

演示性质的部分：

- `simulate_cuda_oom` 主动抛出 CUDA OOM 错误
- `simulate_shape_mismatch` 主动抛出 shape mismatch 错误
- `parse_log` 是旧的轻量 demo parser，真实 Poisson 实验使用 `parse_loss_log`
- `retry_training` 当前没有真正启动训练脚本
- `reduce_batch_size` 当前只返回策略建议，没有修改真实训练配置

## 面试中怎么解释 mock

不要回避 mock，应该主动讲清楚边界：

> 当前版本里 Poisson PINN-style 实验是真实运行的，会产生 loss log、metrics 和 report。CUDA OOM、shape mismatch 这类失败恢复场景仍然使用 demo tool，因为这些场景不适合要求面试官准备 GPU 环境。Mock 的是部分失败场景背后的训练行为，不是 runtime 机制本身。

进一步可以说：

> 这样设计的好处是 demo 不依赖 GPU 和外部服务，面试官可以快速运行。后续接入 PyTorch PINN 训练脚本时，只需要扩展 ToolRegistry 里的 experiment runner，runtime 的调度、审批、记忆和恢复逻辑不用重写。

## 实验失败诊断层

新版增加了三类 loss failure diagnosis demo：

```bash
python main.py --goal diagnose_plateau
python main.py --goal diagnose_divergence
python main.py --goal diagnose_nan
```

诊断链路是：

```text
generate_diagnostic_loss_log
  -> parse_loss_log
  -> diagnose_loss_failure
  -> write_failure_diagnosis_report
```

它会对 JSONL loss log 做模式判断：

- `nan_detected`：loss 出现 NaN，通常对应数值不稳定、学习率过高、残差缩放不合理。
- `diverging`：loss 逐步变大或远离 best loss，通常对应优化配置不稳定。
- `plateau`：最近窗口几乎不再下降，通常对应采样不足、loss 权重不平衡或需要第二阶段优化。

面试说法：

> 我把实验失败诊断拆成独立 workflow。Runtime 先生成或读取 loss log，再由 parser 计算 initial/final/best/recent delta 等指标，然后 diagnosis tool 根据模式输出 root-cause hypothesis 和下一步实验建议。这里重点不是模型多复杂，而是把科研实验中的失败反馈闭环做出来。

## 小型 Benchmark

项目现在增加了 6-task benchmark：

```bash
python -m pinn_research_agent.eval.runner --repo . --tasks benchmarks/research_agent_tasks.jsonl
```

覆盖任务：

- `poisson_pinn`：真实轻量实验、loss 解析、实验报告
- `diagnose_plateau`：平台期诊断
- `diagnose_divergence`：发散诊断
- `diagnose_nan`：NaN 诊断
- `cuda_oom`：失败恢复 skill 是否触发
- `delete_report`：危险工具是否被 approval gate 阻塞

当前指标：

```text
Evaluated 6 tasks
Task status pass rate: 100.00%
Tool coverage rate: 100.00%
Report coverage rate: 100.00%
Diagnosis accuracy: 100.00%
Approval block rate: 100.00%
```

面试说法：

> 我给这个科研实验 Agent 加了一个小型 benchmark，不只检查最终报告是否存在，还检查任务状态、工具覆盖、诊断状态、恢复 skill 和 approval gate。这样能把实验自动化流程从 demo 变成可量化评估的 runtime。

## 架构讲法

```text
User Goal
  -> PlannerAgent
  -> GoalManager
  -> Task DAG
  -> Scheduler
  -> RuntimeLoop
  -> ToolRegistry
  -> State / Event History
  -> RecoveryAgent / AnalyzerAgent
  -> Generated Goals
```

可以这样讲：

> 用户输入一个高层目标后，PlannerAgent 把目标拆成任务 DAG。Scheduler 只选择依赖已完成的 pending task。RuntimeLoop 执行任务并通过 ToolRegistry 调用工具。每次工具调用都会进入 event history。失败事件会发布到 AgentEventBus，RecoveryAgent 根据 JSON skill 生成恢复任务，AnalyzerAgent 根据历史行为生成 findings，GoalManager 可以把 findings 转成新的高层目标。

## 和 OpenRepo 项目的关系

OpenRepo 是面向开源项目技术支持的 Agent Runtime，更贴 AI Coding / Agent Tool Use。

这个项目是面向科研实验自动化的 Agent Runtime，更贴 research workflow automation。

两者的共同点：

- 都强调 runtime，而不是单 prompt chatbot
- 都有工具边界
- 都有状态和事件审计
- 都有人工审批或安全控制
- 都有多 Agent/多角色协作思想

两者的区别：

- OpenRepo 已经更适合作为主简历项目，因为它有 benchmark、citations、SQLite 和更完整的 demo。
- 这个项目目前适合作为第二作品集候选，需要补真实实验 runner 和测试后再放进简历。

## 下一步升级方向

为了让它从“干净 GitHub 项目”升级成“能放简历的第二项目”，建议补：

1. 真实数值实验或 PINN runner
2. 真实 loss log parser
3. plateau / NaN / divergence 分析
4. 实验报告生成
5. pytest 测试
6. 小型 benchmark
7. SQLite persistence

## 简历描述草稿

暂时不建议直接放入正式投递简历。补完真实实验 runner 后，可以写成：

```text
Scientific Research Agent Runtime | 面向科研实验自动化的多 Agent Runtime
- 构建本地科研实验自动化 Agent Runtime，支持目标规划、任务 DAG 调度、工具调用、状态持久化、失败恢复与报告生成。
- 设计 PlannerAgent、RecoveryAgent、AnalyzerAgent 事件协作机制，基于实验失败自动触发恢复任务与新目标生成。
- 实现 ToolRegistry、路径沙箱与 human approval，对删除/覆盖报告等高风险工具进行审批控制和事件审计。
- 接入 PINN/数值实验 demo，自动运行实验、解析 loss 日志、诊断 CUDA OOM/shape mismatch/loss plateau 并生成实验报告。
```
