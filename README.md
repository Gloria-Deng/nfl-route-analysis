# NFL 路线族体测追踪与时空防守间距分析

围绕 **NFL Big Data Bowl 2027（Analytics Track）** 构建的独立统计分析工程，探究职业球探体测（NFL Combine）运动学指标与真实比赛中外接手在传球出手瞬间的防守间距表现之间的跨赛季因果关系。

---

## 核心发现

- **样本规模**：覆盖 **83 名外接手、31,035 条完整传球路线**。
- **反直觉但稳健的路线族分化**：体测再加速（re-acceleration）能力与接球点防守间距的标准化关联在路线族之间呈现相反符号：
  - **FLAT 路线**：**+0.0915**（快速二次加速直接转化为横向摆脱空间）
  - **CROSS 路线**：**+0.0660**（逐个留出赛季前向复验 `2/3` 次维持正号）
  - **OUT 路线**：**-0.0588**（逐个留出赛季前向复验 `3/3` 次维持负号，受协防结构与防区收缩约束）
- **度量学与统计学陷阱纠偏**：
  - 跨位置混合计算体测折半信度会人为虚高相关性，项目实现了**位置内分拆信度检验**（详见 `figures/fig_reliability_pooled_vs_within.png`）。
  - 针对按球员整群重采样场景，实现了**全重拟合群自助法（Full-Refit Cluster Bootstrap）** 与 **加权 Frisch–Waugh–Lovell (FWL)** 快速等价求解，并附带矩阵秩亏损诊断与完整单元测试。

---

## 仓库结构

```text
nfl-route-analysis/
├── analysis/
│   └── bdb27_r8_forward_validated.py   # 主分析管线：信度检验、分路线回归、留一赛季前向验证
├── bootstrap_diagnostics/
│   ├── bootstrap_methods.py            # 固定残差 vs 全重拟合 vs 加权 FWL 群自助法实现
│   ├── design_diagnostics.py           # 控制变量矩阵秩诊断与稀疏类别基准坍缩检查
│   ├── synthetic_check.py              # 合成群组数据等效性校验脚本
│   ├── test_bootstrap_methods.py       # 群自助法单元测试
│   └── test_design_diagnostics.py      # 回归设计矩阵诊断单元测试
├── figures/
│   ├── fig_forward_validation.png      # 留一赛季前向验证结果对比图
│   ├── fig_reliability_pooled_vs_within.png
│   └── r8_forward_validation.csv       # 各路线族跨赛季验证明细表
├── requirements.txt
└── LICENSE
```

---

## 快速开始

### 1. 安装依赖

```bash
pip install -r requirements.txt
```

### 2. 运行主分析流程

将官方比赛追踪与体测数据置于 `data/` 后执行（输出自动写入 `results/`）：

```bash
python analysis/bdb27_r8_forward_validated.py --data-dir data --output-dir results
```

### 3. 运行统计诊断单元测试

```bash
python -m unittest discover -s bootstrap_diagnostics -p "test_*.py" -v
```
