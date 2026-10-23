# Imitation Learning 思维导图

采用从左到右的树状布局：中心主题通过公共主干连接六个分支，再展开各分支要点。

```mermaid
---
config:
  theme: base
  layout: elk
  elk:
    mergeEdges: true
    nodePlacementStrategy: NETWORK_SIMPLEX
    forceNodeModelOrder: true
  htmlLabels: true
  themeVariables:
    fontFamily: 'Arial, PingFang SC, Microsoft YaHei, sans-serif'
    fontSize: 18px
    lineColor: '#94a3b8'
  flowchart:
    curve: linear
    nodeSpacing: 22
    rankSpacing: 48
    padding: 16
---
flowchart LR
  imitation["<div style='width:170px;text-align:center'><b>模仿学习</b><br/>Imitation Learning</div>"]

  cloning["<div style='width:170px;text-align:center'><b>行为克隆 BC</b></div>"]
  shift["<div style='width:170px;text-align:center'><b>分布偏移</b></div>"]
  data["<div style='width:170px;text-align:center'><b>数据与交互</b></div>"]
  models["<div style='width:170px;text-align:center'><b>模型与动作设计</b></div>"]
  pretraining["<div style='width:170px;text-align:center'><b>预训练与后训练</b></div>"]
  multitask["<div style='width:170px;text-align:center'><b>多任务与目标条件</b></div>"]

  cloning_notes["<div style='width:390px;text-align:left'>收集专家演示数据<br/>通过最大似然拟合动作分布<br/>根据观测预测动作</div>"]
  shift_notes["<div style='width:390px;text-align:left'>自身动作改变访问的状态分布<br/>偏离专家分布后，错误可能累积<br/>关注最坏情况下的期望累计代价</div>"]
  data_notes["<div style='width:390px;text-align:left'>DAgger：运行 → 标注 → 聚合 → 重训<br/>补充恢复示范与数据增强<br/>人类接管变体：关注标注覆盖</div>"]
  model_notes["<div style='width:390px;text-align:left'>历史输入：补全信息，注意历史偏移<br/>多峰分布：自回归离散化、Flow Matching<br/>动作分块：时间一致性与反馈频率的权衡</div>"]
  pretraining_notes["<div style='width:390px;text-align:left'>Broad data：扩大覆盖、学习通用技能<br/>Narrow data：提供目标任务的高质量示范<br/>广泛预训练与任务后训练相结合</div>"]
  multitask_notes["<div style='width:390px;text-align:left'>目标条件 BC：根据观测和目标预测动作<br/>Hindsight：用实际到达状态重标记目标<br/>HER：将类似重标记思想用于 off-policy RL</div>"]

  imitation --- cloning & shift & data & models & pretraining & multitask
  cloning --- cloning_notes
  shift --- shift_notes
  data --- data_notes
  models --- model_notes
  pretraining --- pretraining_notes
  multitask --- multitask_notes

  classDef root fill:#1e3a5f,color:#ffffff,stroke:#1e3a5f,stroke-width:1px,rx:8,ry:8;
  classDef category fill:#e8f0fa,color:#1e3a5f,stroke:#c2d3e8,stroke-width:1px,rx:6,ry:6;
  classDef detail fill:#f8fafc,color:#334155,stroke:#dce3ec,stroke-width:1px,rx:6,ry:6;
  class imitation root;
  class cloning,shift,data,models,pretraining,multitask category;
  class cloning_notes,shift_notes,data_notes,model_notes,pretraining_notes,multitask_notes detail;
  linkStyle default stroke:#94a3b8,stroke-width:1.5px;
```
