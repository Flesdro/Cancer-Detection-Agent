# 癌症识别 + 诊断 Agent

一个**多模态肿瘤辅助诊断 Agent**，融合两篇毕业设计论文的算法流程，由 LLM（Claude）作为协调大脑，把深度学习诊断通路封装成可调用工具，实现「上传影像 → 自动识别病灶 → 量化诊断 → 出具报告 → 多轮问答」的端到端闭环。

## 灵感来源（两篇论文）

| 论文 | 借鉴的核心流程 | 在本项目中的落地 |
|------|----------------|------------------|
| 《基于深度学习的肺癌辅助诊断平台》 | CT 预处理 → 3D 结节检测 → 3D U-Net 分割 → 直径/体积/恶性概率量化 | `core/pipelines/lung_ct.py` |
| 《基于深度学习的癌症治疗反应预测系统》 | 病理切片 → DeepPT(ResNet50+AE+MLP) 预测基因表达 → ENLIGHT 计算用药匹配分数 EMS | `core/pipelines/pathology.py` + `enlight.py` |

两篇论文一个负责**识别（病灶在哪、是不是癌）**，一个负责**诊断（分子分型、该用什么药）**，本 Agent 把它们整合为统一的诊断决策闭环。

## 架构

```
                    ┌─────────────────────────────┐
   影像 + 医生问题 → │   Agent 协调大脑 (Claude)    │  orchestrator.py
                    │  判断模态 → 调度工具 → 写报告 │
                    └───────────┬─────────────────┘
                                │ function-calling (tools.py)
              ┌─────────────────┼──────────────────┐
              ▼                 ▼                  ▼
       detect_modality     run_lung_ct        run_pathology
                                │                  │
                    ┌───────────┘          ┌───────┘
                    ▼                       ▼
        肺部CT通路 (论文2)          病理通路 (论文1)
        预处理→检测→分割→量化      DeepPT→基因表达→ENLIGHT→EMS
                    │                       │
                    └──── 结构化结果 ───────┘
                                │
                          诊断报告 + 风险分层 + 用药/随访建议
```

## 快速开始

```bash
pip install -r requirements.txt          # 仅需 numpy/pillow/scipy 即可运行

# 一键演示（自动生成合成 CT + 病理数据，跑通两条通路）
python demo.py

# 诊断指定影像
python demo.py --image sample_data/demo_ct.npy
python demo.py --image sample_data/demo_pathology.png --question "该患者是否适合PARP抑制剂?"
```

### 启用完整 Agent（Claude 工具调度）

```bash
export ANTHROPIC_API_KEY=sk-ant-...
python demo.py      # Agent 会自主判断模态、调用工具、综合撰写报告并回答问题
```

## 优雅降级设计

项目分三档后端，**自动选择**，保证任何环境都能跑：

| 能力 | 启用条件 | 行为 |
|------|----------|------|
| 真实深度模型 | 安装 `torch`/`torchvision` + 训练权重 | 用 `core/models.py` 的 ResNet50 / 3D-CNN / U-Net 推理 |
| 影像分析后端 | 仅需 `scipy`/`numpy`/`PIL` | HU阈值+连通域+影像组学，产出与论文一致的量化指标 |
| Agent 调度 | 设置 `ANTHROPIC_API_KEY` | Claude 做工具调度与报告撰写；否则本地确定性模板 |

`core/models.py` 中是**忠实复现两篇论文的真实 PyTorch 网络结构**，可直接接入训练权重升级为生产级模型。

## 目录结构

```
cancer_agent/
├── demo.py                      # 命令行入口 / 端到端演示
├── config.py                    # 全局参数（HU窗、网络维度、EMS阈值…）
├── core/
│   ├── models.py                # DeepPT / NoduleDetector / UNet3D 网络定义（论文复现）
│   └── pipelines/
│       ├── lung_ct.py           # 肺部CT 结节检测+量化通路（论文2）
│       ├── pathology.py         # 病理→基因表达→用药反应通路（论文1）
│       └── enlight.py           # ENLIGHT 药物匹配评分 EMS（论文1公式3-9/3-10）
├── agent/
│   ├── tools.py                 # 工具封装 + Claude function-calling schema
│   └── orchestrator.py          # Agent 大脑：LLM模式 / 本地模式 + 报告渲染
└── sample_data/make_samples.py  # 合成演示数据生成
```

## 重要声明

本项目为**算法演示与科研辅助原型**。缺省的影像分析后端用经典图像处理产出可解释的量化指标用于流程演示，**不是经临床验证的诊断模型**。所有输出仅供临床医生参考，不能替代医生诊断。接入论文所述的 TCGA / LIDC-IDRI 训练权重后方可逼近论文中的诊断性能。
