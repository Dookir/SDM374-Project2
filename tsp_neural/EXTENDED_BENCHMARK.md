# 千城 TSP 扩展评测 · 251 题

在同一张 RTX 4090 上，用六个 `tsp-neural-construct-v2` 冻结配置和课程原生 LEHD 推理 251 道题。七个配置的 1,757 条提交路线均通过合法性校验。发布包收录评测结果、数据清单和评测源码。推理权重见 [v2 模型发布包](https://github.com/Dookir/SDM374-Project2/releases/tag/tsp-neural-construct-v2)。

## 对比结果

各单元格为严格胜过课程原生 LEHD 的题数和 Gap。课程原生 LEHD 行给出基线自身的 Gap。

| 模型 | IRIDIA 均匀 100 题 | INViT 非均匀 16 题 | TSPLIB 7 题 | 合成压力 128 题 |
| --- | ---: | ---: | ---: | ---: |
| 课程原生 LEHD (`course-native`) | 2.4203% | 4.1216% | 2.6516% | 3.0935% |
| 双端学习选端 (`a2-learned`) | 76 胜 · 1.4083% | 10 胜 · **2.8031%** | 6 胜 · 1.6337% | **107 胜 · 2.0018%** |
| 固定右端 (`a2-right`) | **83 胜 · 1.3735%** | 11 胜 · 2.8858% | **7 胜 · 1.2172%** | 94 胜 · 2.2957% |
| 最近邻回程锚点 (`a1-anchor-nearest`) | 81 胜 · 1.4143% | 11 胜 · 2.8252% | 6 胜 · 1.5942% | 101 胜 · 2.2441% |
| 学习回程锚点 (`a1-anchor-learned`) | 82 胜 · 1.4153% | 11 胜 · 2.8252% | 6 胜 · 1.5942% | 100 胜 · 2.2376% |
| SIL＋几何打分 (`sil-current`) | 74 胜 · 1.3793% | 11 胜 · 2.8889% | 4 胜 · 2.0830% | 29 胜 · 4.0146% |
| 原版 LEHD 独立八视图 (`lehd-original`) | **83 胜** · 1.3765% | 11 胜 · 2.8411% | **7 胜 · 1.2172%** | 96 胜 · 2.2931% |

课程原生 LEHD 在每个解码步骤融合八视图分数，生成一条回路。六个 v2 配置分别构造八条回路，按原始距离择短。所有配置的重建次数为零。两种 LEHD 配置使用相同的上游权重。

IRIDIA 和 TSPLIB 使用 `EUC_2D`，以公布的最优长度计算逐题百分比偏差再取平均。INViT 和合成压力集使用浮点欧氏距离，以全组路线长度之和相对全组参考长度之和计算百分比偏差。汇总报告包含逐组胜／平／负、配对 Gap 差的 95% 自举区间及批量吞吐。TSPLIB 逐题计时，其余组批量大小为 8。

## 数据与清单

- **IRIDIA** 包含项目历次评测后剩余的 100 道均匀千城题，参考值为公布的已证最优长度。[IRIDIA 数据](https://iridia.ulb.ac.be/supp/IridiaSupp2017-010/index.html)
- **INViT** 包含项目历次评测后剩余的 16 道千城题。`clustered1`、`clustered2`、`explosion`、`implosion` 各 4 道，参考值为公布的十次 LKH3 中的最短路线。分布级结果对应每类 4 题。[INViT 数据](https://github.com/Kasumigaoka-Utaha/INViT)
- **TSPLIB** 包含 `rat783`、`pr1002`、`u1060`、`vm1084`、`pcb1173`、`rl1304` 和 `nrw1379`。其中 6 题曾出现在课程公开套件，整组作为标准公开基准单列。[TSPLIB 已证最优值](https://comopt.ifi.uni-heidelberg.de/software/TSPLIB95/tsp/TSP-BEST.html)
- **合成压力集** 固定坐标种子 `3742032`，细长条带、抖动网格、不均衡分簇和稀疏外围点各 32 道千城题，按坐标指纹排除项目训练和历次评测中的重复图。参考值取两次离线 LKH3 中的最短合法回路，两次均失败时使用限制搜索宽度的 3-opt 重试。参考长度可用于比较 Gap，逐题胜负按模型与课程基线实际路线配对。

## 发布包与复现

| 文件 | 内容 |
| --- | --- |
| `reports/comparison.json` | 七个配置的完整对比、各子组指标及分题 TSPLIB 结果 |
| `reports/summary.csv` | 四组数据与七个配置的汇总表 |
| `reports/experiment.json` | 推理环境、模型权重和源码校验值、固定实例顺序及坐标和参考长度校验值 |
| `reports/public-splits.json` | IRIDIA、INViT、TSPLIB 的来源、题号、查重和文件校验记录 |
| `reports/synthetic-stress/manifest.json` | 合成题种子、样本指纹、每题参考长度和参考生成状态 |
| `reports/status.json` | 本次评测完成状态 |
| `SHA256SUMS` | 包内文件 SHA-256 校验值 |

评测入口为 [run_extended_eval.sh](run_extended_eval.sh)，实现位于 [extended_eval.py](extended_eval.py)、[extended_splits.py](extended_splits.py) 和 [extended_synthetic.py](extended_synthetic.py)。在课程 Linux 环境的源码根目录运行以下命令，使用独立输出目录保存复跑结果。

```bash
COURSE_ROOT=/nfs1 EXTENDED_OUTPUT=/nfs1/outputs/tsp-neural-extended-v2-replay \
  bash tsp_neural/run_extended_eval.sh --reference-workers 8
```

复跑使用课程目录树中已有的 v2 检查点、固定版本的 TTPL 主干、历史数据清单、原始基准与 LKH3。可用 `PYTHON_BIN` 指定 Python。评测脚本会校验权重和数据清单、执行推理并生成 `comparison.json` 和逐题路线。原始坐标文件和逐题路线须由课程数据或评测输出目录取得。离线参考求解受时间限制，重新生成时应核对清单中的参考校验值。
