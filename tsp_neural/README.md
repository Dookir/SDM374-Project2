# Project 2 千城神经 TSP

## 发布版推理

解压 `tsp-neural-construct-v2.zip` 后进入包目录。`model-assets/` 包含发布权重。运行 `python -m tsp_neural.released fetch --assets model-assets` 下载锁定版本的上游 LEHD 主干和推理代码。入口会校验权重和上游文件的 SHA-256。SIL 推理可直接使用包内主干与几何头。依赖见 [requirements-inference.txt](requirements-inference.txt)。

| `--model` | 已评测配置 |
| --- | --- |
| `a2-learned` | 双端学习选端，第 500 步，发布版默认配置 |
| `a2-right` | 固定右端，第 500 步，共用双端权重 |
| `a1-anchor-nearest` | 最近邻回程锚点，第 50 步 |
| `a1-anchor-learned` | 学习回程锚点，第 50 步，共用锚点权重 |
| `sil-current` | SIL＋几何打分，第 500 步，上一轮冻结选型 |
| `lehd-original` | 原版 LEHD 主干独立八视图，强对照 |

`released solve` 接收一个或多个 TSPLIB `TYPE: TSP`、`EDGE_WEIGHT_TYPE: EUC_2D` 实例，输出每题的八条原始路线、选边记录和 1 起始的提交路线。提交时可以独立重放生成过程，再通过给定参考长度计算课程 Gap。下面用样例的参考长度 444 评分。

```bash
python -m tsp_neural.released solve --assets model-assets --device cpu \
  --model a2-learned --routes example.routes.json instances/example.tsp
python -m tsp_neural.closing_submit verify --routes example.routes.json
python -m tsp_neural.closing_submit score --routes example.routes.json \
  --references 444 --output example.txt
```

Python API `load_solver(assets, model="a2-learned", device="cpu")` 返回求解器。`solve(coords, mode="square", metric="euclidean")` 输出从城市 0 开始的 0 起始编号排列，`metric="EUC_2D"` 按 TSPLIB 逐边取整。

发布包里的 `reports/construction-benchmark.json` 汇总 TTPL、IRIDIA 和 INViT 的逐组指标。`reports/gate-next/` 包含新合成验证和盲测数据、选模记录及评测报告。该轮验证未达到升级条件的混合、延迟和重训选端策略列在验证报告中。`examples/` 提供六个发布配置的课程样例和可重放动作记录。

## 251 道题扩展评测

扩展评测复用 v2 的六个固定配置和课程原生 LEHD。配对结果、四套数据的口径和运行命令见评测说明。[评测说明](EXTENDED_BENCHMARK.md) · [数据清单与报告下载](https://github.com/Dookir/SDM374-Project2/releases/tag/tsp-neural-extended-v2)

## 八视图策略与选端头的后续实验

课程服务器运行 `bash tsp_neural/run_gate_next.sh`。任务锁定 128 道新合成验证题及 256 道新合成盲测题，各含一半均匀图与一半四类等量非均匀图。图级查重涵盖训练题、已记录的评测题及其坐标变换。Gap 以离线 LKH3 参考为分母，胜场与课程原版 LEHD 逐题配对。所有候选每题构造八条路线，最终择短。

实验先比较全固定右端、全学习选端、偶数视图学习加奇数视图固定、剩余不超过 256 城才启用学习选端。随后冻结 LEHD 与城市打分头，在 512 道训练图上采集同一前缀的左右分支，用完整回路长度差训练选端头。验证集确定候选后，程序自动运行盲测。选择要求均匀 Gap 退化最多 0.05 个百分点、非均匀宏平均 Gap 降低且非均匀对课程 LEHD 胜场至少持平。

默认输出位于 `/nfs1/outputs/tsp-neural-gate-next`。`status.json` 记录阶段，`validation.json` 和 `blind.json` 含分布级指标、配对区间及实测延迟，`selection.json` 保存进入盲测的策略与权重校验值。使用同一输出目录重启可复用已校验的数据、训练标签和评测结果。

## 回程锚点、双端生长和神经片段合并

在课程服务器运行 `bash tsp_neural/run_closing.sh`。流水线用种子 `3742028` 锁定 200 道 IRIDIA 和四组各 30 道 INViT。它复现课程 LEHD，训练两条路线，在原开发集上冻结权重，再评测公开集与新留出集。单卡进程与上轮共享设备锁，默认上限 24 小时。设置独立的 `CLOSING_OUTPUT` 后可加 `--smoke` 核验训练、开发集选择和样例提交。

正式输出位于 `/nfs1/outputs/tsp-neural-closing`。其中 `status.json` 记录进度，`selection.json` 记录冻结选型，`comparison.json` 包含整题和逐组指标。逐题文件保存视图、访问序列和实际选边顺序。回程边、进入最后一城的边和最后几次实际选边均可独立核验。课程原生 LEHD、原版权重独立八视图和此前 SIL 提交模型为共同参照。

`python -m tsp_neural.closing_submit solve` 从冻结配置生成八个网络输出及选边凭证。`verify` 独立重放每个凭证，校验闭环及最终选中的访问序列。`score` 按原始 TSPLIB 距离和参考长度生成课程格式的提交样例。

## LEHD 动态邻域、SIL 闭环奖励和轻量指针网络

在课程服务器运行 `bash tsp_neural/run_direct_next.sh`。同一张 GPU 依次完成 LEHD 普通微调与动态邻域消融、SIL 教师监督与闭环奖励消融、指针网络的全图均值和区域表示消融。脚本先锁定开发和新留出集，复现课程原版 LEHD，并用实测速率确定成对更新数。权重和八视图方案冻结后，程序自动评测公开集和新留出集，并运行教师样例。训练允许从同版本和同数据的检查点继续。

默认结果目录为 `/nfs1/outputs/tsp-neural-direct-next`。其中 `status.json` 记录阶段，`schedule.json` 保存显存峰值和实测训练速率，`selection.json` 保存冻结决定，`comparison.json` 保存逐组指标和配对结果。每种配置的逐题文件含原始网络序列及复算长度。用 `--smoke` 配合独立的 `DIRECT_OUTPUT` 可短测训练与提交流程。

`DirectSolver.solve(coords, mode="single", metric="euclidean")` 返回以城市 0 为起点的路线。八视图有 `square` 和 `rotation` 两种模式。独立提交入口是 `python -m tsp_neural.direct_submit`，子命令 `solve`、`verify`、`score` 分别生成路线、核验路由和计算课程 Gap。

## SIL 直接构造与几何打分实验

开启 `--construct-only` 后，SIL 在八种坐标视图中分别从城市 0 开始构造完整回路。程序以原始距离计算八条路线的长度并直接输出最短路线。评测文件保存全部八条路线及其长度，最终汇总会逐条复算。Python 入口为 `tsp_neural.construction.ConstructionSolver.solve(coords)`。

课程服务器的复现实验入口为 `bash tsp_neural/run_construction.sh`。它冻结开发集与新留出集，复跑官方 SIL 零重建，离线修订训练标签，训练两组几何打分模块，并按开发集成绩冻结提交模型。非均匀训练标签逐题比较原标签、SIL 八视图构造和两个独立的 3 秒 LKH 解。两组训练只更新几何打分模块，构造早、中、晚三段均衡抽样。

在 `/nfs1/code/tsp-neural-direct` 运行以下命令可提交老师提供的样例。提交训练选出的模块时，把 `selection.json` 中记录的检查点路径作为 `--geometry` 的值。官方 SIL 由相同的入口加载。

```bash
/opt/conda/bin/python -m tsp_neural.evaluate submit --construct-only --amp \
  --checkpoint /nfs1/checkpoints/tsp-neural-v2/sil-tsp1000.pt \
  --output /nfs1/outputs/tsp-neural-direct/instances/all_result.txt \
  --references 444 -- instances/example.tsp
```

冻结的数据清单位于 `/nfs1/datasets/tsp-neural-direct/splits/splits.json`。任务状态、开发集选模记录和最终对照在 `/nfs1/outputs/tsp-neural-direct` 下的 `status`、`selection.json` 和 `comparison.json`。过程日志写入 `/nfs1/logs/tsp-neural-direct`。

## 局部重建的历史实验

推理入口接收坐标，使用 SIL 网络构造闭环，并可由同一个网络重建固定端点的片段。启用窗口预测头后，由网络预测重建收益。路线始终按原始评分距离验收。离线生成教师标签所用的 LKH 只在训练模块中加载。

## 权重和数据

- 上游 [SIL](https://github.com/CIAM-Group/SIL/tree/9ec783e90a1631f7b95f84eb20f8f9751cb45c10) 的 [官方千城检查点](https://drive.google.com/file/d/1nT2_JkghMjasHpZY2i_dhrGnhvbOlxTV/view) SHA-256 为 `48c8cfdce3b2c441c82adf5bd8438f73406ec08fab30dab1b48db191f70a9831`。服务器上的 `sil-tsp1000.pt` 是从该检查点提取的 `model_state_dict`。
- 均匀千城训练图来自 [MaskCO 发布的训练划分](https://huggingface.co/datasets/Rick242420/MaskCO/blob/main/tsp/tsp1000_uniform_1.28m_new.npz)。`python -m tsp_neural.prepare subset --count 20500 --public <下载文件> --output <public-subset.npz>` 读取训练前缀。脚本在训练前排除各评测集和老师样例，并在图级别查重。教师池分成 20,000 张监督微调图、2,000 张修复采样图和 500 张选窗采样图。
- 非均匀图优先读取旧训练包中的坐标与教师路线，使用独立合成千城图和离线教师补足到 4,000 张。

## 运行

课程 GPU 的代码位于 `/nfs1/code/tsp-neural-v2`。准备好约定路径中的数据和权重后，运行 `bash tsp_neural/run_course.sh`。该脚本按次序完成训练、配置选择、公开集与泛化评测。输出位于 `/nfs1/outputs/tsp-neural-v2/course`，每个评测目录包含逐题 `routes.jsonl`、`summary.json` 与配置。状态记录在该目录的 `status`。课程对照的耗时为上一轮保存的实测值。评测记录本轮实际耗时和满足配对基线耗时的题数。批量推理的初解时间按批内题数均分，修复时间按题计量。

单独做公开集评测时，参考路线来自数据文件，Concorde 参考路线通过同一坐标标识匹配。

```bash
python -m tsp_neural.evaluate benchmark \
  --checkpoint /nfs1/checkpoints/tsp-neural-v2/sil-tsp1000.pt \
  --dataset /nfs1/datasets/ttpl/data/TSP/test/MCTS_tsp1000_test_concorde.txt \
  --baseline-jsonl /nfs1/outputs/neural-tsp/lehd-ttpl/routes.jsonl \
  --concorde-npz /nfs1/datasets/maskco/tsp1000_concorde_23.11812.npz \
  --device cuda --amp --instance-batch 8 \
  --output /nfs1/outputs/tsp-neural-v2/official-greedy
```

老师样例的网络路线先保存为 `all_result.routes.json`。评分步骤读取给定参考长度 444 后写出 `all_result.txt`。

```bash
python -m tsp_neural.evaluate submit \
  --checkpoint /nfs1/checkpoints/tsp-neural-v2/sil-tsp1000.pt \
  --augmentations 8 --windows 32 \
  --output /nfs1/outputs/tsp-neural-v2/instances/all_result.txt \
  --references 444 -- instances/example.tsp
```

## 训练状态与训练集对照

`bash tsp_neural/monitor_course.sh` 跟踪一轮已启动的课程任务。它每 20 秒更新训练阶段和最新进度。权重冻结后，默认从 20,000 道监督训练题中按分布比例抽取 256 道，保存随机种子与原始题号。课程评测释放 GPU 后，脚本自动在同一批题上运行经过投影和八视图评测的课程 LEHD，以及冻结的全神经模型。两者共同使用教师路线长度作为 Gap 参考。结果记录在课程输出的 `train-set/neural/summary.json`，训练状态记录在 `train-set/health.txt`。

## 官方权重、实际微调权重和 LEHD 的等窗口预算对照

在课程服务器运行 `bash tsp_neural/run_equal_512.sh`。脚本依次评测 SIL 官方权重、监督微调第 5,000 步、修复微调第 3,000 步和课程 LEHD。修复阶段从当时开发集最好的权重继续训练，该起点与官方权重相同。每种方法使用同一批 128 道公开千城题、同一窗口随机种子和同一套 32／64／128 城窗口与验收规则。每题共尝试 512 个窗口，每批 16 个。

SIL 用八个视图各构造一条完整路线。LEHD 保留课程 TTPL 的投影和逐步八视图打分，窗口内以单视图预测固定端点的访问顺序。SIL 使用 BF16 混合精度，LEHD 保持课程模型的 FP32。四组分时运行于同一 GPU。`/nfs1/outputs/tsp-neural-v2/equal-512/comparison.json` 汇总课程 Gap、Concorde Gap、逐对胜／平／负和实测耗时。每个方法目录保存每道题的路线及完整参数。
