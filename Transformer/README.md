# SDM374 Project 2 · D24-W128 Multi

**最终提交模型为 Multi。** 默认运行同一套冻结的 D24 主干和自研多策略几何校准头，每题独立生成八条路线，按题目距离返回其中最短的一条，重建次数为 0。

[下载独立 ZIP](https://github.com/Dookir/SDM374-Project2/releases/download/transformer-multi-v3/Transformer-Multi-v3.zip) · [课程入口](lehd/TSP/test_tsp.py) · [权重与配置](selection.json) · [成绩与消融](multi_results.json) · [论文与开源来源](SOURCES.md)

## 快速运行

解压 ZIP，进入含有 `run.py` 的 `Transformer` 目录。使用 Python 3、NumPy 和 PyTorch，默认有 CUDA 时使用 GPU，其余使用 CPU。已安装依赖时可以跳过第一条命令。

```bash
python -m pip install -r requirements.txt
python run.py
```

若 macOS 上没有 `python` 命令，可将命令中的 `python` 换成 `python3`。也支持 `uv run run.py`。推理无需父仓库、网络下载、额外权重、训练数据或经典求解器。内置 20 城示例读取 [instances/example.tsp](instances/example.tsp)，预期闭环长度为 **444**，Gap 为 **0.00%**。

### 在哪里看结果

每题完成后，终端直接显示文件名、闭环总长度 `length`、本题模型推理耗时 `time`（秒）、参考长度 `reference` 和 `Gap`。耗时包含八视图解码，不含模型加载和写文件。总长度计入最后一城回到第一城的边。Gap 按 `100 × (总长度 / 参考长度 − 1)` 计算，保留两位小数。没有参考值时显示 `N/A`。

- **`instances/all_length.txt`** 保存逐题明细，按输入顺序排列。五列以制表符分隔，分别为题名、总长度、秒数、参考长度和 Gap。
- `instances/all_result.txt` 保留课程格式。每题一行，从 1 编号，每城一次，隐式闭环。有参考值时在行末附两位小数的 Gap，未知时仅写城市序列。
- `instances/all_result.routes.json` 记录八条原始路线、逐步动作、策略编号和选择结果，便于独立复核。动作按 0 编号。
- `python verify.py` 检查文件哈希并在 CPU 上运行测试，包括一个实际触发校准的密集点集。只查文件可用 `python verify.py --hashes-only`。

## 老师的 TTPL 统一接口

[脚本](lehd/TSP/test_tsp.py) 提供 `add_common_args(parser)` 和 `main_test(args)`。默认加载 Multi，不需要添加任何模型参数。可先用内置的小题验证两种输入格式。

```bash
python lehd/TSP/test_tsp.py --problem_size 12 --projection projection_1k --dataset instances/ttpl_demo.txt
python lehd/TSP/test_tsp.py --problem_size 0 --test_in_tsplib True --projection projection_5k --dataset instances/tsplib_format_demo.txt
```

正式评测时，将课程提供的 TTPL 文件放入 [lehd/TSP/data/test/](lehd/TSP/data/test/)，也可通过 `--dataset` 指定文件路径。原始评测题包单独提供，程序不会把演示题当成正式题。

| 课件第 5 页模式 | 数据文件 | 计分方式 |
|---|---|---|
| 千城合成题 | `MCTS_tsp1000_test_concorde.txt` | 总路线长度与随题参考总长度之比减一 |
| TTPL TSPLIB | `TSPlib_scale_ge_1K_n33_ascending.txt` | 按 TTPL 坐标计算浮点欧氏距离，求逐题 Gap 算术平均 |

```bash
python lehd/TSP/test_tsp.py --problem_size 1000 --projection projection_1k
python lehd/TSP/test_tsp.py --problem_size 0 --test_in_tsplib True --projection projection_5k
```

默认在 `outputs/` 下的本次评测目录写入逐题明细 `all_length.txt`、`routes.jsonl` 和 `summary.json`，逐题打印结果并汇总百分数 `avg_aug_gap`。可用 `--output` 指定目录、`--limit 1` 测首题、`--device cpu` 强制使用 CPU。加入 `--baseline-jsonl` 和同批 LEHD 记录路径，可按坐标标识配对比较。按课程函数的约定，`main_test` 返回参考均长、预测均长和 Gap，第三项在合成题模式为百分数，TTPL TSPLIB 模式为比率。

接口接受课件的 LEHD 参数。D24 使用等比归一化和全部未访问城市打分，LEHD 的投影、候选截断和逐步视图融合不会改变本模型。非零 `RRC_budget` 与随机插入会被拒绝。大规模题计算开销较高，建议千城评测使用 CUDA。

## 自有题目和十题验证

### EUC_2D 文件

```bash
python run.py instances/example.tsp --references 444 --output runs/example/all_result.txt
python run.py --score-only runs/example/all_result.routes.json --references 444 --output runs/example/rescored.txt
```

多题时将输入文件按顺序列在 `--references` 前，并提供相同数量的参考长度。未知参考值时省略整个 `--references` 选项，仍可查看每题总长度和耗时。程序只对坐标匹配的内置样例自动使用 444。按原始坐标逐边取整计算闭环长度，参考值不参与生成。

保留原始题目与 `.routes.json` 的相对位置，即可用第二条命令复核已生成的路线，沿用原始推理时间，无需重新求解。自定义 `--output runs/example/rescored.txt` 时，明细写到同目录的 `rescored_length.txt`。

### SDM374 十题验证集

将下列路径替换为老师下发的目录。只预测需要 `inputs_xy.npz` 和 `distances.npz`。程序用官方整数距离矩阵对原始八条路线择短，输出从 1 编号的 JSON，支持 EUC_2D、GEO 和 EXPLICIT。逐题结果同时显示在终端并保存到 `runs/validation10/all_length.txt`。缺少 `reference.csv` 或显式使用 `--predict-only` 时，Gap 显示为 `N/A`。

```bash
python run_validation10.py --data path/to/TSPLIB_validation_10_SDM374 --predict-only
python path/to/TSPLIB_validation_10_SDM374/evaluate.py runs/validation10/multi_tours.json
```

有完整课件目录（含 `reference.csv` 和 `evaluate.py`）时，第一条命令重新推理 Multi 并与存档的课程 LEHD 对比，第二条只重放包内五组记录。

```bash
python run_validation10.py --data path/to/TSPLIB_validation_10_SDM374 --lehd-raw validation10/raw
python score_validation10.py --data path/to/TSPLIB_validation_10_SDM374
```

## 模型与实测结果

[官方 D24](official/TSPModel.py) 与[预训练权重](weights/D24_W128_step60000.pt) 来自 [Luo 等的 Efficient Decoder Scaling](https://openreview.net/pdf?id=oZT5mxz9Nn)。本组在 [128 维解码状态与 16 个几何特征](tsp_neural/scale_decoder.py) 上训练了[多策略校准头](tsp_neural/strategy.py)。它只修正下一城分数，使用局部、跨区、闭环和方向四种策略，各对应一个旋转和一个镜像。[固定八视图解码](tsp_neural/multi.py) 从城市 0 出发，逐步追加未访问城市。图上点间距接近均匀时，几何修正可自动减弱至零。正式配置不启用自适应选视图。

| 评测组 | 课程 LEHD Gap | 原版 D24 八视图 Gap | Multi Gap | Multi 对课程 LEHD 胜/平/负 |
|---|---:|---:|---:|---:|
| TTPL 公开千城 | 1.79266% | 0.17116% | 0.17116% | 127/0/1 |
| 开发千城 | 3.40089% | 1.35516% | 1.20656% | 43/0/5 |
| 新留出千城 | 2.99234% | 1.35898% | 1.19073% | 82/0/14 |
| 课程验证十题 | 7.18007% | 2.47898% | 2.42784% | 10/0/0 |

[逐组配对结果与耗时](multi_results.json) · [十题逐题结果](validation10/paired.csv) · [校准头权重](weights/multi.pt)

公开千城上 Multi 与原 D24 的 128 条路线相同。新留出千城上相对原 D24 的 Gap 下降 0.16826 个百分点。多策略相对单策略的额外下降为 0.02473 个百分点，配对 95% 区间包含零。千城开发集和留出集使用离线 LKH 参考，公开集使用 TTPL 随题参考，十题按未舍入的逐题 Gap 取平均。以上是已测数据，未使用隐藏测试集。

## Python 调用与可选复现

```python
from pathlib import Path
from submit_transformer import load_solver
from tsp_neural.data import read_tsp

solver = load_solver()
coords = read_tsp(Path("instances/example.tsp"))
tour = solver.solve(coords, mode="square", metric="EUC_2D")
print(tour)  # 0-based, implicit closure
```

浮点城市坐标使用 `metric="euclidean"`。只做对照时，`python run.py --model base` 运行原版 D24，`--model scale` 或 `--model hidden` 运行旧校准头。TTPL 对照用 `--model base`，可另指定 `--views 1`、`2`、`4` 或 `8`。所有默认推理入口均只运行 Multi。

[训练脚本](train_adapter.py) 提供可选的配对训练，从原几何头初始化，固定主干。第一条命令用合成小题检查流程，第二条需要自备训练文件，含 `points[B,N,2]` 和零基整数排列 `tours[B,N]`。每个头使用 900 次更新、每批 32 个前缀，种子 3742048。结果写入新目录，续训使用相同参数加 `--resume`。

```bash
python train_adapter.py --stage multi --smoke --device cpu
python train_adapter.py --stage multi --data path/to/train.npz --output runs/custom --steps 900 --batch 32
```

引用和权限说明见 [SOURCES.md](SOURCES.md)。[完整文献库](https://github.com/Dookir/SDM374-Project2/blob/main/references.bib) 随主仓库提供。
