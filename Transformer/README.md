# Transformer · D24-W128 单模型 TSP 求解器

[论文、官方源码与权重来源](SOURCES.md) · [完整 BibTeX](https://github.com/Dookir/SDM374-Project2/blob/main/references.bib)

主干和预训练权重来自 Qing Luo 等人的 [Efficient Decoder Scaling](https://openreview.net/pdf?id=oZT5mxz9Nn)。本组实现独立八视图构造、逐边复核与课程评测，另训练两份可选校准头。

[独立 ZIP](https://github.com/Dookir/SDM374-Project2/releases/download/transformer-d24-v1/Transformer.zip) · [官方网络](official/TSPModel.py) · [主干权重](weights/D24_W128_step60000.pt) · [几何校准模块](tsp_neural/scale_decoder.py) · [10 题对比](validation10/paired.csv)

解压后进入 `Transformer`。本目录包含模型源码、预训练权重、两份校准头、样例及评测脚本。装好 Python、NumPy 和 PyTorch 后，样例、训练自检和模型推理均可离线运行，无需父仓库、教师数据、经典求解器或 GPU。

## 运行样例

```bash
python -m pip install -r requirements.txt
python run.py
```

已装好依赖时直接执行第二条命令。使用 uv 的环境也可执行 `uv run run.py`。首次安装依赖可能需要网络。

程序自动选择 CUDA 或 CPU。指定 CPU 可运行 `python run.py --device cpu`。默认分别运行原版 D24 和带几何校准头的 D24，各自提交一条路线。20 城样例在本次 CPU 验证中均得到长度 **444**、Gap **0.00%**。结果位于 `runs/base/` 和 `runs/scale/`，每个目录含一基编号的 `all_result.txt` 和可重放的 `all_result.routes.json`。

| 只运行一组 | 选择的权重 |
| --- | --- |
| `python run.py --model base` | 官方 D24-W128 |
| `python run.py --model hidden` | 同一主干加 [仅使用隐藏状态的对照头](weights/hidden-0900.pt) |
| `python run.py --model scale` | 同一主干加 [几何校准头](weights/scale-0900.pt) |

## 提交自己的题目

[课程入口](submit_transformer.py) 默认运行原版 D24。每个视图从城市 0 出发，逐步对全部未访问城市打分。八个旋转或镜像视图独立构造，再按题目规定的边长选取一条原始回路。重建次数为 0。EUC_2D 使用原始坐标逐边取整，输出每城一次、从 1 起编号、隐式闭环。

```bash
python submit_transformer.py instances/example.tsp --output runs/course/all_result.txt
python submit_transformer.py instances/example.tsp --adapter weights/scale-0900.pt --output runs/course-scale/all_result.txt
```

可以依次传入多个 EUC_2D 文件。真实参考长度已知时，用 `--references` 按输入顺序提供。未知时仅保存路线。事后可复核动作并计算两位小数的 Gap，例如以下命令使用样例参考长度。

```bash
python submit_transformer.py --score-only runs/course/all_result.routes.json --references 444 --output runs/course/rescored.txt
```

Python 接口接收形状为 `[N, 2]` 的坐标，返回从 0 开始的城市排列。浮点欧氏距离用 `euclidean`，单视图用 `single`。

```python
from pathlib import Path
from submit_transformer import load_solver
from tsp_neural.data import read_tsp

coords = read_tsp(Path("instances/example.tsp"))
solver = load_solver(adapter="weights/scale-0900.pt")
tour = solver.solve(coords, mode="square", metric="EUC_2D")
print(tour)
```

## 评测

**TTPL 格式**　随包提供一个 12 城网格例子。第一条命令可直接运行。第二条命令展示如何换成课程千城数据和已有 LEHD 路线。每行数据用 `output` 分隔坐标和一基参考路线。指标 `avg_aug_gap` 为总路线长度与总参考长度的比值减 1，再转为百分数。

```bash
python evaluate_transformer.py --dataset instances/ttpl_demo.txt --problem-size 12 --views 8 --output runs/grid
python evaluate_transformer.py --dataset path/to/TSP1000.txt --problem-size 1000 --views 8 --RRC_budget 0 --adapter weights/scale-0900.pt --baseline-jsonl path/to/lehd.jsonl --output runs/ttpl
```

可选视图数为 1、2、4 或 8。省略 `--baseline-jsonl` 即只评自身。提供时每行需有坐标标识 `id` 和零基排列 `tour`。支持 `--limit` 小批测试。

**SDM374 十题验证集**　查看 [逐题 CSV](validation10/paired.csv) 和 [评测汇总](validation10/summary.json)。包内保存四组历史推理记录，包括课程融合 LEHD 与独立八视图 LEHD。下列命令使用老师发放的验证目录，需在同一目录中放置原版 `evaluate.py`、`reference.csv`、`inputs_xy.npz` 和 `distances.npz`。这些课程文件未随包分发。

```bash
python score_validation10.py --data path/to/TSPLIB_validation_10_SDM374
python run_validation10.py --data path/to/TSPLIB_validation_10_SDM374 --lehd-raw validation10/raw
```

第一条重放之前的决策并复算成绩。第二条重新推理两组 D24，对比已保存的 LEHD 路线。模型仅读入坐标，选路和计分使用官方整数距离矩阵，覆盖 EUC_2D、GEO 和 EXPLICIT。最终值为十个未舍入的逐题 Gap 的算术平均。原 RTX 4090 记录为 D24 **2.478979%**、几何校准版 **2.457300%**。重跑时设备与浮点差异可能影响逐城选择。

## 自研部分和训练

[逐城构造](tsp_neural/deep_decoder.py) 复用官方权重。[几何校准头](tsp_neural/scale_decoder.py) 将 128 维隐藏状态和 16 个特征合并，结合局部尺度、8 和 32 近邻未访问比例、转角及剩余城市比例，输出有界的下一城分数修正。主干始终冻结。对照头将这 16 个输入置零。两个头使用相同教师前缀与更新预算。见 [训练实现](tsp_neural/scale_train.py) 和 [选模记录](selection.json)。

```bash
python train_adapter.py --smoke --device cpu
python train_adapter.py --data path/to/train.npz --output runs/custom --steps 900 --batch 32
```

第一条只使用合成小图验证训练流程。正式训练需另备 NPZ，包含 `points[B,N,2]` 与 `tours[B,N]`，路线为零基整数排列且不重复起点。输出到指定运行目录的 `weights/`。续训使用原参数加 `--resume`。已提供训练好的校准头，推理无需重训。

## 校验与来源

`python verify.py --hashes-only` 校验文件完整性，仅需 Python 标准库。`python verify.py` 还会在 CPU 上验证官方网络与封装的逐步概率、校准头、路线重放、评测公式和训练。只读样例和权重，测试输出放在临时目录。

官方两个网络文件按固定版本原样保存。参考 [来源和校验说明](SOURCES.md)。本项目在官方模型之外实现可选几何校准、独立视图解码、课程接口与动作复核。每个配置独立生成答案，完成后不再修改路线。
