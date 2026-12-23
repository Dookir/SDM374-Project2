# Project 2 · 千城 TSP 神经构造

[论文、开源代码与数据来源](REFERENCES.md) · [BibTeX 文献库](references.bib) · [Transformer 源码与权重对应表](Transformer/SOURCES.md)

**最终提交采用 D24-W128 Multi。** 主干和预训练权重来自 [Luo 等人的 D24-W128](https://github.com/CIAM-Group/Efficient-Decoder-Scaling/tree/fbd29a492c7cfaea69fe0a7e9682022f979c4c3c)，八视图参考 [POMO](https://arxiv.org/abs/2010.16011)。本组训练多策略几何校准头，在生成前固定四种策略与八个视图的对应关系。每个视图独立构造一条完整路线，按原始距离择短，零重建。课程对照采用 [TTPL 的 LEHD](https://github.com/CIAM-Group/TTPL/tree/d9687fc310080a0dc67fe2a646440161d11ed025/TTPL/lehd/TSP)。

## [Transformer 独立运行目录](Transformer/)

[直接下载最终版 Transformer-Multi-v3.zip](https://github.com/Dookir/SDM374-Project2/releases/download/transformer-multi-v3/Transformer-Multi-v3.zip) · [课程统一接口](Transformer/lehd/TSP/test_tsp.py) · [官方源码](Transformer/official/TSPModel.py) · [Multi 权重](Transformer/weights/multi.pt) · [自研校准头](Transformer/tsp_neural/strategy.py) · [运行与评测说明](Transformer/README.md)

解压后进入 `Transformer`，运行 `python -m pip install -r requirements.txt` 和 `python run.py`。默认只运行 Multi，逐题打印闭环总长度、耗时和可用的 Gap。路线写入 `instances/all_result.txt`，明细写入 `instances/all_length.txt`。样例支持 CPU 离线运行。正式评测请使用老师提供的题目。

**SDM374 评测** · [十题逐题对比](Transformer/validation10/paired.csv) · [四组实测结果](Transformer/multi_results.json) · [历史 D24 对照](benchmarks/sdm374-validation-10/)

## 历史发布 · 六种神经构造配置

每个配置独立生成八条完整闭环，按原始坐标的距离择短。输出包含八条路线和选边记录，支持逐边重放。所有发布配置的重建次数为 **0**。

| 配置 | TTPL 公开集 | IRIDIA 均匀留出集 | INViT 非均匀留出集 | TTPL 秒/题 |
| --- | --- | --- | --- | ---: |
| 最近邻回程锚点，第 50 步 | 101/128，0.8679% | 157/200，1.4192% | 77/120，3.0889% | 3.36 |
| 学习回程锚点，第 50 步 | 101/128，0.8679% | 157/200，1.4164% | 76/120，3.1544% | 3.33 |
| 固定右端，第 500 步 | 98/128，0.8949% | 176/200，1.3640% | 82/120，3.0919% | 3.35 |
| 双端学习选端，第 500 步 | 98/128，0.8957% | 163/200，1.4080% | 80/120，2.8891% | 4.15 |
| SIL＋几何打分，第 500 步 | 95/128，0.8997% | 158/200，1.3894% | 78/120，3.1206% | 5.22 |
| 原版 LEHD 独立八视图 | 97/128，0.8926% | 174/200，1.3802% | 82/120，3.0397% | 2.92 |

每格为严格胜过课程 LEHD 的题数和该数据集的 Gap。耗时为 RTX 4090 上的单题中位数。发布入口默认使用双端学习选端。它在 256 道合成千城盲测上赢课程 LEHD **202 题**，均匀 Gap 为 **1.3903%**，四类非均匀宏平均 Gap 为 **3.6689%**。该轮验证和盲测数据与报告收录于发布包。

```bash
gh release download tsp-neural-construct-v2 --repo Dookir/SDM374-Project2 \
  --pattern 'tsp-neural-construct-v2.zip'
unzip tsp-neural-construct-v2.zip
cd tsp-neural-construct-v2
python -m pip install -r tsp_neural/requirements-inference.txt
python -m tsp_neural.released fetch --assets model-assets
python -m tsp_neural.released solve --model a2-learned --assets model-assets \
  --device cpu --routes example.routes.json instances/example.tsp
python -m tsp_neural.closing_submit verify --routes example.routes.json
```

发布包包含源码、权重、校验和、六个配置的样例动作记录与评测报告。千城批量推理可使用 `--device cuda`。模型 ID、输入格式和评分命令见使用说明。[GitHub Release](https://github.com/Dookir/SDM374-Project2/releases/tag/tsp-neural-construct-v2) · [发布版使用说明](tsp_neural/README.md#发布版推理)

## 251 道题扩展评测

六个发布配置与课程原生 LEHD 在 100 道 IRIDIA、16 道 INViT、7 道 TSPLIB 和 128 道合成压力题上完成配对。双端学习选端在压力集上赢 **107/128**，Gap **2.0018%**。固定右端在 IRIDIA 赢 **83/100**，Gap **1.3735%**。扩展评测包提供完整对比、CSV、数据清单、冻结配置和评测源码。[对比与复现说明](tsp_neural/EXTENDED_BENCHMARK.md) · [扩展评测 Release](https://github.com/Dookir/SDM374-Project2/releases/tag/tsp-neural-extended-v2)

## 项目入口

| 要做的事 | 从哪里开始 |
| --- | --- |
| 按课程要求提交八视图直接构造 | [发布版推理](tsp_neural/README.md#发布版推理)。课程服务器的锚点及双端实验入口为 `tsp_neural/run_closing.sh`。 |
| 继续千城神经 TSP 实验 | [训练与评测说明](tsp_neural/README.md)；课程服务器的训练入口是 `tsp_neural/run_course.sh`，进度监控入口是 `tsp_neural/monitor_course.sh`。 |
| 找千城实验数据和权重 | 课程服务器的训练子集在 `/nfs1/datasets/tsp-neural-v2/`，两份权重在 `/nfs1/checkpoints/tsp-neural-v2/`。完整训练集取自 [MaskCO 固定版本](https://huggingface.co/datasets/Rick242420/MaskCO/resolve/b2b624775f1a88d9b47af21fc6ff49e9d323aba0/tsp/tsp1000_uniform_1.28m_new.npz)。本地样例输出在 `outputs/tsp-neural-v2/`。 |
| 复现稀疏候选边与 LKH 实验 | 实现在 `neural_tsp/`，下文列出训练与评估命令。冻结版见[复现说明](repro/README.md)，发布包可从 [GitHub Release](https://github.com/Dookir/SDM374-Project2/releases/tag/project2-quality-v1) 取回。 |
| 检查本地实现 | 在本目录运行 `python3 -m unittest discover -s tests`。 |

## 历史实验 · 稀疏神经候选边与 LKH

历史实验见 [RESULTS.md](RESULTS.md)。评测入口可用 `--resume` 延续同配置、同顺序的中断任务。

输入是 `[N, 2]` 城市坐标，输出是从 0 编号的闭环城市排列。稀疏图包含双向合并的 32 近邻边、Delaunay 边以及保底回路。六层、宽度 128 的图网络先预测静态边分数。初始路线可用神经排序构造、LKH 的 Sierpinski 构造，或者两者择优。搜索阶段保留当前路线边及几何近邻，用固定的三种候选排序产生边组，由修复头预测每组给 LKH 带来的缩短量。每轮以原始浮点坐标验收，保留最短合法回路。

## 服务器目录与依赖

在 `/nfs1/code/project2-neural-tsp` 运行。使用课程容器预装的 `/opt/conda/bin/python`，实测 PyTorch 1.13 和 SciPy 1.6。LKH 使用 c4v4/LKH3 的 `5bd63680970445d4a595ca2c966ac593b0b32ad1`，服务器编译位置为 `/nfs1/code/vendor/LKH3/LKH`。EAX 和 NeuroLKH 为可选对照。可传入已安装的 Concorde 生成额外教师标签。各外部程序遵循原项目的使用条款。

```bash
export CONDA_PKGS_DIRS=/nfs1/conda/pkgs
export PIP_CACHE_DIR=/nfs1/.cache/pip
export TMPDIR=/nfs1/.tmp
export MPLCONFIGDIR=/nfs1/.cache/matplotlib
export PYTHONDONTWRITEBYTECODE=1
cd /nfs1/code/project2-neural-tsp
mkdir -p "$TMPDIR" "$MPLCONFIGDIR"
lkh=/nfs1/code/vendor/LKH3/LKH
dataset=/nfs1/datasets/neural-tsp/mixed
checkpoint=/nfs1/checkpoints/neural-tsp/mixed
public=/nfs1/datasets/ttpl/data/TSP/test/MCTS_tsp1000_test_concorde.txt
dev=/nfs1/datasets/ttpl/data/TSP/val/validation_TSP1000_n128.txt
```

## 训练与评估

性能优先版的冻结权重、训练标签和校验文件可从 [GitHub Release](https://github.com/Dookir/SDM374-Project2/releases/tag/project2-quality-v1) 下载。复训步骤见 [冻结版复现说明](repro/README.md)。

```bash
/opt/conda/bin/python -m neural_tsp.train prepare \
  --lkh "$lkh" --scratch "$TMPDIR" --data "$dataset" \
  --examples 240 --validation 20 --teacher-runs 2 --label-seconds .6 \
  --eax /nfs1/code/vendor/GA-EAX/GA_EAX_1.0/Normal/jikken --extra-teacher-seconds 2 \
  --exclude /nfs1/datasets/lehd/test_TSP1000_n128.txt "$public" "$dev"
/opt/conda/bin/python -m neural_tsp.train fit \
  --lkh "$lkh" --scratch "$TMPDIR" --data "$dataset" --output "$checkpoint" \
  --static-epochs 4 --repair-epochs 3

/opt/conda/bin/python test_tsp.py --dataset "$public" --lkh "$lkh" --scratch "$TMPDIR" \
  --checkpoint /nfs1/checkpoints/neural-tsp/pilot-v2/static.pt --mode static --seconds 2.16 \
  --baseline-jsonl /nfs1/outputs/neural-tsp/lehd-ttpl/routes.jsonl \
  --output /nfs1/outputs/neural-tsp/ttpl-static-repeat
```

生成器将同一实例的变体和搜索状态保存在同一文件。可通过 `--labels` 加入带参考路线的训练文件。生成前用 `--exclude` 指定评测文件以检查坐标重复。短时间搜索可能沿用已取得的合法回路，评估报告同时记录预算和实测耗时。EAX 和 NeuroLKH 超时且没有产出路线的实例单独计数，用 `complete` 标记整组是否完整。

`test_tsp.py` 支持 TTPL 的数据文件与 `--problem_size`、`--test_in_tsplib True` 用法。合成集 Gap 使用两组平均长度的比值，TSPLib 使用逐题 Gap 的平均值，输出都用百分数。可选 `--augmentations 8` 会在原始坐标上择优，并在八个视图间分配总搜索预算。TTPL 自带的投影和八视图打分合并由原始基线程序执行。

`python -m neural_tsp.lehd_baseline` 支持从原版 LEHD 或课件 TTPL 保存逐题路线。将其 `routes.jsonl` 传给 `test_tsp.py --baseline-jsonl` 即可计算严格胜率。使用 `run_experiments.sh DATASET CHECKPOINT OUTPUT_DIR BASELINE_SECONDS_PER_INSTANCE` 运行 1×、4×、16× 时间曲线和初始化、原生候选、随机选择消融。将 `PROJECT2_BASELINE` 指向同一数据集的基线路线即可做逐题配对。

### 老师的测试样例

`submit_tsp.py` 直接读取原始 TSPLIB `.tsp` 的 `EUC_2D` 坐标。按命令行给出的文件顺序，将 1 起始的城市编号和两位小数的 Gap 写入 `instances/all_result.txt`。城市编号各出现一次，最终一段隐式回到起点。Gap 使用 Concorde 已证最优值，并用原始坐标逐边取整后复算。提供基线路径时另输出 `all_result_baseline.txt`，两种方法的长度和 Gap 保存在 `all_result_comparison.json`。

20 城市样例的已证最优长度为 444，冻结版为 444（0.00%），课程 LEHD 为 538（21.17%）。[提交路线](instances/all_result.txt) · [基线路线](instances/all_result_baseline.txt) · [详细对比](instances/all_result_comparison.json)

```bash
export PYTHONPATH=/nfs1/conda/envs/project2-milp
export TMPDIR=/nfs1/.tmp OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
vendor=/nfs1/code/vendor
weights=/nfs1/outputs/neural-tsp/releases/project2-quality-v1/Project2-quality-v1/repro/assets/checkpoints/reproducible
/opt/conda/bin/python -B submit_tsp.py instances/example.tsp \
  --checkpoint-dir "$weights" --lkh "$vendor/LKH3/LKH" \
  --eax "$vendor/GA-EAX/eax-quality" --neurolkh "$vendor/NeuroLKH" \
  --concorde "$vendor/Concorde/concorde" --scratch "$TMPDIR" \
  --baseline-repo /nfs1/code/ttpl-d9687fc --baseline-weights /nfs1/checkpoints/lehd/tsp100/checkpoint-150.pt
```

## 来源

- [课程 TTPL](https://github.com/CIAM-Group/TTPL/tree/main/TTPL/lehd/TSP)
- [LEHD](https://github.com/CIAM-Group/NCO_code/tree/main/single_objective/LEHD)
- [NeuroLKH](https://github.com/liangxinedu/NeuroLKH)
- [LKH3](https://github.com/c4v4/LKH3)
- [GA-EAX](https://github.com/nagata-yuichi/GA-EAX)

## 性能优先求解

`test_tsp.py --mode quality` 为每道题保存多种求解器的高质量回路，在边的并集上求解整数规划，再用区域模型选择联合重算的位置和候选新边。区域外已有路径被压缩为必经边，局部求解加入子环约束，最后按原始坐标验证完整回路并保留较短解。大于等于 10,000 城市时，先并行优化空间分区并合并局部回路，再运行批量 2-opt、固定端点的重叠窗口优化和从独立起点运行的 LKH。

性能优先模式需要 SciPy 1.9 或更新版本。课程容器的 Python 3.8 使用独立依赖目录安装 SciPy 1.10.1 和 NumPy 1.24.4，PyTorch 仍来自容器预装环境。GA-EAX 可使用原版可执行程序；以下构建命令另外启用 Large 版本的随机种子和随搜索写出当前路线的功能。Concorde 可选，按上游条款从官网下载 Linux 可执行文件。 [Concorde 下载](https://math.uwaterloo.ca/tsp/concorde/downloads/downloads.htm)

```bash
cd /nfs1/code/project2-quality
export TMPDIR=/nfs1/.tmp
export PIP_CACHE_DIR=/nfs1/.cache/pip
mkdir -p "$TMPDIR" "$PIP_CACHE_DIR" /nfs1/conda/envs
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
python=/opt/conda/bin/python
"$python" -m pip install --index-url https://pypi.org/simple \
  --target /nfs1/conda/envs/project2-milp scipy==1.10.1 numpy==1.24.4
export PYTHONPATH=/nfs1/conda/envs/project2-milp
"$python" build_quality_eax.py /nfs1/code/vendor/GA-EAX/GA_EAX_1.0/Large \
  /nfs1/code/vendor/GA-EAX/eax-quality

data=/nfs1/datasets/neural-tsp/quality-v1
weights=/nfs1/checkpoints/neural-tsp/quality-v1
common=(--lkh /nfs1/code/vendor/LKH3/LKH --scratch "$TMPDIR" \
  --eax /nfs1/code/vendor/GA-EAX/eax-quality \
  --neurolkh /nfs1/code/vendor/NeuroLKH \
  --static /nfs1/checkpoints/neural-tsp/pilot-v2/static.pt)
"$python" -m neural_tsp.train_regions prepare "${common[@]}" \
  --training --seed 630000 --output "$data/reproduce-train"
"$python" -m neural_tsp.train_regions prepare "${common[@]}" \
  --training --seed 631000 --output "$data/reproduce-validation"
"$python" -m neural_tsp.train_regions fit --training "$data/reproduce-train" \
  --validation "$data/reproduce-validation" --output "$weights/reproduce-first.pt"
"$python" -m neural_tsp.train_regions prepare "${common[@]}" --training \
  --seed 632000 --mine "$weights/reproduce-first.pt" --output "$data/reproduce-mined"
"$python" -m neural_tsp.train_regions fit \
  --training "$data/reproduce-train" "$data/reproduce-mined" \
  --validation "$data/reproduce-validation" --start "$weights/reproduce-first.pt" \
  --output "$weights/reproduce-region.pt"
```

`prepare` 使用合成实例，按实例种子保存标签。训练和验证使用不同种子。训练可加入强求解器的其他路线、留掉最强父路线后的状态及少量接近收敛的扰动状态；留出集生成时省略 `--training`，保留标准的父路线重组状态。`benchmark` 固定各方法可选区域和区域求解结果，并按实例规模与分布汇报相对父路线的长度变化。

```bash
"$python" -m neural_tsp.train_regions prepare "${common[@]}" \
  --seed 633000 --output "$data/reproduce-holdout"
"$python" -m neural_tsp.train_regions benchmark --data "$data/reproduce-holdout" \
  --model "$weights/reproduce-region.pt" \
  --output /nfs1/outputs/neural-tsp/quality-v1/reproduce-ablation.json
"$python" test_tsp.py --mode quality --dataset "$data/course/heldout1000.txt" \
  --lkh /nfs1/code/vendor/LKH3/LKH --scratch "$TMPDIR" \
  --eax /nfs1/code/vendor/GA-EAX/eax-quality \
  --neurolkh /nfs1/code/vendor/NeuroLKH \
  --concorde /nfs1/code/vendor/Concorde/concorde \
  --checkpoint /nfs1/checkpoints/neural-tsp/pilot-v2/static.pt \
  --region-checkpoint "$weights/region.pt" --seconds 30 --quality-seeds 4 \
  --quality-passes 0 --quality-regions 48 --quality-attempts 12 \
  --exact-seconds 180 --output /nfs1/outputs/neural-tsp/quality-v1/reproduce-course
```

质量模式的 `--seconds` 是每个父路线求解调用的时长设置，合并、局部及全图精确求解分别有时长参数。默认 `hybrid` 策略同时使用模型和父路线分歧选择区域，停滞时再尝试剩余区域。`--quality-passes 0` 在连续两轮未缩短路线时退出。`incumbents/` 保存运行中的当前最好路线，使用相同配置加 `--resume` 能从中断的实例继续。评测报告课程 `avg_aug_gap`、配对基线胜率、路线长上下界及证明状态。并集和区域的最优状态对应其整数化子问题。全局距离界使用向下修正后的全图下界与向上修正后的回路上界。`exact_optimal` 只在上下界闭合或精确整数动态规划排除所有更短的替代路线时成立。
