# Project 2 使用的论文、代码与数据

[下载 BibTeX](references.bib) · [Transformer 文件级来源](Transformer/SOURCES.md) · [十题验证记录](benchmarks/sdm374-validation-10/) · [历史六模型](tsp_neural/README.md)

**复核当前模型时，先看 D24、POMO、LEHD 和 TTPL。** D24 提供主干与权重，POMO 提供八视图增强思路，LEHD 与 TTPL 共同说明课程基线。下文分别标明直接复用、项目实现、离线标注和历史对照，括号中的短名可在 BibTeX 中检索。

## 1. 当前提交模型与基线

| 来源 | 实际采用的内容 | 项目中的位置 |
| --- | --- | --- |
| Qing Luo 等，[Efficient Decoder Scaling Strategy for Constructive Neural Routing Solvers](https://openreview.net/pdf?id=oZT5mxz9Nn)，NeurIPS 2026（`luo2026scaling`） | 直接复用 24 层、宽度 128 的门控 Transformer 和作者第 60,000 步权重。多头注意力、ReZero 残差与按城市数缩放均来自上游。 | [官方模块](Transformer/official/) · [官方检查点](Transformer/weights/D24_W128_step60000.pt) · [加载与逐城构造](Transformer/tsp_neural/deep_decoder.py) |
| Kwon 等，[POMO](https://arxiv.org/pdf/2010.16011#page=12)，NeurIPS 2020（`kwon2020pomo`） | 采用论文的八重坐标增强思路。本项目固定从城市 0 开始，四旋转加四镜像各生成一条路线，用题目原始距离选择最短一条。 | [坐标变换](Transformer/tsp_neural/tour_geometry.py) · [八路构造与动作重放](Transformer/tsp_neural/closing_decode.py) |
| Fu Luo 等，[Neural Combinatorial Optimization with Heavy Decoder](https://arxiv.org/abs/2310.07985)，NeurIPS 2023（`luo2023lehd`） | LEHD 在解码时反复计算当前可选城市间的关系。项目用它做课程基线和早期模型主干。 | [原版项目](https://github.com/CIAM-Group/NCO_code/tree/main/single_objective/LEHD) · [LEHD 适配](tsp_neural/direct_lehd.py) |
| Yuanyao Chen 等，[Test-Time Projection Learning](https://arxiv.org/abs/2506.02392)，NeurIPS 2025（`chen2025ttpl`） | 课程版本使用 TTPL 的 `projection_1k`、最近 100 个候选和逐步八视图分数融合，输出一条路线。另测的 LEHD 独立八视图使用相同主干，分别解码后择短。 | [锁定的源码与权重](tsp_neural/released.py) · [基线运行入口](run_validation10.py) |

**本组实现。** [提交入口](Transformer/submit_transformer.py) 将城市坐标转为逐步的神经决策，固定已选顺序。构造完成后只做距离计分、择优、编号转换和合法性检查。当前提交配置的重建次数为 0。默认 [Multi 策略头](Transformer/tsp_neural/strategy.py) 使用隐藏状态和 [16 个几何特征](Transformer/tsp_neural/scale_decoder.py) 修正下一城分数，四种策略各用于一个旋转与一个镜像。[训练脚本](Transformer/tsp_neural/scale_train.py) 用相同前缀训练几何头及去掉几何输入的对照头，保持官方 D24 参数冻结。论文原有结构、八视图增强、项目训练的校准头应分别归因。

D24 自身的技术来源还包括 [Transformer](https://arxiv.org/abs/1706.03762)、[门控注意力](https://arxiv.org/abs/2505.06708)、[ReZero](https://proceedings.mlr.press/v161/bachlechner21a.html) 和 [跨规模注意力修正](https://doi.org/10.1016/j.neunet.2025.107380)。具体公式、论文版本、代码与原文件对应关系见 [Transformer/SOURCES.md](Transformer/SOURCES.md)。

## 2. 训练、评测与参考值

| 来源 | 用途及适用范围 |
| --- | --- |
| [SDM374 Project 2 课件](SDM374_Project2_v2.pptx)、课程发放的十题验证包 | 课件给出任务和比较要求。十题的 `inputs_xy.npz`、`distances.npz`、`reference.csv` 和 `evaluate.py` 来自课程。输入是坐标，择优和评分使用原始整数距离矩阵，汇总取未舍入逐题 Gap 的平均值。[CSV 的 Greedy 与 Aug8](benchmarks/sdm374-validation-10/paired.csv) 和实跑的两种 LEHD 分列，未推断 CSV 背后的模型。 |
| [TTPL 公开数据](https://github.com/CIAM-Group/TTPL/blob/d9687fc310080a0dc67fe2a646440161d11ed025/TTPL/README.md) · [课程评测代码](Transformer/evaluate_transformer.py) | 公开千城 128 题取自 `MCTS_tsp1000_test_concorde.txt`。课程 `avg_aug_gap` 为 100 × (模型总长 / 随题参考总长 − 1)。分母与下行的 Concorde 参考有区别，随题 Gap 不能直接解释为距已证最优解的误差。 |
| Lvda Chen 等，[MaskCO](https://proceedings.iclr.cc/paper_files/paper/2026/hash/d85816bf41e54d9b0847e02249f4fcc6-Abstract-Conference.html)，ICLR 2026（`chen2026maskco`） | [固定训练划分](https://huggingface.co/datasets/Rick242420/MaskCO/blob/b2b624775f1a88d9b47af21fc6ff49e9d323aba0/tsp/tsp1000_uniform_1.28m_new.npz) 提供均匀图和教师路线。[公开测试数据](https://huggingface.co/datasets/Rick242420/MaskCO/tree/main/tsp) 中的 `tsp1000_concorde_23.11812.npz` 仅用于同坐标的参考长度复核。使用数据与论文对照，未加载 MaskCO 网络。 |
| 项目生成的训练图和压力图 | [历史教师池](tsp_neural/README.md#权重和数据) 包含公开训练样本、旧训练图与项目合成图。[教师修订](tsp_neural/construction_data.py) 离线比较旧标签、SIL 与 LKH 候选。[校准实验](Transformer/SOURCES.md) 从修订池取 307 张，另合成 205 张压力图。离线教师只生成训练目标或评测参考。 |
| Mu 等，[IRIDIA RUE 补充数据](https://iridia.ulb.ac.be/supp/IridiaSupp2017-010/)，2017 · [论文](https://doi.org/10.1007/s10732-018-9374-0)，2018（`mu2018scaling`） | 均匀千城泛化评测。用 EUC_2D 逐边取整，采用发布方提供的 Concorde 已证最优长度。 |
| Fang 等，[INViT](https://proceedings.mlr.press/v235/fang24c.html)，ICML 2024（`fang2024invit`） | [作者仓库及 MSVDRP 数据](https://github.com/Kasumigaoka-Utaha/INViT) 提供 clustered1、clustered2、explosion、implosion 四类千城评测图。参考值取公开十次 LKH3 中的最好结果，不保证最优。未使用其网络权重。 |
| Reinelt，[TSPLIB](https://doi.org/10.1287/ijoc.3.4.376)，1991（`reinelt1991tsplib`） | [实例与格式](https://comopt.ifi.uni-heidelberg.de/software/TSPLIB95/) · [最优值表](https://comopt.ifi.uni-heidelberg.de/software/TSPLIB95/tsp/TSP-BEST.html)。[251 题扩展评测](tsp_neural/EXTENDED_BENCHMARK.md) 含 7 道 TSPLIB、100 道 IRIDIA、16 道 INViT 和 128 道项目合成压力题，比较的是历史六模型与 LEHD。 |

## 3. 公开源码、权重与许可记录

版本以实际文件、下载器和实验环境记录为准。代码许可、模型权重许可和数据许可分别核对。下表只说明本项目使用的材料和已找到的上游声明。未列明确授权时，请先向相应作者核实拟进行的再分发或其他使用。

| 上游与版本 | 文件、调用方式和许可说明 |
| --- | --- |
| [CIAM-Group/Efficient-Decoder-Scaling @ fbd29a4](https://github.com/CIAM-Group/Efficient-Decoder-Scaling/tree/fbd29a492c7cfaea69fe0a7e9682022f979c4c3c) | 仓库内原样保存两份推理源码和 [作者权重](https://drive.google.com/file/d/13Jd6ROjAgyOCIFO8JqRXWiCqZU1glQLf/view)。固定提交未见独立 LICENSE，检查点未见单列的再分发授权。[目录哈希](Transformer/SHA256SUMS) |
| [CIAM-Group/TTPL @ d9687fc](https://github.com/CIAM-Group/TTPL/tree/d9687fc310080a0dc67fe2a646440161d11ed025/TTPL/lehd/TSP) | 外部获取 `TSPModel.py`、`projection.py` 及 [checkpoint-150.pt](https://github.com/CIAM-Group/TTPL/blob/d9687fc310080a0dc67fe2a646440161d11ed025/TTPL/lehd/TSP/result/TSP100_model/checkpoint-150.pt)，[下载器](tsp_neural/released.py) 校验三项哈希。固定提交未见独立 LICENSE。 |
| [CIAM-Group/NCO_code](https://github.com/CIAM-Group/NCO_code) · [POMO](https://github.com/yd-kwon/POMO) | D24 作者在仓库中致谢这两个项目。早期实验另调用原版 LEHD。NCO_code 的 [根目录许可证](https://github.com/CIAM-Group/NCO_code/blob/main/LICENSE) 标为 MIT，[LEHD 说明](https://github.com/CIAM-Group/NCO_code/blob/main/single_objective/LEHD/README.md) 写明非商业用途。该声明不替代 TTPL 或 D24 自己的条款。 |
| [CIAM-Group/SIL @ 9ec783e](https://github.com/CIAM-Group/SIL/tree/9ec783e90a1631f7b95f84eb20f8f9751cb45c10) | [本地改编](tsp_neural/model.py) 保留 SIL 检查点布局，按给定合法候选返回原始分数。保留 [MIT 许可全文](tsp_neural/LICENSE-SIL)，© 2025 CIAM-Group。[作者千城检查点](https://drive.google.com/file/d/1nT2_JkghMjasHpZY2i_dhrGnhvbOlxTV/view) 与只提取 `model_state_dict` 的发布文件分别见 [训练说明](tsp_neural/README.md#权重和数据) 和 [发布哈希](tsp_neural/released.py)。 |
| [Thinklab-SJTU/MaskCO](https://github.com/Thinklab-SJTU/MaskCO) | 使用作者发布的数据。[Hugging Face 数据卡](https://huggingface.co/datasets/Rick242420/MaskCO) 标为 MIT。其他上游数据仍应查看各自说明。 |
| [c4v4/LKH3 @ 5bd6368](https://github.com/c4v4/LKH3/tree/5bd63680970445d4a595ca2c966ac593b0b32ad1) | 外部编译运行，供离线标注、参考长度及早期混合搜索使用。上游 [说明](https://github.com/c4v4/LKH3/blob/5bd63680970445d4a595ca2c966ac593b0b32ad1/README.md) 限学术、非商业使用。 |
| [nagata-yuichi/GA-EAX @ 015dfbe](https://github.com/nagata-yuichi/GA-EAX/tree/015dfbe9f267230f78787bd244af393ffc018900) | [构建脚本](build_quality_eax.py) 对 Large 版增加种子与进度输出。[MIT](https://github.com/nagata-yuichi/GA-EAX/blob/015dfbe9f267230f78787bd244af393ffc018900/LICENSE)，© 2021 Yuichi Nagata。 |
| [liangxinedu/NeuroLKH @ 32ab884](https://github.com/liangxinedu/NeuroLKH/tree/32ab884c2fe6548ca4011eeb181af70fbfedc72b) | [早期对照入口](neural_tsp/competitors.py) 调用外部 SparseGCNModel、预训练权重和配套 LKH。作者要求引用论文，根目录未见独立 LICENSE。 |
| [Concorde](https://www.math.uwaterloo.ca/tsp/concorde.html) | 预计算参考值的来源之一。[早期精确求解](neural_tsp/exact.py) 也可调用安装在外部的程序。官网说明仅供学术研究使用，其他用途联系作者。 |

## 4. 历史实验与新研究的文献边界

- **历史神经模型。** Fu Luo 等的 [SIL，ICLR 2025](https://proceedings.iclr.cc/paper_files/paper/2025/hash/264f2e10479c9370972847e96107db7f-Abstract-Conference.html) 提供自改进学习和千城初始化。[几何打分](tsp_neural/geometry.py)、[回程锚点与双端构造](tsp_neural/ending.py) 由项目实现。固定端点的剩余问题可对照 [BQ-NCO](https://arxiv.org/abs/2301.03313)，[轻量指针模型](tsp_neural/direct_pointer.py) 与 [片段合并模型](tsp_neural/fragment.py) 分别参考 [Pointer Networks](https://arxiv.org/abs/1506.03134) 和 [Mele 等的多片段构造研究](https://arxiv.org/abs/2108.10224)。后三项为方法背景。
- **早期混合搜索。** [质量版复现说明](repro/README.md) 和 [历史结果](RESULTS.md) 涉及 [Helsgaun 的 LKH-3](https://keldhelsgaun.github.io/LKH/LKH-3/)、[Nagata 与 Kobayashi 的 GA-EAX](https://doi.org/10.1287/ijoc.1120.0506)、[Xin 等的 NeuroLKH](https://proceedings.neurips.cc/paper/2021/hash/3d863b367aa379f71c7afc0c9cdca41d-Abstract.html) 与 [Concorde](https://www.math.uwaterloo.ca/tsp/book/index.html)。[子回路消除](https://doi.org/10.1287/opre.2.4.393)、[子集动态规划](https://doi.org/10.1137/0110015) 和 [2-opt](https://doi.org/10.1287/opre.6.6.791) 仅属早期实现。以上搜索与精确求解程序均不参与当前 D24 路线生成。
- **多策略与视图实验。** [PolyNet，ICLR 2025](https://arxiv.org/abs/2402.14048) 启发同一解码器的多种策略，[FiLM，AAAI 2018](https://arxiv.org/abs/1709.07871) 提供按策略缩放和平移隐藏特征的形式，[Sym-NCO，NeurIPS 2022](https://arxiv.org/abs/2205.13209) 启发多角度正交变换。当前发布的 [Multi](Transformer/tsp_neural/multi.py) 使用固定八视图与条件策略头。自适应选视图仅用于消融实验。

[RESULTS.md](RESULTS.md) 中的 MaskCO、SIT 和 [Fast T2T](https://proceedings.neurips.cc/paper_files/paper/2024/hash/352b13f01566ae34affacc60e98c16af-Abstract-Conference.html) 论文成绩转引自 [MaskCO 表 1](https://openreview.net/pdf?id=psUjNnLhl9#page=7)。这些数字来自作者实验，硬件、预算与本项目不同。

## 5. 软件环境

[独立推理依赖](Transformer/requirements.txt) 为 [PyTorch](https://github.com/pytorch/pytorch/blob/main/LICENSE) 和 [NumPy](https://numpy.org/doc/stable/license.html)。校准训练使用 [AdamW](https://arxiv.org/abs/1711.05101)。历史代码还用到 [SciPy](https://github.com/scipy/scipy/blob/main/LICENSE.txt) 的空间索引和 [Delaunay 三角剖分](https://docs.scipy.org/doc/scipy-1.10.1/reference/generated/scipy.spatial.Delaunay.html)、[milp](https://docs.scipy.org/doc/scipy-1.10.1/reference/generated/scipy.optimize.milp.html) 调用的 [HiGHS](https://github.com/ERGO-Code/HiGHS)、可选的 [Numba](https://github.com/numba/numba/blob/main/LICENSE) 和绘图用的 [Matplotlib](https://matplotlib.org/stable/project/license.html)。历史容器版本和依赖哈希见 [Dockerfile](repro/Dockerfile)、[训练环境](repro/recipe.json) 与 [依赖锁定文件](repro/requirements-region.txt)。
