# D24-W128 的论文、代码与权重来源

本目录使用 CIAM-Group 公开的 D24-W128 网络和预训练权重。项目实现了逐城推理、八视图独立构造、原始距离择优、路线重放和课程评分，默认使用本组训练的 [Multi 校准头](weights/multi.pt)。运行 `python run.py --model base` 可单独复现原版主干的八视图结果。

[项目完整来源索引](https://github.com/Dookir/SDM374-Project2/blob/main/REFERENCES.md) · [可导入文献管理器的 BibTeX](https://github.com/Dookir/SDM374-Project2/blob/main/references.bib) · [文件校验和](SHA256SUMS)

## 1. 主干来自哪里

Qing Luo, Fu Luo, Ke Li, Zhenkun Wang. **[Efficient Decoder Scaling Strategy for Constructive Neural Routing Solvers](https://openreview.net/pdf?id=oZT5mxz9Nn)**. NeurIPS 2026. 引用键 `luo2026scaling`。同一工作的 [arXiv 初稿](https://arxiv.org/abs/2603.00430v1) 题名省略了 “Constructive”。[作者仓库](https://github.com/CIAM-Group/Efficient-Decoder-Scaling) 也致谢 [LEHD](https://github.com/CIAM-Group/NCO_code/tree/main/single_objective/LEHD) 和 [POMO](https://github.com/yd-kwon/POMO)。

| 本目录文件 | 上游原件 | 使用方式 |
| --- | --- | --- |
| [official/TSPModel.py](official/TSPModel.py) | [eval/TSPModel.py](https://github.com/CIAM-Group/Efficient-Decoder-Scaling/blob/fbd29a492c7cfaea69fe0a7e9682022f979c4c3c/eval/TSPModel.py) | 原样保留门控注意力、解码层、城市嵌入和输出层 |
| [official/ResidualNorm.py](official/ResidualNorm.py) | [eval/ResidualNorm.py](https://github.com/CIAM-Group/Efficient-Decoder-Scaling/blob/fbd29a492c7cfaea69fe0a7e9682022f979c4c3c/eval/ResidualNorm.py) | 原样保留可学习残差系数 |
| [weights/D24_W128_step60000.pt](weights/D24_W128_step60000.pt) | [作者检查点](https://drive.google.com/file/d/13Jd6ROjAgyOCIFO8JqRXWiCqZU1glQLf/view) · [权重目录](https://drive.google.com/drive/folders/1cK2d5ANbhJ4LzlP93qUmctGbIqOo4OVk) | 24 层、宽度 128 的公开权重，训练校准头时保持冻结 |

两份源码锁定到 [fbd29a492c7cfaea69fe0a7e9682022f979c4c3c](https://github.com/CIAM-Group/Efficient-Decoder-Scaling/tree/fbd29a492c7cfaea69fe0a7e9682022f979c4c3c)。主干 SHA-256 为 `a8f310ba24fcd7bc8a8228796e0af0e2f8c5df685c95ce6d762c6b2274c621ab`。[加载器](tsp_neural/deep_decoder.py) 在导入源码、载入权重前分别校验。可用 `python verify.py` 校验整包并运行 [上游概率一致性测试](checks/check_official.py)。

**许可范围。** 上述固定提交中未找到独立的代码许可文件，公开检查点也未见单列的再分发授权。引用和校验用于说明来源，本项目不代上游授予任何额外权利。再分发代码或权重前请核实作者授权。

## 2. 哪些设计来自论文

| 方法 | 在本目录中的作用 |
| --- | --- |
| [Vaswani 等，Transformer，2017](https://arxiv.org/abs/1706.03762) · [Luo 等，LEHD，2023](https://arxiv.org/abs/2310.07985) | 多头注意力建模城市关系。重解码器在每一步重新处理起点、当前城和全部未访问城市。 |
| [Qiu 等，门控注意力，2025](https://arxiv.org/abs/2505.06708) · [Bachlechner 等，ReZero，2021](https://proceedings.mlr.press/v161/bachlechner21a.html) · [Xiao 等，规模泛化，2025](https://doi.org/10.1016/j.neunet.2025.107380) | [D24 原文附录 B](https://arxiv.org/html/2603.00430#A2) 说明了这些设计的来源。官方层通过 sigmoid 门控注意力输出、学习残差系数，并将注意力分数乘以 `log(N)/log(100)`，千城时该因子为 1.5。 |
| [Kwon 等，POMO，NeurIPS 2020](https://arxiv.org/pdf/2010.16011#page=12) | 借鉴正方形八重增强。这里八个视图均从城市 0 开始，共享权重，独立生成。没有使用 POMO 的多起点强化学习训练。 |
| [Hottung 等，PolyNet，ICLR 2025](https://arxiv.org/abs/2402.14048) · [Perez 等，FiLM，AAAI 2018](https://arxiv.org/abs/1709.07871) | 借鉴共享网络学习多种策略、按条件缩放和平移特征的思路。本组自行设计四类教师边权重和视图分配，自行训练。未复制这两项工作的源码或权重。 |
| [Loshchilov 与 Hutter，AdamW，ICLR 2019](https://arxiv.org/abs/1711.05101) | 项目用 AdamW 训练校准头，主干参数不更新。 |

## 3. 项目实现与训练来源

1. [逐城解码](tsp_neural/deep_decoder.py) 缓存坐标嵌入，屏蔽已访问城市，在所有剩余城市中选取最高分。每步只追加城市。原文件中保留的修复参数不在这条推理路径中使用。
2. [视图变换](tsp_neural/tour_geometry.py) 做四种直角旋转和四种镜像。[独立解码](tsp_neural/multi.py)与[动作重放](tsp_neural/closing_decode.py) 记录每条边，按原题距离从八个完整输出中选一条，检查与动作记录一致。零重建，无 2-opt、LKH 或 RRC 后处理。
3. [几何校准模块](tsp_neural/scale_decoder.py) 读取 128 维隐藏状态和 16 个特征，包括局部尺度、8/32 近邻未访问比例、转角和剩余城市比例。校准只影响下一城的分数。[scale-0900.pt](weights/scale-0900.pt) 启用几何特征，[hidden-0900.pt](weights/hidden-0900.pt) 把这些特征置零作对照。两份权重均由项目训练，见 [训练代码](tsp_neural/scale_train.py) 和 [选模记录](selection.json)。
4. 校准实验 `tsp-d24-scale-v1` 采用 512 张千城训练图，种子 3742040，每个头 900 步、每步 32 个教师前缀。其中 205 张均匀图和 102 张非均匀图取自项目修订教师池，均匀图源自 [MaskCO 训练划分](https://huggingface.co/datasets/Rick242420/MaskCO/blob/b2b624775f1a88d9b47af21fc6ff49e9d323aba0/tsp/tsp1000_uniform_1.28m_new.npz)。其余 205 张为项目合成压力图，使用 [LKH-3](https://github.com/c4v4/LKH3/tree/5bd63680970445d4a595ca2c966ac593b0b32ad1) 离线标注。训练归档 SHA-256 为 `6cd37a9a3cc34cff727f2491e847cac44ce12e531ac7a38f10d55879ba21ed94`。这些数字只描述项目校准头的训练，D24 预训练由原作者完成。
5. 正式提交使用 [Multi 的策略头与配对训练](tsp_neural/strategy.py) 和 [固定视图解码](tsp_neural/multi.py)。在上述 512 图上从原几何头初始化，种子 3742048，以相同前缀分别训练单策略对照和多策略头，各 900 步，每步 32 个状态。根据教师下一条边的局部尺度、邻域状态、剩余比例和方向，对四种策略分配软权重。推理阶段只使用当前前缀、输入坐标、策略编号和网络表示。每个策略固定对应一个旋转和一个镜像。是否启用几何修正由坐标间距决定。
6. [最终权重](weights/multi.pt) 的 SHA-256 为 `b32698a85133a8d14d7418a10aa97aa27b0bf8cb0590fcfbf77e2cb11074ecc5`。它包含四种策略共享的校准头及条件参数。运行 Multi 只需该文件和 D24 主干。旧的 `scale-0900.pt` 用于训练初始化和历史对照，`hidden-0900.pt` 仅供对照。完整 [参数与哈希](selection.json) 和 [逐组结果](multi_results.json) 随包提供。

## 4. 课程比较如何复核

课程基线结合 [Luo 等的 LEHD](https://arxiv.org/abs/2310.07985) 与 [Chen 等的 TTPL，NeurIPS 2025](https://arxiv.org/abs/2506.02392)。[TTPL 固定版本](https://github.com/CIAM-Group/TTPL/tree/d9687fc310080a0dc67fe2a646440161d11ed025/TTPL/lehd/TSP) 提供网络、投影函数与 TSP100 检查点。原生基线在每步融合八视图分数，生成一条路线。独立八路择短的 LEHD 作为另一组对照。两组均关闭 RRC。

- [千城评测](evaluate_transformer.py) 对同一批输入计算 `avg_aug_gap = 100 × (Σ模型长度 / Σ随题参考长度 − 1)`。随题参考和另行核对的 Concorde 参考应分列。
- [十题验证](validation10/paired.csv) 使用 SDM374 课程发放的坐标、整数距离矩阵、参考值和评分器。模型只读坐标。按原矩阵选出最短的原始输出，再求十个未舍入 Gap 的算术平均。课程 CSV 中的 Greedy、Aug8 另列，不能凭名称认定为 LEHD。
- 包内提供 [五组推理记录](validation10/raw/) 和 [独立评分脚本](score_validation10.py)。课程原始题包和 LEHD 权重未随本目录分发。重新生成 LEHD 记录可查 [项目评测入口](https://github.com/Dookir/SDM374-Project2/blob/60cd861c9e3b43e4894bd98d242698a4df168120/run_validation10.py)。

推理和校准依赖 [PyTorch](https://github.com/pytorch/pytorch/blob/main/LICENSE) 与 [NumPy](https://numpy.org/doc/stable/license.html)，版本要求见 [requirements.txt](requirements.txt)。
