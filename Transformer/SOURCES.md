# 代码、模型与评测来源

## 官方模型

CIAM-Group 的 [Efficient Decoder Scaling Strategy for Constructive Neural Routing Solvers](https://openreview.net/pdf?id=oZT5mxz9Nn) 提供了门控注意力、解码器扩展与按问题规模缩放注意力的设计。本目录使用 24 层、宽度 128 的公开模型。原始代码版本为 [fbd29a4](https://github.com/CIAM-Group/Efficient-Decoder-Scaling/tree/fbd29a492c7cfaea69fe0a7e9682022f979c4c3c)。

| 目录内文件 | 原始出处及用途 |
| --- | --- |
| [official/TSPModel.py](official/TSPModel.py) | [原始网络定义](https://github.com/CIAM-Group/Efficient-Decoder-Scaling/blob/fbd29a492c7cfaea69fe0a7e9682022f979c4c3c/eval/TSPModel.py)，含门控多头注意力与解码层 |
| [official/ResidualNorm.py](official/ResidualNorm.py) | [原始残差层](https://github.com/CIAM-Group/Efficient-Decoder-Scaling/blob/fbd29a492c7cfaea69fe0a7e9682022f979c4c3c/eval/ResidualNorm.py) |
| [weights/D24_W128_step60000.pt](weights/D24_W128_step60000.pt) | [公开预训练权重](https://drive.google.com/file/d/13Jd6ROjAgyOCIFO8JqRXWiCqZU1glQLf/view)，对应 [官方权重目录](https://drive.google.com/drive/folders/1cK2d5ANbhJ4LzlP93qUmctGbIqOo4OVk) |

两个源码文件和主干检查点的 SHA-256 见 [SHA256SUMS](SHA256SUMS)。官方部分仅带入 D24 推理所用的两个模块和一个检查点。上游固定提交未列出单独的 LICENSE 文件，本项目未对上游代码和权重另行授予许可。

## 项目实现

- [逐城解码](tsp_neural/deep_decoder.py) 缓存城市嵌入，按访问状态挑选候选，调用原始解码层。每步只追加一座城市。对原网络的数值一致性检查见 [check_official.py](checks/check_official.py)。
- [独立八视图和动作重放](tsp_neural/closing_decode.py) 采用 [POMO](https://arxiv.org/abs/2010.16011) 中的正方形对称增强思路，每个视图从同一城市开始。保留原始输出及边序列。
- [校准模块](tsp_neural/scale_decoder.py) 与两份 900 步校准头由本项目训练。训练前缀和模型自己的决策记录分开使用。校准只改变尚未选定的下一城分数。
- 十题对比中，课程基线采用 [TTPL 的 LEHD](https://github.com/CIAM-Group/TTPL/tree/d9687fc310080a0dc67fe2a646440161d11ed025/TTPL/lehd/TSP)。随包附当时的推理记录，用于复核固定基线。需要重新运行 LEHD 时，参见 [项目原始评测入口](https://github.com/Dookir/SDM374-Project2/blob/60cd861c9e3b43e4894bd98d242698a4df168120/run_validation10.py)。
