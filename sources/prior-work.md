# 一手文献、实现与反证条件

检索日期为 2026-12-02，终审补查于 2026-12-03。检索词包括 Muon、Newton–Schulz iteration budget、per-layer、early stopping、orthogonalization、random sketch 和 spectral estimation。先查题目指定论文，再从 AMO、Polar Express 和后续比较的参考文献核对原文。本报告的贡献范围是指定小模型上的逐投影干预、相邻轮探针和成本比较。

| 已有工作及原始材料 | 本实验改变或控制的变量 | 会推翻对应假设的观察 |
|---|---|---|
| [Jordan，Muon](https://kellerjordan.github.io/posts/muon/) 在隐藏矩阵上用固定五轮五次多项式 | 使用同一递推和 FP32 内核，测四轮、五轮及跨步判断 | 若四、五轮的质量差超出冻结界限，即不能一概减一轮 |
| [Kingma 与 Ba，Adam v9](https://arxiv.org/abs/1412.6980v9) 和 [Loshchilov 与 Hutter，AdamW v3](https://arxiv.org/abs/1711.05101v3) 提供自适应矩与解耦权重衰减 | 嵌入、输出头、位置及归一化参数共用 AdamW，隐藏矩阵另设全 AdamW 对照 | 若合格 AdamW 同损失更快，则节省 Muon 内循环不足以赢得全训练 |
| [Kimi Team，K2 v2，算法 1](https://arxiv.org/html/2507.20534v2) 提供更新后的逐头 Q/K 缩放 | 同一动量、权重衰减和 RMS 缩放，固定/探针分别交叉有无 QK-Clip | 若尖峰触发或损失变化只出现在某个裁剪条件，就不能把影响全归于预算 |
| [Amsel 等，Polar Express v5](https://arxiv.org/abs/2505.16932v5) 优化多轮多项式。[作者实现](https://github.com/NoahAmsel/PolarExpress) | 同设备运行默认十轮系数表的前五轮，并在已存矩阵测一至十轮 | 若固定高质量多项式同损失成本更低，会否定在线探针的净优势 |
| [Zhuang 等，AMO v2，算法 1、附录 G.2](https://arxiv.org/html/2605.17806v2) 先观察算子谱几何，再分配轮数、重配系数并锁定。A1 只改变轮数 | 最近似的预算分配对手。运行其公开 A1 规则，以及六种算子、压缩观测时域的 AMO-small。另比较仅凭四支固定随机向量、连续按窗口授权的预算 | 若固定排序在相同形状乘法预算下等效，或周期重审的成本抵消节省，则没有在线优势 |
| [Huang，Cubic-5 v1，式 20 后系数表](https://arxiv.org/html/2606.00371v1) 用低阶多项式降低单轮成本 | 逐项实现该文五组系数，每轮两次 GEMM，同样享有两档学习率 | 若该轻量基线在质量约束下更快，就不能以胜过固定五轮五次式宣称普适加速 |
| [Yang 等，PRISM，ICML 2026](https://proceedings.mlr.press/v306/yang26ca.html) 通过随机草图拟合多项式。[Topollai 与 Choromanska，v1](https://arxiv.org/html/2609.33047) 回收 Gram 谱矩并在候选多项式之间选择 | 两者都改变多项式。本研究固定 Jordan 系数，只判断下个窗口能否少用最后一轮。两篇作为相邻问题的原文参照 | 若谱矩筛选或重新拟合在相同 NLL 与开销下更优，本研究不能把小模型结果外推为方法间优势 |
| [Assalouh 等，BMuon v1](https://arxiv.org/abs/2610.23571v1) 在隐藏层块之间预算通道容量，用于结构化压缩 | 本实验保持网络形状，改变矩阵多项式的轮数。共享词语“预算”，计量对象分别是通道容量和运算 | 通道压缩可能改变训练和推理开销。这里的矩阵轮数结果只适用于固定形状 |

作者仓库、实际查到的提交号和 PyTorch 发行标签列在 [revisions.json](revisions.json)。AMO 和谱矩论文的所查原文未提供可确认的专用训练仓库提交。Cubic-5 从作者论文中的数表重建。Kimi-K2 作者仓库用作来源定位，本项目复现其标准多头注意力裁剪分支。PyTorch 二进制实际编译提交另见环境日志。PRISM 与 GPT-opt 的 polar 分支由作者页面直接链接。大规模原论文的训练和下游分数均未冒充本地复现。

IEEE 模板采用 [IEEE Author Center 的会议模板入口](https://conferences.ieeeauthorcenter.ieee.org/write-your-paper/authoring-tools-and-templates/) 指定的 IEEEtran 默认两栏版式。项目附带未修改的 IEEEtran 1.8b 类与 IEEEtran 1.14 BibTeX 样式，分别来自 [CTAN 类文件](https://ctan.org/pkg/ieeetran) 与 [IEEEtran BibTeX](https://ctan.org/pkg/ieeetran-bibtex)。
