# 第 12 题 · Muon 矩阵迭代预算

梁家聪（Jiacong Liang）的双语研究报告与复现包，版本 1.0.0。

在 11,555,328 参数的语言模型上，**Q、K 投影各用四轮、其余投影保留五轮，通过了短程配对 $t$ 质量判据**。本研究在两个 CPython 语域分别做 32 步 CPU 训练，终点质量界限为 0.03 纳特/词元。每域有三个配对种子，精确符号检验对中位差的单侧 $p=0.125$。V、注意力输出 O、前馈升降维、整块减轮及 5% 同损失时间节省均缺少足够证据。[终审报告](AUDIT.md)

[中文论文](paper/zh.pdf) · [英文论文](paper/en.pdf) · [中文 TeX](paper/zh.tex) · [英文 TeX](paper/en.tex) · [共享文献库](paper/references.bib)

## 主要结果

| 配对实测 | 技术文档 | Python 源码 |
|---|---:|---:|
| Q/K 一起减轮相对固定五轮，独立复验的终点 NLL 增量 | +0.0032 | +0.0079 |
| 上述增量的单侧同时 95% 上限，阈值为 +0.03 | +0.0122 | +0.0143 |
| 上述规则达到同一 NLL 的平均配对用时变化及 95% 区间 | −2.5% [−5.4%, +0.5%] | −2.4% [−8.9%, +4.1%] |
| 在线探针缩短的矩阵更新比例 | 27.1% | 34.2% |
| 在线探针相对固定五轮减少的正交化 GEMM 运算量 | 3.6% | 4.6% |
| 在线探针每训练步的直接探针时间 | 2.19 ms | 2.50 ms |
| 在线探针 / Cubic-5，复用配置后的同损失时间 | 3.12 / 3.29 s | 3.83 / 3.82 s |
| 在线探针 / Cubic-5，含校准和调参的首次同损失时间 | 21.88 / 11.50 s | 22.20 / 11.90 s |

主对照由开发数据选定，两域均为 Cubic-5。以上相对时间先在同种子内计算，再跨种子平均。整步、优化器和达标计时已包含在线审查、实际第五轮、必要回退及探针。首次账单为每个方法承担各自两次学习率开发训练，使用探针的方法加上两域共 9.72 秒的校准。CPU 壁钟按实际秒记录。

更便宜的替代、几何质量与终点 NLL 是不同的比较。PE-5 在原留出面板得到最低平均终点 NLL（4.6329 / 4.5582），在线探针为 4.6705 / 4.5936。筛选频率最高的是 K。原始判据下，精确回放中后来越过几何阈值的已减轮更新分别为 51/165 和 45/261。每步都审查时，72 次矩阵更新均无法减轮，探针回放每次净增加 0.799 ms。每四步审查一次时净增加 0.047 ms，95% 区间跨零。

## 最小复现

在本目录的 PowerShell 中运行以下命令。

```powershell
.\reproduce.ps1 -Mode Verify
```

该命令运行正确性测试，从保存的逐步记录重建结果表、区间、图和双语 PDF，核对源文件哈希、配对数据、预算、引用编号和论文数值。新环境需要 Windows x86-64、Python 3.13、Tectonic 或 XeLaTeX 与 BibTeX，并备有 Times New Roman 或 TeX Gyre Termes、宋体或 Noto CJK 中文字体。Windows 实测环境使用 Tectonic 0.17 和 [锁定的 23 个包](requirements-win-py313.lock)。可用 `-PythonPath` 指定已经准备好的隔离解释器。解包后如需验证发布版原文件，请先运行 `python src/package_release.py`，再运行复现命令。复现会重建 PDF 与计时记录，可在副本中运行。[验证报告](results/verification.json) · [编译记录](logs/paper_build.json)

```powershell
.\reproduce.ps1 -Mode Full
```

Full 在新的 reproductions 子目录从语料开始训练，顺序运行开发、冻结、主比较、矩阵回放、单项和联合消融、开发文件专用校准复验，最后生成新 CSV 和验证记录。计时、硬件上开发选出的最快参考和区间可随机器变化。Verify 重建本文所报告的固定实验。两种模式分别覆盖原始证据复算与重新测量。

单独重跑终审的 48 次训练时，请先备好语料，并在锁定环境中运行 `python src/audit_retrain.py --out tmp/retrain-new`。终审重跑数据、引用方式及使用范围见 [终审报告](AUDIT.md)、[引用元数据](CITATION.cff) 和 [许可说明](LICENSE-NOTES.md)。

## 证据与实现

| 需要核对的内容 | 文件 |
|---|---|
| 模型、计时器、参数路由、每窗口的探针与守卫 | [模型](src/model.py)、[训练与决策](src/training.py)、[矩阵迭代](src/polynomial.py) |
| 数据来源、词表、文件级分区与校验和 | [数据说明](data/README.md)、[逐文件清单](data/manifest.json)、[获取与编码](src/data.py) |
| 开发批、阈值、学习率、质量护栏、对手选择、主实验停止规则 | [设计](configs/design.json)、[开发后冻结的配置](configs/frozen.json)、[调度器](src/experiment.py)、[原始试验日志](logs/) |
| 11 个训练组、66 次主实验、所有计时以及按种子配对区间 | [逐次训练](results/runs.csv)、[方法均值](results/arms.csv)、[绝对与百分比差](results/paired.csv)、[损失轨迹](results/learning_curves.csv) |
| 每个块和投影前后半程的减轮比例及单项质量消融 | [分层决策](results/layers.csv)、[20 项非劣检验](results/isolated_layers.csv)、[消融登记](configs/layer_registration.json) |
| Q/K 联合消融，三个新种子，排除原面板涉及的文件 | [登记](configs/joint_followup.json)、[逐次训练](results/joint_runs.csv)、[配对结果](results/joint_followup.csv) |
| 严格只取开发分区文件的校准，在第三套互斥评估文件上复验 | [登记](configs/devfiles_registration.json)、[第二次冻结](configs/devfiles_frozen.json)、[逐次训练](results/devfiles_runs.csv)、[完整区间](results/devfiles_summary.json) |
| 实际动量、精确回放、有效秩、四至五轮与一至十轮结果 | [矩阵样本](data/momenta/)、[探针诊断](results/diagnostics.csv)、[逐轮 SVD 诊断](results/singular_trajectories.csv) |
| 探针开销能否摊回，逐块观测及全部研究耗时 | [配对微基准](results/replay.csv)、[原始计时块](logs/replay.json)、[分阶段资源账](results/resource_account.json) |
| 硬件、运行时、测试和图表生成 | [设备](logs/hardware.json)、[PyTorch 构建](logs/environment.json)、[正确性测试](tests/test_experiment.py)、[结果生成](src/results.py)、[图表生成](src/present.py) |
| 一手文献、既有工作的差异与作者提交 | [查新对照表](sources/prior-work.md)、[仓库提交](sources/revisions.json) |

## 指标和成本口径

- NLL 按目标词元取自然对数交叉熵，每域固定面板 1,024 个目标词元。每四步一次评估。达标时间取第一次实际观测的检查点，包含初始化、数据就绪、训练和已发生的验证。原实验目标依次为 5.603793 和 5.603704。
- 静态对照只得到对应在线训练的三个形状总预算。整个 32 步的轮数与稠密矩阵乘运算量按形状严格一致。比较表免费提供这三个总量。若要额外跑在线方案以取得它们，逐次表另列取得成本。
- 六个算子和四个深度的消融有 20 个“分组×域”条件。采用按种子配对、20 项 Bonferroni 校正的单侧上限，两个域均须过护栏。联合 Q/K 复验重新登记了两域的区间，使用三个新种子和互斥评估文件。若每个新任务都要重做完整 66 次筛选，发现 Q/K 规则需 586.87 秒，首次综合达标成本约 600 秒。
- 主实验的校准批次是专用开发训练轨迹中的训练批。更严格的复验中，连产生这 768 个校准动量的文件也全部属于开发分区。新阈值为 0.5108。相对 Cubic-5，首次达标成本在两域分别多 9.88 和 10.40 秒。三个面板均按文件隔离，主实验、联合消融和严格校准分别使用各自登记的种子。
- 训练使用 FP32，谱诊断用 FP64 SVD 和相对最大奇异值 10⁻⁶ 的有效秩界。十项正确性测试覆盖瘦高/矮宽/方阵、秩亏、不可见方向、非法与零输入、阈值等号、范数突变、延迟生效、逐头裁剪、因果遮罩与匹配预算。两条独立重放精确复现原训练的决策和损失。
- 论文的判断是有限样本上的经验判断。随机探针并不提供逐矩阵误差保证，本项目没有依赖跳轮误差定理或收敛定理，也没有适用的 Lean 证明。失败训练记录为零，语料准备、预热、回放、软件环境和论文编译另行计时。

尚待验证的设置包括长程语言模型训练、BF16、真实注意力尖峰和 GPU 同质量卡时。六组、两域、五种子的单卡方案和 260 GPU 小时排期上限在 [硬件验证计划](GPU_PLAN.md)。代码、数据、权重与模板的许可范围见 [发布说明](LICENSE-NOTES.md)。
