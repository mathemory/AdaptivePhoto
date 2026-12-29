# 微光 · 低光照照片自适应增强

给定一张照片，模型先判断是否保留原图，再从轻量 U-Net、Gamma、CLAHE 和带增益或降噪的曝光曲线中选择处理方式。推理只读取输入图像，无需正常曝光参考图。项目提供单图和批量处理界面，以及在 LOL-v1 上训练和复核实验的代码。

**在 100 张留出暗图上，V2 的平均 SSIM 为 0.78512，V1 为 0.76070，固定八视图 U-Net 为 0.78417。** V2 对 115 张正常曝光输入全部保留原图。与固定八视图 U-Net 相比，V2 只在一张暗图上额外获益，平均耗时从 74.39 增至 117.51 毫秒/张。

[快速运行](#快速运行) · [V2 方法](#v2-方法) · [实验结果](#实验结果) · [训练与复核](#训练与复核) · [V2 对比图 PDF](adaptive_v2/comparison.pdf)

![官方与留出集的平均 SSIM 和逐图差值，正值表示 V2 更好](adaptive_v2/comparison.png)

上排比较各方法的平均 SSIM。下排按差值从小到大排列，每条线独立排序，同一横坐标不一定对应同一张照片。

## 快速运行

仓库已包含 [U-Net 权重](full/unet.pt) 和 [V2 路由器](adaptive_v2/router.joblib)。**处理自己的照片无需下载 LOL-v1，也无需训练。** 仅加载可信来源的模型文件。

### Linux 与 CUDA（实测环境）

实验使用 Ubuntu 22.04.5、AMD EPYC 7542、125 GiB 内存和一张 NVIDIA RTX A6000（48 GiB），驱动 550.163.01。软件版本为 Python 3.11.18、PyTorch 2.5.1+cu124、NumPy 2.2.6、pandas 2.3.3、scikit-learn 1.9.1、scikit-image 0.26.0 和 Gradio 6.34.0。以下命令从项目根目录运行，V2 加载模型时要求 CUDA 可用。

```bash
git clone https://github.com/mathemory/AdaptivePhoto.git
cd AdaptivePhoto
conda create -n adaptivephoto python=3.11 pip -y
conda activate adaptivephoto
python -m pip install -r requirements_server.txt
python -m pip check
python -c "import torch; assert torch.cuda.is_available(); print(torch.__version__, torch.version.cuda, torch.cuda.get_device_name(0))"
python adaptive_v2/app_v2.py
```

也可用 `conda env create -f environment.yml` 创建环境，再执行 `conda activate adaptivephoto`，跳过上面的环境创建与 pip 安装步骤。完整依赖见 [requirements_server.txt](requirements_server.txt) 和 [environment.yml](environment.yml)。

- **V2 网页**：打开终端打印的 `127.0.0.1` 地址，可查看实际选择的策略、保存 PNG 或批量下载 ZIP。服务只监听本机，按 Ctrl+C 退出。
- **V2 单图命令**：执行 `python adaptive_v2/retry.py image input.jpg output.png`。替换为自己的路径，输出文件必须尚不存在。
- **V1 网页**：执行 `python app.py`。支持手动切换 22 种策略、对比五种基础方法、查看灰度直方图和预测增益。优先加载 `full/`，缺少正式路由器时使用 `quick/`。手动切换不受保护阈值限制。

<details>
<summary>Windows 下运行原版 V1</summary>

使用 Python 3.11 和 PowerShell。原 Windows 依赖与 Linux 实验环境不同，以下入口启动 V1。V2 的实测环境见上文。

```powershell
python -m venv .venv
.venv\Scripts\python.exe -m pip install -r requirements.txt
.venv\Scripts\python.exe app.py
```

环境装好后也可双击 `start.bat`。准备数据后，`quick_train.bat` 和 `full_train.bat` 分别用于快速训练和完整训练。

</details>

## V2 方法

V1 从亮度、对比度、暗部比例、亮部比例、熵、拉普拉斯方差、平均梯度和 RGB 三通道均值提取 10 个特征。Extra Trees 用折外预测学习 22 种策略相对 Gamma 0.5 的 SSIM 差值。V1 在留出暗图中有 35 张未选 U-Net，其中 6 张得分更高，29 张更低。V2 改为直接估计切换策略相对于 U-Net 能获得多少收益。

| 决策步骤 | V2 实现 |
|---|---|
| 保护原图 | 沿用 V1 的保护模型。预测最佳候选相对原图的收益不超过 0.1 时，直接返回原图。 |
| 估计收益 | 在 350 张训练暗图上，以各自折外 U-Net 为基准重新训练 Extra Trees。合并三折样本，使用 160 棵树、叶节点最少 10 个样本、随机种子 42。 |
| 选择策略 | 通过保护判断后，只有其他增强策略相对 U-Net 的预测 SSIM 增益超过 0.08 才切换，否则使用 U-Net。 |
| 八视图推理 | 同一网络分别处理原图、水平翻转、垂直翻转、双向翻转，以及转置后的这四种视图。输出恢复方向后逐像素平均，无需额外训练八个网络。 |

V2 复用 V1 的四份 U-Net 权重。对 1、4、8 个视图，验证暗图上的固定 U-Net 平均 SSIM 分别为 **0.75807、0.76115、0.76207**。结合 2 种折合并方式、3 种叶节点大小和 6 个切换门槛，共比较 [108 组配置](adaptive_v2/trials.csv)。

选择分数为验证暗图平均 SSIM 减去相对同视图固定网络的逐图差值标准误。最高均分方案为 0.76312，有 3 胜、29 平、3 负。按上述规则选中的配置为 0.76207，35 张验证暗图均使用 U-Net，35 张正常输入均保留原图。详见 [实现](adaptive_v2/retry.py)、[验证记录](adaptive_v2/validation_tta.csv) 和 [评测前锁定的文件哈希](adaptive_v2/locked.sha256)。

## 实验结果

### 数据与指标

[LOL-v1](https://huggingface.co/datasets/okita-souji/LOLv1) 共 500 对 600 × 400 图像。[splits.csv](splits.csv) 按正常曝光参考图的 SHA-256 分组，414 个不同参考图组互不跨正式集合。训练、验证、留出和官方测试分别有 264、35、100、15 组。

| 模式 | 训练 | 验证 | 复核或留出 | 官方测试 | 交叉验证 | 每个网络轮数 | 裁剪 |
|---|---:|---:|---|---:|---:|---:|---|
| quick | 80 | 16 | 100 review | 15 | 2 折 | 12 | 64 × 64 |
| full | 350 | 35 | 100 holdout | 15 | 3 折 | 50 | 128 × 128 |

正式结果均使用原分辨率。quick 的 review 用于开发复核，未使用 full 的 holdout。官方集在开发期已做过检查，两套测试集的 V1 成绩在改进前均已查看。V2 用验证集选型，以下为同一数据划分上的后续复核，尚需新数据独立验证。

PSNR 和 SSIM 越高越好，MAE（0–255）和单张耗时越低越好。计时包含自动选择开销，不含文件读写和界面显示。V1 与 V2 分次运行，耗时仅供参考。V1 的固定策略由验证暗图平均 SSIM 选出，恰好是单视图 U-Net，表中合并展示。Oracle 用真值逐图选择 V1 候选中 SSIM 最高的输出，仅用于估计上限。

### 官方测试集 · 15 张暗图

| 方法 | PSNR ↑ (dB) | SSIM ↑ | MAE ↓ | 毫秒/张 ↓ |
|---|---:|---:|---:|---:|
| 原图 | 7.7733 | 0.19140 | 99.7987 | 0.09 |
| Gamma 0.8 | 8.7478 | 0.30958 | 90.0203 | 0.39 |
| Gamma 0.5 | 12.3288 | 0.56047 | 61.2169 | 0.38 |
| CLAHE | 9.1323 | 0.35651 | 85.9941 | 4.26 |
| U-Net（V1 最佳固定策略） | 18.1311 | 0.74795 | 29.4435 | 5.98 |
| V1 自适应 | 17.9052 | 0.74107 | 30.1301 | 18.71 |
| 固定八视图 U-Net | 18.1604 | 0.75242 | 29.4024 | 75.64 |
| **V2 自适应** | 18.1604 | 0.75242 | 29.4024 | 144.27 |
| V1 Oracle（参考上限） | 19.4728 | 0.76537 | 23.9611 | — |

### 独立留出集 · 100 张暗图

| 方法 | PSNR ↑ (dB) | SSIM ↑ | MAE ↓ | 毫秒/张 ↓ |
|---|---:|---:|---:|---:|
| 原图 | 7.0202 | 0.14011 | 108.8684 | 0.05 |
| Gamma 0.8 | 7.8119 | 0.23927 | 100.2613 | 0.40 |
| Gamma 0.5 | 10.7545 | 0.47959 | 72.9684 | 0.38 |
| CLAHE | 8.1421 | 0.29927 | 96.3800 | 4.27 |
| U-Net（V1 最佳固定策略） | 17.8767 | 0.78033 | 30.5064 | 5.88 |
| V1 自适应 | 17.6746 | 0.76070 | 31.3437 | 18.00 |
| 固定八视图 U-Net | 17.9026 | 0.78417 | 30.4699 | 74.39 |
| **V2 自适应** | 17.9355 | 0.78512 | 30.2407 | 117.51 |
| V1 Oracle（参考上限） | 18.6651 | 0.78758 | 27.9675 | — |

[完整 V1 汇总](full/final_summary.csv) · [V1 逐图结果](full/details.csv) · [V2 汇总](adaptive_v2/summary.csv) · [V2 逐图结果](adaptive_v2/details.csv)

### 逐图比较与不确定性

下表为 V2 减去基线的 SSIM。按同一张图配对，有放回抽样 10,000 次，取均值的 2.5% 和 97.5% 分位数，种子为 42。区间仅反映图像抽样差异，未覆盖多次训练的随机波动。

| 数据集 | 基线 | 平均差值 | 95% Bootstrap 区间 | 胜 / 平 / 负 |
|---|---|---:|---|---:|
| 官方 | 单视图 U-Net | +0.00446 | [0.00367, 0.00531] | 15 / 0 / 0 |
| 官方 | V1 | +0.01134 | [0.00395, 0.02192] | 15 / 0 / 0 |
| 官方 | 八视图 U-Net | +0.00000 | [0.00000, 0.00000] | 0 / 15 / 0 |
| 留出 | 单视图 U-Net | +0.00479 | [0.00339, 0.00720] | 98 / 0 / 2 |
| 留出 | V1 | +0.02442 | [0.01640, 0.03303] | 93 / 1 / 6 |
| 留出 | 八视图 U-Net | +0.00095 | [0.00000, 0.00285] | 1 / 99 / 0 |

在留出集上，固定 U-Net 从单视图变为八视图，SSIM 提升 0.00384。V2 在八视图基础上又提升 0.00095，来自保留 `342.png` 原图。其余 99 张与固定八视图结果相同。**目前没有足够证据表明新增回归器能稳定超越同等推理配置的固定网络。**

[原版配对统计](full/statistics.csv) · [V2 配对统计](adaptive_v2/statistics.csv)

### 正常曝光保护与策略选择

| 输入 | V1 选择 | V2 选择 |
|---|---|---|
| 官方暗图 15 张 | U-Net 12，曝光曲线 3 | 八视图 U-Net 15 |
| 留出暗图 100 张 | U-Net 65，曝光曲线 34，原图 1 | 八视图 U-Net 99，原图 1 |
| 官方正常图 15 张 | 保留 15/15 | 保留 15/15 |
| 留出正常图 100 张 | 保留 100/100 | 保留 100/100 |

两版对正常输入的保护率均为 **100%**，SSIM 为 1，MAE 为 0，因像素完全一致，PSNR 为正无穷。直接使用单视图 U-Net 时，官方和留出正常图的 SSIM 分别为 0.67451、0.70727。正常输入取自 LOL 参考图，不能直接推断手机照片或逆光场景也有相同保护率。

[V1 选择分布](full/strategy_distribution.csv) · [V2 选择分布](adaptive_v2/choices.csv) · [保护阈值](full/thresholds.csv)

### V1 策略模型验证表现

在 35 张暗图和 35 张正常输入上，准确率与 Macro-F1 衡量是否选中最佳类别，平均 SSIM 衡量所选输出的实际质量。该验证集也用于选择保护阈值。

| 模型 | 准确率 | Macro-F1 | 平均 SSIM |
|---|---:|---:|---:|
| KNN | 85.71% | 0.42063 | 0.87655 |
| 决策树 | 81.43% | 0.34543 | 0.86897 |
| 随机森林 | 90.00% | 0.38066 | 0.87565 |
| Extra Trees 回归 | 87.14% | 0.47326 | 0.87661 |

| [验证集模型比较](full/classifiers.csv) | [Extra Trees 特征重要性](full/importance.csv) |
|---|---|
| ![四种策略模型验证指标](results_analysis/10_models.png) | ![V1 特征重要性排序](results_analysis/11_features.png) |

### U-Net 训练

正式实验采用 Adam，初始学习率 0.001，批量 8，损失为 L1 + 0.2 × (1 − SSIM)。ReduceLROnPlateau 的 patience 为 5，衰减系数为 0.5。训练使用随机裁剪，验证使用中心裁剪。按组划分三折，每折从非折外样本中再划出内部验证组。最终模型使用全部 350 对训练图和 35 对验证图，加载验证损失最低的权重。

| 网络 | 训练 / 验证 / 折外 | 最佳轮次 | 最低验证损失 | 第 50 轮验证损失 |
|---|---:|---:|---:|---:|
| Fold 0 | 209 / 22 / 119 | 24 | 0.23843 | 0.23918 |
| Fold 1 | 212 / 22 / 116 | 48 | 0.16126 | 0.16617 |
| Fold 2 | 209 / 26 / 115 | 49 | 0.15642 | 0.16115 |
| 最终 U-Net | 350 / 35 / — | 39 | 0.17784 | 0.17991 |

V1 完整流程用时 10 分 08 秒，含四个网络训练、折外评分、策略学习、评价及绘图，不含部署和 V2 搜索。详见 [逐轮损失](full/loss.csv)、[资源记录](logs/resources.csv) 和 [V1 技术总结](experiment_summary.md)。

![最终 U-Net 训练与验证损失曲线](results_analysis/04_final_loss.png)

[三折曲线](results_analysis/05_fold_loss.png) · [V1 官方图表](results_analysis/test/) · [V1 留出图表](results_analysis/holdout/) · [V2 数据与图表](adaptive_v2/)

## 训练与复核

**仅运行应用可跳过本节。** 训练与复核需要数据集。请遵守数据集条款。建议在单独的仓库副本中复现，避免覆盖已发布的 CSV、权重和图表。重训前关闭网页服务，不要并行启动两个训练进程。

### 使用现成权重复核

在已激活的 Linux 环境中执行。SHA-256 校验需要保持文件原始字节和换行符。下面的 V2 评价和绘图命令会重新写入对应结果文件。

```bash
python prepare.py
sha256sum -c adaptive_v2/locked.sha256
python check.py
python adaptive_v2/app_v2.py --check
python adaptive_v2/retry.py evaluate
python adaptive_v2/plot_v2.py
```

`check.py` 检查 V1 划分、推理、图像尺寸和 Gradio 接口。V2 的 `--check` 验证单图和批量接口，`evaluate` 比较 V2 与固定八视图网络，并从 `full/details.csv` 读取 V1 对照数据。

### 从头训练 V1，再复现 V2

在独立副本中先执行 `python prepare.py`。仓库自带 `full/`，`run_server.sh` 检测到已有结果时会退出。新克隆的仓库可直接使用以下入口。

```bash
python preflight.py
python -u train.py --epochs 50
python check.py
python analyze_results.py
python adaptive_v2/retry.py cache
python adaptive_v2/retry.py fit
python adaptive_v2/retry.py evaluate
python adaptive_v2/plot_v2.py
python adaptive_v2/app_v2.py --check
```

- `preflight.py` 检查数据、CUDA、梯度、模型存取和指标。正式训练先写 `full.partial/`，全部成功后将旧 `full/` 移入 `runs/`。已有未完成的 `.partial` 目录时，先保存现场。V1 训练已包含策略学习和评价，无需单独运行 `upgrade.py`。
- V2 的 `cache` 重新计算训练集折外及验证集的多视图分数，`fit` 训练路由器并更新哈希。复用仓库内 V1 权重时也可以从 `cache` 开始。保持每次运行的权重、划分和 CSV 配套。
- 快速试验可运行 `python train.py --quick`。它只更新快速版结果；若正式模型仍在，V1 界面和检查程序仍优先加载正式模型。
- [分析脚本](analyze_results.py) 会在本地生成含数据集像素的样本图和成功、失败案例。仓库公开的图表仅含统计结果。
