# 微光 · 自适应照片增强

根据十个图像特征预测 22 种候选策略的相对结构相似度（SSIM），按验证集选择的保护阈值决定是否增强。模型仅用于课程实验。手机照片与 LOL 的曝光和噪声分布可能不同。

## 本机使用

Windows 下双击 start.bat 打开本地页面，上传照片或选择示例。自动推荐会显示预测增益、原图和输出亮度、灰度直方图及处理时间。手动切换不受自动保护阈值限制。对比开关显示五种基础方法，主输出显示实际选择。批量处理按顺序输出 PNG 压缩包。页面仅监听 127.0.0.1，处理时使用本机临时目录。结束时按 Ctrl+C。

## 新环境

使用 Windows Python 3.11。仓库附带 quick 权重，直接启动不需要下载训练集。仅加载自己信任的模型文件。示例、复查和训练需要 LOL-v1 数据，prepare.py 从 https://huggingface.co/datasets/okita-souji/LOLv1 下载，请遵守数据集条款。

```powershell
python -m venv .venv
.venv\Scripts\python -m pip install -r requirements.txt
.venv\Scripts\python prepare.py
.venv\Scripts\python app.py
```

## 训练与复核

关掉正在运行的网页服务。在项目目录运行以下任意一个训练命令，已自动包含策略学习和评价。不要同时启动两次训练。

```powershell
.\quick_train.bat
.\full_train.bat
```

也可用 .venv\Scripts\python train.py --epochs 20 自定义正式版轮数。训练结束后运行 .venv\Scripts\python check.py 验证。训练时先写入对应的 .partial 文件夹，全部成功后把旧结果移到 runs 并替换。启动和检查优先加载 full/router.joblib，其次 quick/router.joblib。重训后重启页面。不要将不同版本的权重和 CSV 混用。

| 模式 | 训练 | 验证 | 复核或留出 | 官方测试 | 交叉验证 | 轮数 | 随机裁剪 |
|---|---:|---:|---:|---:|---:|---:|---:|
| quick | 80 | 16 | 100 review | 15 | 2 折 | 12 | 64 |
| full | 350 | 35 | 100 holdout | 15 | 3 折 | 50 | 128 |

splits.csv 固定文件及正常曝光参考图的 SHA-256 分组。500 对图片有 414 份不同参考图，重复参考图在活动子集中不得跨组。quick 的 review 属于开发复核，不能视作全新独立样本。full 的 holdout 来自之前未用于调参的照片，quick 完全排除这些组。官方测试数据曾用于开发期检查。所有评分均使用原图尺寸，不再用 192×128 的结果代替原图表现。

## 实验流程

1. 训练轻量 U-Net，采用 L1 + 0.2 × (1 − SSIM)、Adam、验证损失调度和最佳权重。每折内部按组划出验证子集。U-Net 标签使用折外预测。正常曝光参考图也作为输入检验过增强。
2. 候选含保留原图、两种基础 Gamma、CLAHE、U-Net 和曝光、降噪曲线。Extra Trees 回归器拟合相对 Gamma 0.5 的 SSIM 差值。界面展示相对原图的预测增益，无参考照片时不能计算真实 SSIM。KNN、决策树、随机森林是独立的分类对照。
3. 验证集上按暗图和正常图合并平均 SSIM 选保护阈值。固定策略 fixed 仅由验证集暗图选出。oracle 按真值逐图取最佳 SSIM，仅作候选上限。自适应推理共用 adaptive.predict，不读取目标图。
4. 以 final_summary.csv 为准，low 与 normal 分开分析。PSNR 为 dB，完全一致时为正无穷，正常图建议看 MAE、SSIM 和原图保留率。MAE 使用 0–255 尺度。ms 为单张处理时间，自动方法含特征与决策，不含文件读写或显示。

## 结果文件

- final_summary.csv、details.csv：全部方法汇总与逐张结果。
- statistics.csv：同图配对的 SSIM 差值、胜平负和 10,000 次 bootstrap 的 95% 区间。
- strategy_distribution.csv、thresholds.csv：选择频数和验证集保护阈值。
- oof.csv、validation.csv、classifiers.csv、importance.csv：折外分数、验证集指标及回归器特征重要性。
- loss.csv、loss.png、test.png、review.png 或 holdout.png：损失及 SSIM 图。数字命名的三联图依次显示输入、推荐结果和参考图，含数据集像素，仅在本机训练后生成。
- unet.pt、router.joblib：配套推理权重。
