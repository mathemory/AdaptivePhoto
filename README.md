# 微光 · 自适应照片增强

Windows 本机项目。双击 start.bat，等本地浏览器打开。点击示例或上传照片，选择自动推荐，点击增强照片。右侧可下载 PNG。勾选对比后会额外执行所有方法，手机大图在 CPU 上处理较慢。保持命令窗口打开，结束时按 Ctrl+C。默认仅监听 127.0.0.1，Gradio 会在本机临时目录缓存图片。

## 复现实验

- quick_train.bat 用 80 对训练、16 对验证、15 对独立测试。192 × 128 缩放、64 像素裁剪、2 折、每个网络 12 轮。适合验证程序，模型只用于演示。
- full_train.bat 用 435 对训练、50 对验证、15 对独立测试。原尺寸评价、128 像素裁剪、3 折、每个网络 50 轮。CPU 耗时较长，训练时保持电脑唤醒。正式实验使用这组结果。
- 两种模式分别写入 quick 和 full，同模式重复训练会覆盖结果，重训前备份相应目录并关闭系统。训练完成后重启界面，优先加载 full。仅加载自己生成的可信模型。
- 数据来自 https://huggingface.co/datasets/okita-souji/LOLv1 ，目录 data/train 和 data/test 各有 low、high，按文件名配对。遵守原数据集使用条款。迁移到其他电脑时重新创建虚拟环境，无需复制 .venv。

```powershell
python -m venv .venv
.venv\Scripts\python -m pip install -r requirements.txt
.venv\Scripts\python prepare.py
.venv\Scripts\python train.py --quick
.venv\Scripts\python app.py
```

## 方法与结果

core.py 定义两级轻量残差 U-Net、十个图像特征与五种策略。train.py 用 Adam、L1 和随机配对裁剪训练。每折内部单独保留验证子集，用中心裁剪 MAE 选取权重。在折外图片上按 RGB SSIM 最大值产生分类标签，平局优先索引较小的方法。正常曝光参考图也作为输入，目标为其本身。相同场景不会跨训练、验证和测试分组。

- loss.csv 记录每个网络按轮次计算的训练与验证损失。
- oof.csv、validation.csv 和 test_labels.csv 记录特征、五个分数、最佳策略编号。0 原图，1 Gamma 0.8，2 Gamma 0.5，3 CLAHE，4 U-Net。
- classifiers.csv 记录验证集分类准确率、宏平均精确率、召回率、F1 和所选照片的平均 SSIM。优先按 SSIM，再按宏 F1 选 KNN、决策树或随机森林。importance.csv 是随机森林的特征重要性，即使最终选用其他分类器也会输出。
- summary.csv 是测试汇总，details.csv 是逐图结果。low 和 normal 分开看，normal 原图 PSNR 无穷大属于完全相同。MAE 按 0–255 计算，ms 是单次耗时，含自适应策略选择，不含文件读写。候选上限使用真值逐图选最大 SSIM，仅供参考。PNG 从左到右为输入、自适应输出、正常曝光参考。
- 训练与选择基于 LOL 成对数据。样本量小，正常图与暗图差别明显，分类器可能只使用少数几种策略。请结合固定方法和失败案例判断收益。手机照片需另行实测，程序不覆盖原始照片。
