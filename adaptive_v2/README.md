# AdaptivePhoto V2

从解压根目录使用原 Conda 环境或按 requirements_server.txt 安装依赖。服务器需要支持 CUDA。启动新版自动增强与批量界面运行 `python adaptive_v2/app_v2.py`，仅监听本机。单张命令为 `python adaptive_v2/retry.py image input.jpg output.png`，输出文件须不存在。原 app.py 保持 V1 行为。

## 实验方法

复用原 4 个 50 轮检查点和 22 种候选。用各折网络生成对应训练折外的单次、四次翻转和八次变换（四种翻转及转置后四种翻转）预测，各自还原方向后按像素平均。训练低光照 Extra Trees 回归器预测候选相对对应 U-Net 的 SSIM 增益。沿用原保护器及 0.1 阈值，先判断是否保留输入，否则只有预计增益超过门槛才替换 U-Net。

最初在单次推理上探索了均值、截断增益和胜率标签。正式验证网格见 trials.csv，共 3 种视图数 × 2 种折合并方式 × 3 种叶大小 × 6 个门槛。基于 35 对验证图，按平均 SSIM 减去相对对应固定网络差值的一个标准误选择，平局比较失败数、视图数和模型复杂度等。最高均分 0.763117，但有 3 胜 3 负。保守选择为 8 视图、合并训练、叶大小 10、门槛 0.08，验证 SSIM 0.762068，35 张正常输入均保持原图。测试前锁定的哈希见 locked.sha256。

## 复核

独立 100 张暗图 SSIM 从 V1 的 0.760697 升到 0.785116，原 U-Net 为 0.780327，同等八视图固定网络为 0.784167。官方 15 张依次为 0.741071、0.752416、0.747952、0.752416。正常输入保留 115/115，完全相同时 PSNR 为正无穷。详细分组见 summary.csv，旧方法指标来自原 details.csv，跨运行耗时仅供参考。统计为 10000 次逐图配对 Bootstrap，见 statistics.csv。

相对同等八视图固定网络仅在独立集 342.png 上保留原图获得提升，其他 114 张低光照输入均选择 U-Net。没有暗图切换到其他曝光曲线。无法证明新增回归器独立有效。主要收益来自八视图平均和减少原有误选，代价是推理更慢。两个测试集在 V1 已查看，本轮结果属于后续复核，不具有首次盲测的独立性。

## 复现

先在单独解压目录运行 python prepare.py 获取原数据。按顺序运行以下命令。cache、fit、evaluate 会重新生成该目录中的同名实验输出。仅推理无需数据集。

```bash
python adaptive_v2/retry.py cache
python adaptive_v2/retry.py fit
python adaptive_v2/retry.py evaluate
python adaptive_v2/plot_v2.py
python adaptive_v2/app_v2.py --check
```
