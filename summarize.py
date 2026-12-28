from pathlib import Path
from datetime import datetime
import pandas as pd
import numpy as np
def read(key):return pd.read_csv('full/'+key+'.csv')
s,d,l,c,i,t,b=map(read,'final_summary details loss classifiers importance thresholds statistics'.split())
def table(a):
    return '| '+' | '.join(a.columns)+' |\n|'+'---|'*len(a.columns)+'\n'+'\n'.join('| '+' | '.join(f'{v:.5f}' if isinstance(v,float) else str(v) for v in row)+' |' for row in a.values.tolist())+'\n'
z=pd.read_csv('logs/resources.csv')
times=[datetime.fromisoformat(x.split()[1]) for x in Path('logs/status.log').read_text().splitlines() if x.startswith(('start ','end '))]
print('''# 基于机器学习的低光照照片自适应增强方法研究与实现
## 环境与运行记录

Ubuntu 22.04.5，AMD EPYC 7542（32 核 64 线程），125 GiB RAM，GPU 0 为 NVIDIA RTX A6000（49140 MiB），驱动 550.163.01，PyTorch 2.5.1+cu124，Python 3.11.18，独立 Conda 环境 adaptivephoto。依赖清单见 requirements_server.txt。
''')
print(f'正式流程从 {times[0]} 至 {times[1]}，耗时 {(times[1]-times[0]).total_seconds():.0f} 秒，含折外评分、策略学习、评价和绘图，不含环境准备、预检及后续复核。每约 5 秒采样，整卡显存最高 {z.gpu_mib.max()} MiB，整卡利用率平均 {z.gpu_pct.mean():.1f}%，最高 {z.gpu_pct.max()}%，含桌面等其他进程。训练进程峰值采样 RSS {z.rss_kib.max()/1048576:.2f} GiB，ps 累计 CPU 使用率读数最高 {z.cpu_pct.max()}%。')
print('''
## 数据与训练

[LOL-v1](https://huggingface.co/datasets/okita-souji/LOLv1) 共 500 对 600×400 图片。按 splits.csv 分为训练 350、验证 35、独立留出 100 和官方 15 对，依次含 264、35、100、15 个参考图哈希组。66 个重复组均留在训练集。参考图 SHA-256 全部一致，未发现同一解码像素内容跨集合。无法据此排除不同拍摄或不同编码的相似场景。官方集曾用于仓库开发检查，应优先看独立留出集。

随机种子 42。GroupKFold 三折，每折按参考图组再划分内部验证，训练/内部验证/折外分别为 209/22/119、212/22/116、209/26/115。最终网络使用 350/35。四个轻量 U-Net 分别训练 50 轮，随机裁剪 128×128，验证中心裁剪，批量 8，Adam 初始学习率 0.001，ReduceLROnPlateau（patience 5，衰减系数 0.5），L1 + 0.2 × (1 − SSIM)，保留最低验证损失权重。评价与界面共用原分辨率推理，U-Net 分块加边缘上下文。

|模型|首轮训练|末轮训练|首轮验证|最佳轮|最低验证|末轮验证|
|---|---|---|---|---|---|---|''')
for key,a in l.groupby('model'):
    print(f'|{key}|{a.train.iloc[0]:.5f}|{a.train.iloc[-1]:.5f}|{a.validation.iloc[0]:.5f}|{a.loc[a.validation.idxmin(),"epoch"]}|{a.validation.min():.5f}|{a.validation.iloc[-1]:.5f}|')
print('''
## 策略模型

700 条训练折外记录来自暗图和正常输入。10 项输入特征预测 22 种策略相对 Gamma 0.5 的 SSIM 差。Extra Trees 采用 160 棵树，叶节点至少 2 个样本。KNN、决策树、随机森林直接预测最高 SSIM 类别。下表为 70 条验证输入，accuracy 与 macro_f1 衡量命中最佳类别，ssim 衡量实际选中结果。验证集同时用于选阈值，不能当作独立泛化成绩。
''')
print(table(c))
print('按验证集暗图平均 SSIM 选出的固定策略为',d[d.method=='fixed'].strategy.iloc[0],'。按混合验证 SSIM 最大且同分优先较大阈值选取',t.sort_values(['ssim','threshold']).iloc[-1].threshold,'。')
print('\n按不纯度下降计算的重要性如下。颜色通道与亮度可能相关，重要性不代表因果贡献。\n')
print(table(i.sort_values('importance',ascending=False)))
print('低光照评价中 PSNR 单位为 dB，MAE 为 0–255，ms 为单张耗时，自动方法含特征与决策。oracle 用真值逐图选择 SSIM 最高的候选，仅作 SSIM 上限，无部署耗时。正常输入完全一致时 PSNR 为正无穷，单独报告原图保留率。')
for split,title in [('test','官方测试 15 对'),('holdout','独立留出 100 对')]:
    print('\n##',title,'\n')
    a=s[(s.split==split)&(s.kind=='low')].set_index('method')[['psnr','ssim','mae','ms']]
    print(table(a.reset_index()).replace('nan','—'))
    for k in ['中度 Gamma','fixed','U-Net']:
        r=a.loc['adaptive']-a.loc[k]
        print(f'- 自适应减 {k}，PSNR {r.psnr:+.4f} dB，SSIM {r.ssim:+.5f}，MAE {r.mae:+.4f}，时间 {r.ms:+.3f} ms。')
    auto=d[(d.split==split)&(d.method=='adaptive')]
    normal=auto[auto.kind=='normal']
    low=auto[auto.kind=='low']
    print(f'\n正常输入保留原图 {(normal.strategy=="原图").sum()}/{len(normal)}（{(normal.strategy=="原图").mean():.1%}），平均 MAE {normal.mae.mean():.5f}。低光照选择 U-Net {(low.strategy=="U-Net").sum()} 次。低光照选择分布如下。\n')
    print(table(low.strategy.value_counts().rename_axis('策略').reset_index(name='次数')))
    q=pd.read_csv('results_analysis/'+split+'/paired.csv').set_index('file')
    for name,f in [('最大增益',q.delta.idxmax()),('最小增益',q.delta.idxmin())]:
        r=q.loc[f]
        print(f'- {name}样本 {f}，选择 {low.set_index("file").loc[f,"strategy"]}，SSIM {r.adaptive:.5f}，固定 {r.fixed:.5f}，差值 {r.delta:+.5f}。')
    print('\n配对 SSIM 差值，种子 42，逐图有放回抽样 10000 次，取均值的 2.5% 与 97.5% 分位。\n')
    print(table(b[b.split==split]))
