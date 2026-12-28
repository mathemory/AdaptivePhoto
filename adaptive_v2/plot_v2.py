from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import pandas as pd
d=Path(__file__).resolve().parent
a=pd.read_csv(d/'details.csv').query("kind=='low'")
fig,axes=plt.subplots(2,2,figsize=(11,7),layout='constrained')
for j,(s,name) in enumerate([('test','Official (15)'),('holdout','Holdout (100)')]):
    p=a[a.split==s].pivot(index='file',columns='method',values='ssim')
    ax=axes[0,j]
    vals=p[['adaptive','U-Net','fixed_tta','adaptive_v2']].mean()
    bar=ax.barh(['V1','U-Net','U-Net TTA','V2'],vals,color=['#64748b','#375c90','#5185b5','#008579'])
    ax.bar_label(bar,fmt='%.5f',padding=4)
    ax.set(title=name,xlim=(0,1),xlabel='Mean SSIM')
    ax=axes[1,j]
    for k,c in [('adaptive','#64748b'),('U-Net','#375c90'),('fixed_tta','#008579')]:
        ax.plot(sorted(p.adaptive_v2-p[k]),'.-',label='vs '+k,color=c,markersize=3)
    ax.axhline(0,color='black',lw=.6)
    ax.set(xlabel='Image rank within each comparison',ylabel='V2 paired SSIM gain')
    ax.legend()
for ext in ['png','pdf']:fig.savefig(d/('comparison.'+ext),dpi=320)
