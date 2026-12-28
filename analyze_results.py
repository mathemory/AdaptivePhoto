"""Run in the project root after full training and check.py."""
from core import *
from adaptive import OPTIONS,apply,predict
from train import read,ssim
import joblib,pandas as pd,matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import seaborn as sns
from PIL import Image
from skimage.metrics import structural_similarity
from sklearn.model_selection import GroupKFold
F=ROOT/'full'
R=ROOT/'results_analysis'
R.mkdir(exist_ok=True)
def csv(key): return pd.read_csv(F/(key+'.csv'))
m=pd.read_csv(ROOT/'splits.csv')
data=pd.read_csv(ROOT/'logs/dataset.csv')
loss,det,summary,stats,dist,cl,imp,val,oof,th=map(csv,'loss details final_summary statistics strategy_distribution classifiers importance validation oof thresholds'.split())
assert len(det)==1840 and len(summary)==32 and not det.duplicated(['split','file','kind','method']).any()
assert set(det.method)==set(NAMES+['fixed','adaptive','oracle'])
assert det.ms.isna().equals(det.method=='oracle')
assert np.isposinf(det.psnr).equals((det.kind=='normal')&(det.mae==0))
assert np.isfinite(det[['mae','ssim']]).all().all() and det.ssim.between(-1,1.00001).all()
assert np.isfinite(det[det.mae>0].psnr).all() and np.isfinite(det.ms.dropna()).all()
for r in summary.itertuples():
    sub=det[(det.split==r.split)&(det.kind==r.kind)&(det.method==r.method)]
    assert set(sub.file)==set(m[m.full==r.split].file)
    for key in ['mae','ssim','psnr','ms']:
        assert np.isclose(sub[key].mean(),getattr(r,key),equal_nan=True),(r,key)
for d,n in [(oof,700),(val,70)]:
    assert len(d)==n and np.isfinite(d[KEYS+OPTIONS]).all().all()
g=m[m.full=='train']
for i,(_,held) in enumerate(GroupKFold(3,shuffle=True,random_state=42).split(g,groups=g.group)):
    assert set(oof[oof.fold==f'fold{i}'].file)==set(g.iloc[held].file)
net=UNet().to(DEVICE).eval()
assert len(loss)==200 and np.isfinite(loss[['train','validation']]).all().all()
for tag in ['fold0','fold1','fold2','unet']:
    assert list(loss[loss.model==tag].epoch)==list(range(1,51))
    net.load_state_dict(torch.load(F/(tag+'.pt'),weights_only=True,map_location=DEVICE))
    assert all(torch.isfinite(p).all() for p in net.parameters())
for tag in ['loss','test','holdout']: Image.open(F/(tag+'.png')).verify()
bundle=joblib.load(F/'router.joblib')
fixed=val[val.kind=='low'][OPTIONS].mean().idxmax()
assert set(det[det.method=='fixed'].strategy)=={fixed}
assert bundle['threshold']==th.sort_values(['ssim','threshold']).iloc[-1].threshold
sns.set_theme(style='whitegrid',font='DejaVu Sans',font_scale=.95)
plt.rcParams.update({'pdf.fonttype':42,'axes.spines.top':False,'axes.spines.right':False,'grid.alpha':.3})
blue,teal,orange='#355E88','#008579','#C15B34'
labels=['Original','Gamma 0.8','Gamma 0.5','CLAHE','U-Net','Best fixed','Adaptive','Oracle']
def label(k):
    return labels[k] if k<5 else OPTIONS[k].replace('γ ','Gamma ').replace('增益 ','gain ').replace('降噪','denoise')
def new(size=(8,4.5),n=1):
    return plt.subplots(1,n,figsize=size,layout='constrained')[1]
def save(name,folder=R):
    fig=plt.gcf()
    for ext in ['png','pdf']: fig.savefig(folder/(name+'.'+ext),dpi=320,facecolor='white',bbox_inches='tight')
    plt.close(fig)
def bars(names,v,title,unit,highlight=None):
    ax=new((8, max(3,1.1+.44*len(names))))
    b=ax.barh(names,v,color=[teal if name==highlight else blue for name in names])
    ax.bar_label(b,fmt='%.4f',padding=4,fontsize=9)
    ax.set(title=title,xlabel=unit,xlim=(0,max(v)*1.25))
    ax.invert_yaxis()
    ax.grid(axis='y',visible=False)
def show(ax,img,title):
    ax.imshow(img,interpolation='none'); ax.set_title(title,fontsize=10);ax.axis('off')
def pair(split,f):
    return [read('test' if split=='test' else 'train',side,f,None) for side in ['low','high']]
train=data[data.split=='train']
fig,axes=plt.subplots(2,3,figsize=(10,5),layout='constrained')
for col,f in enumerate(train[train.side=='low'].sort_values('brightness').iloc[[35,175,315]].file):
    for ax,im,s in zip(axes[:,col],pair('train',f),['Low','Reference']): show(ax,im,f'{s}  /  {f}')
save('01_samples')
for typ in [2,3]:
    ax=new()
    for s,c in [('low',blue),('high',orange)]:
        a=train[train.side==s]
        if typ==2: ax.hist(a.brightness,bins=np.arange(0,261,5),alpha=.75,label=s,color=c)
        else:
            hist=sum(np.bincount(cv.cvtColor(read('train',s,f,None),cv.COLOR_RGB2GRAY).ravel(),minlength=256) for f in a.file)
            ax.plot(hist/hist.sum(),label=s,color=c)
    ax.set(title='Training pairs (n = 350)',xlabel='Mean gray level' if typ==2 else 'Gray level',ylabel='Images' if typ==2 else 'Fraction of pixels')
    ax.legend();save('02_brightness' if typ==2 else '03_histogram')
for tags,key in [(['unet'],'04_final_loss'),(['fold0','fold1','fold2'],'05_fold_loss')]:
    for ax,tag in zip(np.atleast_1d(new((6 if len(tags)==1 else 13,4),len(tags))),tags):
        a=loss[loss.model==tag]
        for k,c in [('train',blue),('validation',orange)]: ax.plot(a.epoch,a[k],label=k,color=c)
        ax.axvline(a.loc[a.validation.idxmin(),'epoch'],ls=':',color=teal,label='best validation')
        ax.set(title=tag,xlabel='Epoch',ylabel='Loss');ax.legend(fontsize=8)
    save(key)
axes=new((13,4),3)
for ax,k in zip(axes,['accuracy','macro_f1','ssim']):
    ax.bar(['ET','KNN','DT','RF'],cl[k],color=[teal,blue,blue,blue]);ax.set(title='Validation / '+k,ylabel='Mean score')
save('10_models')
names=['Brightness','Contrast','Dark fraction','Bright fraction','Entropy','Laplacian variance','Mean gradient','Red','Green','Blue']
importance=imp.sort_values('importance',ascending=False)
bars([names[KEYS.index(k)] for k in importance.feature],importance.importance,'Extra Trees','Impurity-based importance')
save('11_features')
for split,title in [('test','Official test (15 pairs)'),('holdout','Independent holdout (100 pairs)')]:
    out=R/split;out.mkdir(exist_ok=True)
    a=summary[(summary.split==split)&(summary.kind=='low')].set_index('method').loc[NAMES+['fixed','adaptive','oracle']]
    a.to_csv(out/'low.csv')
    for i,(k,u) in enumerate(zip(['psnr','ssim','mae','ms'],['PSNR (dB)','SSIM','MAE (0–255)','Time per image (ms)']),6):
        v=a[k].dropna()
        bars(labels[:len(v)],v,title,u,'Adaptive');save(f'{i:02}_{k}',out)
    b=det[(det.split==split)&(det.method=='adaptive')]
    auto=b[b.kind=='low'].set_index('file')
    counts=auto.strategy.value_counts()
    bars([label(OPTIONS.index(k)) for k in counts.index],counts,title+' / Adaptive choices','Images')
    save('12_choices',out)
    p=det[(det.split==split)&(det.kind=='low')].pivot(index='file',columns='method',values='ssim')
    diff=p.adaptive-p.fixed
    bright=data[(data.split==split)&(data.side=='low')].set_index('file').brightness
    q=p[['adaptive','fixed','U-Net']].copy()
    q['brightness']=bright
    q['delta']=diff
    q.sort_values('delta').to_csv(out/'paired.csv')
    ax=new()
    for k,c in zip(['adaptive','fixed','U-Net'],[teal,blue,orange]):
        ax.scatter(q.brightness,q[k],s=22,alpha=.75,label=k,color=c)
    ax.legend();ax.set(title=title,xlabel='Input mean gray level',ylabel='SSIM');save('13_brightness_scores',out)
    ax=new((5,5));ax.scatter(p.fixed,p.adaptive,color=teal)
    ax.plot([0,1],[0,1],ls='--',color=blue);ax.set(title=title,xlabel='Best fixed SSIM',ylabel='Adaptive SSIM',aspect='equal')
    save('14_paired',out)
    normal=b[b.kind=='normal']
    protected=(normal.strategy==NAMES[0]).sum()
    bars(['Unchanged','Modified'],[protected,len(normal)-protected],title+' / Normal inputs','Images','Unchanged')
    save('15_protection',out)
    for f,r in b.set_index(['file','kind']).iterrows():
        x,y=pair(split,f[0])
        z,k,*_=predict(x if f[1]=='low' else y,bundle,net)
        assert OPTIONS[k]==r.strategy and z.shape==y.shape
        assert abs(structural_similarity(z,y,data_range=255,channel_axis=2)-r.ssim)<1e-4
        assert np.isclose(np.abs(z.astype(float)-y).mean(),r.mae)
    for f,key in [(diff.idxmax(),'16_best'),(diff.idxmin(),'17_worst')]:
        x,y=pair(split,f)
        fig,axes=plt.subplots(2,4,figsize=(13,5.3),layout='constrained')
        fig.suptitle(f'{title}  /  {f}  /  Adaptive − fixed SSIM: {diff[f]:+.4f}')
        for ax,i,name in zip(axes.flat,[0,1,2,3,4,OPTIONS.index(fixed),OPTIONS.index(auto.loc[f,'strategy']),None],labels[:6]+['Proposed adaptive','Ground truth']):
            z=y if i is None else apply(x,i,net)
            show(ax,z,name if i is None else f'{name}  ·  {ssim(z,y):.4f}')
        save(key,out)
    ax=new((7,3))
    for j,row in enumerate(stats[stats.split==split].itertuples()):
        delta=(p.adaptive-p[row.baseline]).values
        lo,hi=np.quantile(np.random.default_rng(42).choice(delta,(10000,len(delta))).mean(1),[.025,.975])
        assert np.allclose([lo,hi,delta.mean()],[row.lower,row.upper,row.mean])
        assert (sum(delta>0),sum(delta==0),sum(delta<0))==(row.wins,row.ties,row.losses)
        ax.errorbar(row.mean,j,xerr=[[row.mean-lo],[hi-row.mean]],fmt='o',capsize=6,color=teal)
    ax.axvline(0,color=blue,ls='--');ax.set(yticks=[0,1],yticklabels=['vs fixed','vs Gamma 0.5'],ylim=(-.6,1.6),title=title,xlabel='Mean paired SSIM gain (95% bootstrap CI)')
    save('18_bootstrap',out)
    print(split,counts.to_dict(),protected,'best/worst',diff.idxmax(),diff.max(),diff.idxmin(),diff.min())
print('PASS')
