from pathlib import Path
import sys,time,hashlib,joblib
D=Path(__file__).resolve().parent
sys.path.insert(0,str(D.parent))
from core import *
from train import read,ssim
from adaptive import apply,OPTIONS,choose
import pandas as pd
from sklearn.ensemble import ExtraTreesRegressor
F=ROOT/'full'
def load(tag):
    assert DEVICE=='cuda'
    net=UNet().to(DEVICE)
    net.load_state_dict(torch.load(F/(tag+'.pt'),weights_only=True,map_location=DEVICE))
    return net.eval()
def tta(x,net,n):
    ims=[]
    for i in range(n):
        a=(0,1) if i>=4 else (0,0)
        axes=[(),(1,),(0,),(0,1)][i%4]
        z=x.swapaxes(0,1) if i>=4 else x
        u=np.flip(apply(np.flip(z,axes),4,net),axes)
        ims.append(u.swapaxes(0,1) if i>=4 else u)
    return np.mean(ims,axis=0).round().astype('uint8')
def pair(f,split='train'):
    return [read(split,k,f,None) for k in ('low','high')]
def cache():
    for part in ['validation','oof']:
        d=pd.read_csv(F/(part+'.csv'))
        rows=[]
        for tag,a in d.groupby('fold'):
            net=load('unet' if tag=='val' else tag)
            for r in a[a.kind=='low'].itertuples():
                x,y=pair(r.file)
                row=[r.file,tag]
                for n in [1,4,8]:
                    z=tta(x,net,n)
                    row.extend([ssim(z,y),cv.PSNR(z,y),cv.absdiff(z,y).mean()])
                rows.append(row)
            print(tag,len(rows),flush=True)
        c=pd.DataFrame(rows,columns=['file','fold']+[k+str(n) for n in [1,4,8] for k in ['ssim','psnr','mae']])
        assert np.allclose(c.ssim1,d[d.kind=='low'].set_index('file').loc[c.file,'U-Net'],atol=1e-5)
        print(c.mean(numeric_only=True))
        c.to_csv(D/(part+'_tta.csv'),index=False)
if __name__=='__main__' and sys.argv[1]=='cache':cache()
def estimates(models,x):
    return np.median([model.predict(x) for model in models],axis=0)
def decide(protect,scores,margin):
    # Retain original exposure protection; require a margin over the neural branch.
    k=np.argmax(scores[:,1:],axis=1)+1
    k=np.where(scores[np.arange(len(k)),k]>margin,k,4)
    return np.where(protect,0,k)
def fit():
    a,v=[pd.read_csv(F/(part+'.csv')) for part in ['oof','validation']]
    train=a[a.kind=='low'].copy()
    val=v[v.kind=='low'].copy()
    router=joblib.load(F/'router.joblib')
    protect=np.array([choose(s,router['threshold'])==0 for s in router['model'].predict(v[KEYS].values)])
    assert protect[v.kind=='normal'].all()
    protect=protect[v.kind=='low']
    rows=[];best=None
    for n in [1,4,8]:
        for part,df in [('oof',train),('validation',val)]:
            cache=pd.read_csv(D/(part+'_tta.csv')).set_index('file')
            df['U-Net']=cache.loc[df.file,'ssim'+str(n)].values
        y=val[OPTIONS].values
        for mode in ['pooled','median']:
            for leaf in [2,5,10]:
                models=[]
                for _,group in (train.groupby('fold') if mode=='median' else [('all',train)]):
                    r=ExtraTreesRegressor(n_estimators=160,min_samples_leaf=leaf,random_state=42,n_jobs=2)
                    models.append(r.fit(group[KEYS].values,group[OPTIONS].values-group[['U-Net']].values))
                pred=estimates(models,val[KEYS].values)
                for margin in [0,.01,.02,.03,.05,.08]:
                    k=decide(protect,pred,margin)
                    diff=y[np.arange(len(y)),k]-y[:,4]
                    val_score=y[np.arange(len(y)),k].mean()
                    rows.append(dict(views=n,grouping=mode,leaf=leaf,margin=margin,ssim=val_score,fixed=y[:,4].mean(),wins=sum(diff>0),losses=sum(diff<0),protected=35))
                    # Penalize unstable gains; ties prefer less complexity.
                    key=(val_score-diff.std(ddof=1)/np.sqrt(len(diff)),-sum(diff<0),-n,mode=='pooled',leaf,margin)
                    if best is None or key>best[0]:
                        best=(key,dict(config=rows[-1],models=models,protection=router,options=OPTIONS))
    frame=pd.DataFrame(rows)
    frame.to_csv(D/'trials.csv',index=False)
    print(frame.groupby(['views','grouping']).ssim.max(),best[1]['config'])
    joblib.dump(best[1],D/'router.joblib',compress=3)
    with (D/'locked.sha256').open('w') as out:
        for p in [D/'router.joblib',D/'trials.csv',F/'unet.pt',ROOT/'splits.csv']:
            print(hashlib.sha256(p.read_bytes()).hexdigest(),p.relative_to(ROOT),file=out)
if __name__=='__main__' and sys.argv[1]=='fit':fit()
def predict_v2(x,bundle,net,branch=None):
    f=features(x)[None]
    c=bundle['config']
    if branch is None:
        protect=bundle['protection']
        keep=choose(protect['model'].predict(f)[0],protect['threshold'])==0
        if keep:branch=0
        else:
            branch=int(decide([False],estimates(bundle['models'],f),c['margin'])[0])
    return (tta(x,net,c['views']) if branch==4 else apply(x,branch,net)),branch
def evaluate():
    for line in (D/'locked.sha256').read_text().splitlines():
        h,p=line.split()
        assert hashlib.sha256((ROOT/p).read_bytes()).hexdigest()==h
    net=load('unet')
    model=joblib.load(D/'router.joblib')
    old=pd.read_csv(F/'details.csv')
    m=pd.read_csv(ROOT/'splits.csv')
    rows=[]
    for split in ['test','holdout']:
        for f in m[m.full==split].file:
            x,y=pair(f,'test' if split=='test' else 'train')
            assert hashlib.sha256((ROOT/'data'/('test' if split=='test' else 'train')/'high'/f).read_bytes()).hexdigest()==m[m.file==f].group.iloc[0]
            for kind,img in [('low',x),('normal',y)]:
                for name,branch in [('adaptive_v2',None),('fixed_tta',4)]:
                    if kind=='normal' and branch==4:continue
                    start=time.perf_counter()
                    z,k=predict_v2(img,model,net,branch)
                    ms=(time.perf_counter()-start)*1000
                    assert z.shape==y.shape
                    e=cv.absdiff(z,y).astype(float)
                    rows.append(dict(split=split,file=f,kind=kind,method=name,strategy=OPTIONS[k],ssim=ssim(z,y),psnr=10*np.log10(65025/(e**2).mean()) if e.any() else np.inf,mae=e.mean(),ms=ms))
        print(split,len(rows),flush=True)
    df=pd.concat([pd.DataFrame(rows),old[old.method.isin(['U-Net','adaptive'])]],ignore_index=True)
    assert len(df)==805 and np.isfinite(df[df.kind=='low'][['psnr','ssim','mae']]).all().all()
    df.to_csv(D/'details.csv',index=False)
    summary=df.groupby(['split','kind','method'])[['psnr','ssim','mae','ms']].mean()
    print(summary);summary.to_csv(D/'summary.csv')
    dist=df[df.method=='adaptive_v2'].groupby(['split','kind','strategy']).size()
    print(dist);dist.to_csv(D/'choices.csv')
    stats=[]
    for s,g in df[df.kind=='low'].groupby('split'):
        p=g.pivot(index='file',columns='method',values='ssim')
        assert len(p)==(15 if s=='test' else 100) and p.notna().all().all()
        for baseline in ['U-Net','adaptive','fixed_tta']:
            d=(p.adaptive_v2-p[baseline]).values
            lo,hi=np.quantile(np.random.default_rng(42).choice(d,(10000,len(d))).mean(1),[.025,.975])
            stats.append(dict(split=s,baseline=baseline,mean=d.mean(),lower=lo,upper=hi,wins=sum(d>0),ties=sum(d==0),losses=sum(d<0)))
    print(pd.DataFrame(stats));pd.DataFrame(stats).to_csv(D/'statistics.csv',index=False)
if __name__=='__main__' and sys.argv[1]=='evaluate':evaluate()
if __name__=='__main__' and sys.argv[1]=='image':
    from PIL import Image,ImageOps
    x=np.asarray(ImageOps.exif_transpose(Image.open(sys.argv[2])).convert('RGB'))
    z,k=predict_v2(x,joblib.load(D/'router.joblib'),load('unet'))
    with open(sys.argv[3],'xb') as out:Image.fromarray(z).save(out,format='PNG')
    print(OPTIONS[k])
