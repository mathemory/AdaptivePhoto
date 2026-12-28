"""Native-size comparisons. Reference pixels are never passed to the router."""
import time, shutil
import pandas as pd
from core import ROOT,NAMES,cv,np
from adaptive import predict,apply,OPTIONS

def evaluate(mode,out,net,manifest,bundle,fixed):
    from train import read,ssim
    rows=[]
    for split in ['test','review' if mode=='quick' else 'holdout']:
        files = manifest.loc[manifest[mode]==split,'file']
        assert len(files)==(15 if split=='test' else 100)
        for j,name in enumerate(files):
            if j%10==0:
                print(split,j,flush=True)
            low,y = [read('test' if split=='test' else 'train',s,name,None) for s in ('low','high')]
            for kind,x in [('low',low),('normal',y)]:
                def metrics(z,ms,k):
                    diff = cv.absdiff(z,y).astype(np.float32)
                    mse = np.mean(diff**2)
                    return dict(strategy=OPTIONS[k],ssim=ssim(z,y),ms=ms,
                                mae=diff.mean(),psnr=10*np.log10(65025/mse) if mse else np.inf)
                z,k,s,f,ms = predict(x,bundle,net)
                adaptive = metrics(z,ms,k)
                if split=='test' and kind=='low':
                    cv.imwrite(str(out/name),cv.cvtColor(np.hstack([x,z,y]),cv.COLOR_RGB2BGR))
                results={}
                # For normal inputs the identity already achieves SSIM 1.
                indices = range(len(OPTIONS)) if kind=="low" else sorted(set(range(5))|{fixed})
                for i in indices:
                    start=time.perf_counter()
                    img=apply(x,i,net)
                    results[i]=metrics(img,1000*(time.perf_counter()-start),i)
                methods = {key:results[i] for i,key in enumerate(NAMES)}
                methods.update(fixed=results[fixed],adaptive=adaptive,
                               oracle=dict(max(results.values(),key=lambda r:r['ssim']),ms=np.nan))
                for method,r in methods.items():
                    rows.append(dict(split=split,file=name,kind=kind,method=method,**r))
    df=pd.DataFrame(rows)
    def save(d,n):
        d.to_csv(out/(n+'.csv'),encoding='utf-8-sig',index=False)
    save(df,'details')
    summary=df.groupby(['split','kind','method'],sort=False)[['ssim','psnr','mae','ms']].mean().reset_index()
    save(summary,'final_summary')
    auto=df[df.method=='adaptive']
    save(auto.groupby(['split','kind','strategy']).size().reset_index(name='count'),'strategy_distribution')
    stats=[]
    for split,g in df[df.kind=='low'].groupby('split'):
        p=g.pivot(index='file',columns='method',values='ssim')
        for other in ['fixed',NAMES[2]]:
            d=(p.adaptive-p[other]).values
            lo,hi=np.quantile(np.random.default_rng(42).choice(d,(10000,len(d))).mean(1),[.025,.975])
            stats.append(dict(split=split,baseline=other,mean=d.mean(),lower=lo,upper=hi,
                              wins=sum(d>0),ties=sum(d==0),losses=sum(d<0)))
    save(pd.DataFrame(stats),'statistics')
    from plots import plot
    plot(out,summary)
    print(summary[summary.kind=='low'].to_string(index=False))
    dest=ROOT/mode
    if dest.exists():
        archive=ROOT/'runs'/f'{mode}-{time.time_ns()}'
        archive.parent.mkdir(exist_ok=True)
        dest.rename(archive)
    out.rename(dest)
    print('Saved',dest)
