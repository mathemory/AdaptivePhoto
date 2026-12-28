import hashlib, tempfile, ast, importlib, runpy
from pathlib import Path
import train as t, pandas as pd
from core import *
from adaptive import OPTIONS,apply,predict
from PIL import Image
from skimage.metrics import structural_similarity,peak_signal_noise_ratio
from sklearn.ensemble import ExtraTreesRegressor
from plots import plot
for p in ROOT.glob('*.py'):
    ast.parse(p.read_text(encoding='utf8'))
for m in 'numpy pandas scipy sklearn skimage cv2 PIL joblib gradio gradio_client matplotlib seaborn upgrade evaluate'.split():
    importlib.import_module(m)
assert DEVICE=='cuda' and torch.cuda.is_available()
print(torch.__version__,torch.version.cuda,torch.cuda.get_device_name(),DEVICE)
assert (torch.ones(8,device=DEVICE)@torch.ones(8,device=DEVICE)).item()==8
d=pd.read_csv('splits.csv')
assert d.full.value_counts().to_dict()==dict(train=350,val=35,test=15,holdout=100)
assert d.file.is_unique and d.groupby('group').full.nunique().max()==1
rows=[]
for part,n in [('train',485),('test',15)]:
    sub=d[(d.full=='test')==(part=='test')]
    for side in ['low','high']:
        base=ROOT/'data'/part/side
        assert {p.name for p in base.glob('*.png')}==set(sub.file) and len(sub)==n
    for r in sub.itertuples():
        for side in ['low','high']:
            p=ROOT/'data'/part/side/r.file
            h=hashlib.sha256(p.read_bytes()).hexdigest()
            if side=='high': assert h==r.group
            with Image.open(p) as im: im.verify()
            a=t.read(part,side,r.file,None)
            if side=='low': shape=a.shape
            assert a.shape==shape
            rows.append([r.file,r.full,side,h,hashlib.sha256(a.tobytes()).hexdigest(),*shape[:2],features(a)[0]])
a=pd.DataFrame(rows,columns='file split side sha256 pixels height width brightness'.split())
a.to_csv('logs/dataset.csv',index=False)
print(a.groupby(['split','side']).brightness.describe(),a.groupby(['height','width']).size())
print(d.groupby('full').group.nunique(),d.group.nunique(),d.group.value_counts().value_counts())
assert a.groupby('pixels').split.nunique().max()==1
g=d[d.full=='train'].group.to_numpy()
for idx,held in t.GroupKFold(3,shuffle=True,random_state=42).split(g,groups=g):
    tr,va=next(t.GroupShuffleSplit(1,test_size=.1,random_state=42).split(idx,groups=g[idx]))
    sets=[set(g[j]) for j in (idx[tr],idx[va],held)]
    assert sum(map(len,sets))==len(set(g))
    print('fold',len(tr),len(va),len(held))
t.out=Path(tempfile.mkdtemp(prefix='smoke-',dir='logs'))
print(t.out)
torch.manual_seed(42); np.random.seed(42)
pairs=[(f,*[t.read('train',s,f,None) for s in ['low','high']]) for f in d[d.full=='train'].drop_duplicates('group').file[:18]]
t.quick=False
t.history=[]
t.epochs=2
original=torch.optim.Adam.step
def checked(self,*args,**kw):
    params=self.param_groups[0]['params']
    before=[p.detach().clone() for p in params]
    assert all(p.is_cuda and torch.isfinite(p.grad).all() for p in params)
    ret=original(self,*args,**kw)
    assert any(not torch.equal(p,q) for p,q in zip(params,before))
    return ret
torch.optim.Adam.step=checked
net=t.fit(pairs[:16],pairs[16:],'unet')
print(t.history)
assert np.isfinite([r[2:] for r in t.history]).all()
pd.DataFrame(t.history,columns=['model','epoch','train','validation']).to_csv(t.out/'loss.csv',index=False)
df=pd.DataFrame(t.score(pairs[:4],net,'smoke'))
assert len(OPTIONS)==22 and np.isfinite(df[KEYS+OPTIONS]).all().all()
model=ExtraTreesRegressor(random_state=42).fit(df[KEYS].values,df[OPTIONS].values-df[[OPTIONS[2]]].values)
_,x,y=pairs[-1]
z=predict(x,dict(model=model,threshold=0),net)[0]
for im in [z,apply(x,4,net)]:
    diff=cv.absdiff(im,y).astype('float32')
    assert im.shape==x.shape and abs(t.ssim(im,y)-structural_similarity(im,y,data_range=255,channel_axis=2))<1e-4
    assert np.isclose(peak_signal_noise_ratio(y,im),10*np.log10(65025/(diff**2).mean()))
    assert np.isclose(diff.mean(),np.abs(im.astype(float)-y).mean())
    print('SSIM PSNR MAE',t.ssim(im,y),peak_signal_noise_ratio(y,im),diff.mean())
plot(t.out,pd.DataFrame(dict(split='smoke',kind='low',ssim=df[OPTIONS[:8]].mean().values)))
for f in t.out.glob('*.png'): Image.open(f).verify()
print('PASS')
