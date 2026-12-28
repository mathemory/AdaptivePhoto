"""Run from the project directory. --quick runs a smaller real-data experiment."""
import argparse
from adaptive import OPTIONS,apply
import pandas as pd
from sklearn.model_selection import GroupKFold,GroupShuffleSplit
from core import ROOT, DEVICE, torch, nn, np, cv, UNet, tensor, features, KEYS

def read(split,side,name,size):
    im = cv.imread(str(ROOT/'data'/split/side/name))
    if im is None:
        raise ValueError(f'Missing {split}/{side}/{name}')
    im = cv.cvtColor(im,cv.COLOR_BGR2RGB)
    return cv.resize(im,(size,int(size*2/3)),interpolation=cv.INTER_AREA) if size else im

def crop(pair,n,center=False):
    _,x,y = pair
    h,w = x.shape[:2]
    i,j = [(s-n)//2 if center else np.random.randint(s-n+1) for s in [h,w]]
    return np.stack([z[i:i+n,j:j+n] for z in [x,y]])

def fit(pairs,valid,tag):
    net = UNet().to(DEVICE)
    opt = torch.optim.Adam(net.parameters(),lr=.001)
    nn.init.zeros_(net.out.bias)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(opt,patience=5,factor=.5)
    def loss(x,y):
        def mean(t):
            return nn.functional.avg_pool2d(t,7,1)
        u,v = mean(x),mean(y)
        lum = (2*u*v+.0001)/(u*u+v*v+.0001)
        contrast = (2*(mean(x*y)-u*v)+.0009)/(mean(x*x+y*y)-u*u-v*v+.0009)
        return (x-y).abs().mean()+.2*(1-(lum*contrast).mean())
    best = float('inf')
    n = 64 if quick else 128
    vx,vy = tensor(np.stack([crop(p,n,True) for p in valid])).unbind(1)
    path = out/(tag+'.pt')
    for epoch in range(epochs):
        net.train()
        order = np.random.permutation(len(pairs))
        total = 0
        for i in range(0,len(order),8):
            batch = np.stack([crop(pairs[k],n) for k in order[i:i+8]])
            x,y = tensor(batch).unbind(1)
            opt.zero_grad()
            err = loss(net(x),y)
            err.backward()
            opt.step()
            total += err.item()*len(x)
        net.eval()
        with torch.no_grad():
            val = loss(net(vx),vy).item()
        scheduler.step(val)
        if val<best:
            best = val
            torch.save(net.state_dict(),path)
        history.append([tag,epoch+1,total/len(order),val])
        print(tag,epoch+1,'validation loss',round(val,5),flush=True)
    net.load_state_dict(torch.load(path,map_location=DEVICE,weights_only=True))
    return net


def ssim(x,y):
    # Uniform 7x7 window, sample covariance, valid pixels, RGB average.
    def avg(a):
        return cv.blur(a,(7,7))
    a,b = x.astype('float32'),y.astype('float32')
    u,v = avg(a),avg(b)
    cov = (avg(a*b)-u*v)*(49/48)
    var = (avg(a*a+b*b)-u*u-v*v)*(49/48)
    score = ((2*u*v+6.5025)*(2*cov+58.5225))/((u*u+v*v+6.5025)*(var+58.5225))
    return float(score[3:-3,3:-3].mean())


def score(pairs,net,tag):
    rows = []
    for name,x,y in pairs:
        for kind,img in [('low',x),('normal',y)]:
            values = [ssim(apply(img,i,net),y) for i in range(len(OPTIONS))]
            rows.append(dict(file=name,kind=kind,fold=tag,**dict(zip(KEYS,features(img))),
                             **dict(zip(OPTIONS,values))))
    return rows

def main():
    global quick,epochs,out,history
    parser = argparse.ArgumentParser()
    parser.add_argument('--quick',action='store_true')
    parser.add_argument('--epochs',type=int)
    args = parser.parse_args()
    quick = args.quick
    if args.epochs is not None and args.epochs<1:
        parser.error('--epochs must be positive')
    epochs = args.epochs or (12 if quick else 50)
    mode = 'quick' if quick else 'full'
    out = ROOT/(mode+'.partial')
    out.mkdir(exist_ok=True)
    torch.manual_seed(42)
    np.random.seed(42)
    history = []
    manifest = pd.read_csv(ROOT/'splits.csv')
    import hashlib
    for r in manifest.itertuples():
        source = ROOT/'data'/('test' if r.full=='test' else 'train')
        if hashlib.sha256((source/'high'/r.file).read_bytes()).hexdigest()!=r.group:
            raise ValueError(f'Reference file differs from splits.csv: {r.file}')
        if not (source/'low'/r.file).exists():
            raise FileNotFoundError(source/'low'/r.file)
    active = manifest[manifest[mode]!="unused"]
    assert active.groupby("group")[mode].nunique().max()==1
    assert manifest.file.is_unique and len(manifest)==500
    def load_group(group):
        return [(p,read('train','low',p,None),read('train','high',p,None))
                for p in manifest.loc[manifest[mode]==group,'file']]
    pairs,valid = load_group('train'),load_group('val')
    assert (len(pairs),len(valid))==((80,16) if quick else (350,35))
    rows = []
    groups = manifest.loc[manifest[mode]=="train","group"].values
    for i,(idx,held) in enumerate(GroupKFold(2 if quick else 3,shuffle=True,random_state=42).split(pairs,groups=groups)):
        tr,va = next(GroupShuffleSplit(1,test_size=.1,random_state=42).split(idx,groups=groups[idx]))
        net = fit([pairs[j] for j in idx[tr]],[pairs[j] for j in idx[va]],f'fold{i}')
        print('Scoring fold',i,flush=True)
        rows.extend(score([pairs[j] for j in held],net,f'fold{i}'))
    pd.DataFrame(rows).to_csv(out/'oof.csv',index=False)
    net = fit(pairs,valid,'unet')
    pd.DataFrame(history,columns=['model','epoch','train','validation']).to_csv(out/'loss.csv',index=False)
    pd.DataFrame(score(valid,net,'val')).to_csv(out/'validation.csv',index=False)
    from upgrade import finish
    finish(mode,out,net,manifest)

if __name__=='__main__':
    main()
