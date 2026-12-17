"""Run from the project directory. --quick runs a smaller real-data experiment."""
import argparse, time, joblib
import pandas as pd
from sklearn.model_selection import KFold
from sklearn.ensemble import RandomForestClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.metrics import accuracy_score, precision_recall_fscore_support
from skimage.metrics import structural_similarity
from core import ROOT, DEVICE, torch, nn, np, cv, UNet, tensor, enhance, features, NAMES, KEYS

def read(split,side,name,size):
    im = cv.imread(str(ROOT/'data'/split/side/name))
    if im is None:
        raise ValueError(f'Missing {split}/{side}/{name}')
    im = cv.cvtColor(im,cv.COLOR_BGR2RGB)
    return cv.resize(im,(size,int(size*2/3)),interpolation=cv.INTER_AREA) if size else im

def load(split,limit,size):
    files = sorted((ROOT/'data'/split/'low').glob('*.png'))
    np.random.default_rng(42).shuffle(files)
    return [(p.name,*(read(split,s,p.name,size) for s in ['low','high'])) for p in files[:limit]]

def crop(pair,n,center=False):
    _,x,y = pair
    h,w = x.shape[:2]
    i,j = [(s-n)//2 if center else np.random.randint(s-n+1) for s in [h,w]]
    return np.stack([z[i:i+n,j:j+n] for z in [x,y]])

def fit(pairs,valid,tag):
    net = UNet().to(DEVICE)
    opt = torch.optim.Adam(net.parameters(),lr=.001)
    loss = nn.L1Loss()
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
        if val<best:
            best = val
            torch.save(net.state_dict(),path)
        history.append([tag,epoch+1,total/len(order),val])
        print(tag,epoch+1,'validation MAE',round(val,5),flush=True)
    net.load_state_dict(torch.load(path,map_location=DEVICE,weights_only=True))
    return net

def measure(a,b):
    diff = a.astype('float32')-b
    mse = (diff**2).mean()
    return dict(ssim=structural_similarity(a,b,channel_axis=2,data_range=255),
                psnr=10*np.log10(255**2/mse) if mse else np.inf,mae=np.abs(diff).mean())

def score(pairs,net,tag,clf=None):
    rows = []
    for name,x,y in pairs:
        for kind,img in [('low',x),('normal',y)]:
            f = features(img)
            results = []
            for k in range(5):
                start = time.perf_counter()
                pred = enhance(img,k,net)
                ms = 1000*(time.perf_counter()-start)
                results.append(dict(**measure(pred,y),ms=ms))
            winner = int(np.argmax([r['ssim'] for r in results]))
            rows.append(dict(file=name,kind=kind,fold=tag,**dict(zip(KEYS,f)),label=winner,
                             **{m:r['ssim'] for m,r in zip(NAMES,results)}))
            if clf is not None:
                start = time.perf_counter()
                k = int(clf.predict([features(img)])[0])
                a = enhance(img,k,net)
                elapsed = (time.perf_counter()-start)*1000
                for method,r in zip(NAMES+['自适应','候选上限'],results+
                                    [dict(**measure(a,y),ms=elapsed),dict(results[winner],ms=np.nan)]):
                    tests.append(dict(file=name,kind=kind,method=method,chosen=NAMES[k],**r))
                if kind=='low':
                    cv.imwrite(str(out/name),cv.cvtColor(np.hstack([img,a,y]),cv.COLOR_RGB2BGR))
    return rows

def save(df,name):
    df.to_csv(out/(name+'.csv'),index=False,encoding='utf-8-sig')

def main():
    torch.manual_seed(42)
    np.random.seed(42)
    pairs = load('train',96 if quick else 485,192 if quick else None)
    v = 16 if quick else 50
    valid,train = pairs[:v],pairs[v:]
    rows = []
    for i,(tr,hold) in enumerate(KFold(2 if quick else 3,shuffle=True,random_state=42).split(train)):
        # Inner validation stays inside the fitting fold.
        m = max(4,len(tr)//10)
        net = fit([train[j] for j in tr[m:]],[train[j] for j in tr[:m]],f'fold{i}')
        rows.extend(score([train[j] for j in hold],net,f'fold{i}'))
    df = pd.DataFrame(rows)
    save(df,'oof')
    net = fit(train,valid,'unet')
    save(pd.DataFrame(history,columns=['model','epoch','train','validation']),'loss')
    va = pd.DataFrame(score(valid,net,'validation'))
    save(va,'validation')
    models = dict(KNN=make_pipeline(StandardScaler(),KNeighborsClassifier(5)),
                  Tree=DecisionTreeClassifier(max_depth=6,random_state=42),
                  Forest=RandomForestClassifier(n_estimators=120,random_state=42))
    report = []
    for name,clf in models.items():
        clf.fit(df[KEYS].values,df.label)
        pred = clf.predict(va[KEYS].values)
        p,r,f,_ = precision_recall_fscore_support(va.label,pred,average='macro',zero_division=0)
        report.append(dict(model=name,accuracy=accuracy_score(va.label,pred),precision=p,recall=r,
                           f1=f,ssim=va[NAMES].values[np.arange(len(pred)),pred].mean()))
    save(pd.DataFrame(report),'classifiers')
    save(pd.DataFrame(dict(feature=KEYS,importance=models['Forest'].feature_importances_)),'importance')
    name = max(report,key=lambda d:(d['ssim'],d['f1'],d['model']=='Forest'))['model']
    clf = models[name]
    joblib.dump((name,clf),out/'selector.joblib')
    test = load('test',15,192 if quick else None)
    assert len(test)==15
    save(pd.DataFrame(score(test,net,'test',clf)),'test_labels')
    t = pd.DataFrame(tests)
    save(t,'details')
    summary = t.groupby(['kind','method'],sort=False)[['ssim','psnr','mae','ms']].mean().reset_index()
    save(summary,'summary')
    print(name,summary.to_string(index=False),flush=True)

if __name__=='__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--quick',action='store_true')
    parser.add_argument('--epochs',type=int)
    args = parser.parse_args()
    quick = args.quick
    epochs = args.epochs or (12 if quick else 50)
    out = ROOT/('quick' if quick else 'full')
    out.mkdir(exist_ok=True)
    history,tests = [],[]
    main()
