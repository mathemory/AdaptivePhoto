import time,joblib
import pandas as pd
from sklearn.ensemble import ExtraTreesRegressor,RandomForestClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.metrics import accuracy_score,f1_score
from core import ROOT,KEYS,NAMES,np,cv
from adaptive import OPTIONS,apply,choose,predict

def finish(mode,out,net,manifest):
    train,val = [pd.read_csv(out/(s+'.csv')) for s in ('oof','validation')]
    x,v = train[KEYS].values,val[KEYS].values
    a,b = train[OPTIONS].values,val[OPTIONS].values
    y = a.argmax(1)
    model = ExtraTreesRegressor(n_estimators=160,min_samples_leaf=2,random_state=42)
    model.fit(x,a-a[:,2:3])
    scores = model.predict(v)
    thresholds = []
    for t in (0,.005,.01,.02,.03,.05,.08,.1):
        k = np.array([choose(s,t) for s in scores])
        thresholds.append(dict(threshold=t,ssim=b[np.arange(len(b)),k].mean(),
                               protected=np.mean(k[val.kind=='normal']==0)))
    pd.DataFrame(thresholds).to_csv(out/'thresholds.csv',index=False)
    threshold = max(thresholds,key=lambda d:(d['ssim'],d['threshold']))['threshold']
    bundle = dict(model=model,threshold=threshold,options=OPTIONS)
    joblib.dump(bundle,out/'router.joblib')
    fixed = int(b[val.kind=='low'].mean(0).argmax())
    pd.DataFrame(dict(feature=KEYS,importance=model.feature_importances_)).to_csv(out/'importance.csv',index=False)
    preds = {'ExtraTrees':[choose(s,threshold) for s in scores]}
    for name,clf in [('KNN',make_pipeline(StandardScaler(),KNeighborsClassifier(5))),
                     ('Tree',DecisionTreeClassifier(max_depth=6,random_state=42)),
                     ('Forest',RandomForestClassifier(n_estimators=120,random_state=42))]:
        preds[name]=clf.fit(x,y).predict(v)
    pd.DataFrame([dict(model=n,accuracy=accuracy_score(b.argmax(1),p),
                       macro_f1=f1_score(b.argmax(1),p,average='macro',zero_division=0),
                       ssim=b[np.arange(len(b)),p].mean()) for n,p in preds.items()]).to_csv(out/'classifiers.csv',index=False)
    print('threshold',threshold,'fixed',OPTIONS[fixed],flush=True)
    from evaluate import evaluate
    evaluate(mode,out,net,manifest,bundle,fixed)

if __name__=='__main__':
    import sys,torch
    from core import DEVICE,UNet
    mode = 'full' if '--full' in sys.argv else 'quick'
    out = ROOT/(mode+'.partial')
    net = UNet().to(DEVICE)
    net.load_state_dict(torch.load(out/'unet.pt',map_location=DEVICE,weights_only=True))
    finish(mode,out,net.eval(),pd.read_csv(ROOT/'splits.csv'))
