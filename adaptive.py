"""Score-based routing for the existing five methods and additional exposure curves."""
from core import cv, np, NAMES, enhance

CURVES = [(g,1,0) for g in (.2,.25,.3,.35,.4,.45,.6,.7)]
CURVES += [(g,gain,s) for g,gain in [(0.35,1),(0.55,2),(0.7,4),(0.8,8),(0.9,14)]
           for s in (0,0.8) if (g,s)!=(0.35,0)]
OPTIONS = NAMES + [f'γ {g} · 增益 {gain}×'+(' · 降噪' if s else '') for g,gain,s in CURVES]

def apply(x,k,net):
    if k<len(NAMES):
        return enhance(x,k,net)
    g,gain,s = CURVES[k-len(NAMES)]
    lut = np.rint(255*np.minimum(1,np.linspace(0,1,256)*gain)**g).astype('uint8')
    y = cv.LUT(x,lut)
    if s:
        # Scale the smoothing radius with the preview resolution.
        y = cv.GaussianBlur(y,(0,0),s*min(5,max(1,max(x.shape[:2])/192)))
    return y

def choose(scores,threshold):
    best = int(np.argmax(scores))
    return best if scores[best]-scores[0]>threshold else 0

def predict(x,bundle,net,manual=None):
    import time
    from core import features
    start = time.perf_counter()
    f = features(x)
    scores = bundle['model'].predict([f])[0]
    k = choose(scores,bundle['threshold'])
    y = apply(x,k if manual is None else manual,net)
    return y,k,scores,f,1000*(time.perf_counter()-start)
