from pathlib import Path
import cv2 as cv
import numpy as np
import torch
from torch import nn

ROOT = Path(__file__).resolve().parent
DEVICE = 'cuda' if torch.cuda.is_available() else 'cpu'
torch.set_num_threads(4)
cv.setNumThreads(1)
NAMES = ['原图','轻度 Gamma','中度 Gamma','局部 CLAHE','U-Net']
KEYS = ['亮度','对比度','暗部比例','亮部比例','熵','拉普拉斯方差','平均梯度','红','绿','蓝']

def features(x):
    g = cv.cvtColor(x, cv.COLOR_RGB2GRAY)
    p = np.bincount(g.ravel(), minlength=256)/g.size
    p = p[p>0]
    grad = cv.magnitude(*(cv.Sobel(g,cv.CV_32F,i,1-i) for i in (0,1)))
    return np.array([g.mean(),g.std(),(g<50).mean(),(g>220).mean(),
                     -p@np.log2(p),cv.Laplacian(g,cv.CV_32F).var(),grad.mean(),
                     *cv.mean(x)[:3]])

def block(a,b):
    return nn.Sequential(nn.Conv2d(a,b,3,padding=1),nn.ReLU(),
                         nn.Conv2d(b,b,3,padding=1),nn.ReLU())

class UNet(nn.Module):
    def __init__(self):
        super().__init__()
        self.a,self.b,self.mid = block(3,8),block(8,16),block(16,32)
        self.pool = nn.MaxPool2d(2)
        self.up = nn.Upsample(scale_factor=2)
        self.d,self.e = block(48,16),block(24,8)
        self.out = nn.Conv2d(8,3,1)

    def forward(self,x):
        a = self.a(x)
        b = self.b(self.pool(a))
        m = self.mid(self.pool(b))
        d = self.d(torch.cat([self.up(m),b],1))
        e = self.e(torch.cat([self.up(d),a],1))
        return (x+self.out(e)).clamp(0,1)

def tensor(x):
    return torch.from_numpy(np.ascontiguousarray(x)).movedim(-1,-3).to(DEVICE).float()/255

@torch.inference_mode()
def enhance(x,k,net):
    if k==0:
        return x
    if k in (1,2):
        return cv.LUT(x,np.rint(255*np.linspace(0,1,256)**(.8 if k==1 else .5)).astype('uint8'))
    if k==3:
        lab = cv.cvtColor(x,cv.COLOR_RGB2LAB)
        lab[:,:,0] = cv.createCLAHE(2.,(8,8)).apply(lab[:,:,0])
        return cv.cvtColor(lab,cv.COLOR_LAB2RGB)
    # Overlap tiles to bound memory on high resolution phone images.
    h,w = x.shape[:2]
    pad = 32
    z = np.pad(x,((pad,pad+(-h)%4),(pad,pad+(-w)%4),(0,0)),mode='edge')
    out = np.empty_like(x)
    for i in range(0,h,384):
        for j in range(0,w,384):
            patch = tensor(z[i:i+448,j:j+448])[None]
            pred = net(patch)[0,:,pad:-pad,pad:-pad].permute(1,2,0)
            target = out[i:i+384,j:j+384]
            target[:] = (pred[:target.shape[0],:target.shape[1]]*255).round().byte().cpu().numpy()
    return out
