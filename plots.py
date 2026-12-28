from PIL import Image, ImageDraw, ImageFont
import pandas as pd
import numpy as np

def chart(title):
    im=Image.new('RGB',(820,410),'#f5f8fc')
    d=ImageDraw.Draw(im)
    d.text((28,18),title,font=ImageFont.load_default(size=23),fill='#172746')
    return im,d

def plot(out,summary):
    font=ImageFont.load_default(size=17)
    loss=pd.read_csv(out/'loss.csv').query("model=='unet'")
    im,d=chart('U-Net   /   L1 + 0.2 (1 - SSIM)')
    top=loss[['train','validation']].max().max()*1.05
    for i in range(6):
        y=350-54*i
        d.line((75,y,785,y),fill='#d4dfe9')
        d.text((16,y-10),f'{top*i/5:.2f}',font=font,fill='#334455')
    for j,(name,color) in enumerate([('train','#1d59a5'),('validation','#008765')]):
        d.text((540+j*100,25),name,font=font,fill=color)
        pts=list(zip(np.linspace(75,785,len(loss)),350-loss[name]*270/top))
        d.line(pts,width=3,fill=color)
    d.text((74,364),f'Epoch 1 to {len(loss)}',font=font,fill='#334455')
    im.save(out/'loss.png')
    for split,g in summary[summary.kind=='low'].groupby('split',sort=False):
        im,d=chart(f'{split.upper()}    /    Mean SSIM at original resolution')
        labels=['Original','Gamma 0.8','Gamma 0.5','CLAHE','U-Net','Fixed','Adaptive','Oracle']
        for i,(label,s) in enumerate(zip(labels,g.ssim)):
            y=68+i*41
            d.text((26,y),label,font=font,fill='#172746')
            d.rectangle((160,y,160+540*s,y+20),fill='#008765' if label=='Adaptive' else '#597aa9')
            d.text((720,y),f'{s:.4f}',font=font,fill='#172746')
        im.save(out/(split+'.png'))

def histogram(x,y):
    from core import cv
    im,d=chart('Luminance   /   Before and after')
    h=[np.bincount(cv.cvtColor(a,cv.COLOR_RGB2GRAY).ravel(),minlength=256) for a in (x,y)]
    for i,(color,label) in enumerate([('#1d59a5','Before'),('#008765','After')]):
        d.line(list(zip(np.linspace(35,785,256),350-275*h[i]/np.max(h))),width=3,fill=color)
        d.text((560+100*i,25),label,font=ImageFont.load_default(size=18),fill=color)
    d.text((30,360),'0',fill='#172746')
    d.text((765,360),'255',fill='#172746')
    return im
