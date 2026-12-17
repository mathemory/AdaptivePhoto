import os
os.environ['GRADIO_ANALYTICS_ENABLED']='False'
import gradio as gr
import joblib
from core import ROOT,DEVICE,UNet,torch,features,enhance,NAMES,cv

def models():
    for d in ['full','quick']:
        path = ROOT/d
        if (path/'summary.csv').exists():
            net = UNet().to(DEVICE)
            net.load_state_dict(torch.load(path/'unet.pt',map_location=DEVICE,weights_only=True))
            name,clf = joblib.load(path/'selector.joblib')
            return net.eval(),clf,name,d
    raise RuntimeError('请先运行 train.py --quick')

net,clf,name,mode = models()

def process(x,choice,compare):
    if x is None:
        raise gr.Error('请先上传一张照片')
    if min(x.shape[:2])<8:
        raise gr.Error('图片过小，请上传至少 8 × 8 像素的图片')
    scale = min(1,(192 if mode=="quick" else 600)/max(x.shape[:2]))
    scaled = cv.resize(x,(max(1,round(x.shape[1]*scale)),max(1,round(x.shape[0]*scale))),interpolation=cv.INTER_AREA)
    f = features(scaled)
    rec = int(clf.predict([f])[0])
    k = rec if choice=='自动推荐' else NAMES.index(choice)
    y = enhance(x,k,net)
    title = f'**推荐方法**　{NAMES[rec]}　　**当前输出**　{NAMES[k]}'
    desc = f'亮度 {f[0]:.1f} / 255　 · 　对比度 {f[1]:.1f}　 · 　暗部 {f[2]:.1%}　 · 　高亮 {f[3]:.1%}'
    gallery = []
    if compare:
        for i,label in enumerate(NAMES):
            a = y if i==k else enhance(x,i,net)
            scale = min(1,600/max(a.shape[:2]))
            gallery.append((cv.resize(a,(max(1,round(a.shape[1]*scale)),max(1,round(a.shape[0]*scale))),interpolation=cv.INTER_AREA),label))
    return y,title,desc,gallery

with gr.Blocks(title='微光 · 照片增强') as demo:
    gr.Markdown('# 微光　/　自适应照片增强')
    version = '小样本快速模型' if mode=='quick' else '完整训练模型'
    gr.Markdown(f'{version}　·　{name}　·　{DEVICE.upper()}　　上传照片后自动选择处理方式，也可以手动切换。')
    with gr.Row():
        src = gr.Image(type='numpy',image_mode='RGB',label='原始照片',height=350,sources=['upload'],format='png')
        dst = gr.Image(label='增强结果 · 可下载 PNG',height=350,interactive=False,format='png')
    with gr.Row():
        choice = gr.Dropdown(['自动推荐']+NAMES,value='自动推荐',label='增强方式',scale=2)
        compare = gr.Checkbox(label='同时对比五种效果',value=False)
        go = gr.Button('增强照片',variant='primary')
    info = gr.Markdown()
    stats = gr.Markdown()
    gallery = gr.Gallery(label='方法对比',columns=5,rows=1,height=210)
    gr.Examples(examples=[[str(p)] for p in sorted((ROOT/'data/test/low').glob('*.png'))[:5]],inputs=[src],label='试用 LOL 测试照片')
    go.click(process,[src,choice,compare],[dst,info,stats,gallery])
    src.change(lambda:(None,'','',[]),outputs=[dst,info,stats,gallery])
if __name__=='__main__':
    demo.launch(inbrowser=True,server_name='127.0.0.1',share=False)

