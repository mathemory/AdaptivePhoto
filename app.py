import os
os.environ['GRADIO_ANALYTICS_ENABLED']='False'
import gradio as gr
import joblib
from adaptive import OPTIONS,predict
from plots import histogram
from core import ROOT,DEVICE,UNet,torch,enhance,NAMES,cv

def models():
    for d in ['full','quick']:
        path = ROOT/d
        if (path/'router.joblib').exists():
            net = UNet().to(DEVICE)
            net.load_state_dict(torch.load(path/'unet.pt',map_location=DEVICE,weights_only=True))
            name,clf = "ExtraTrees",joblib.load(path/"router.joblib")
            assert clf['options']==OPTIONS, '模型与候选策略版本不匹配'
            return net.eval(),clf,name,d
    raise RuntimeError('请先运行 quick_train.bat')

net,clf,name,mode = models()

def process(x,choice,compare):
    if x is None:
        raise gr.Error('请先上传一张照片')
    if min(x.shape[:2])<8:
        raise gr.Error('图片过小，请上传至少 8 × 8 像素的图片')
    manual = None if choice=='自动推荐' else OPTIONS.index(choice)
    y,rec,scores,f,ms = predict(x,clf,net,manual)
    k = rec if manual is None else manual
    gain = scores.max()-scores[0]
    reason = '预计收益未超过保护阈值，建议保留原图' if rec==0 else '预计结构相似度提升最大'
    after = cv.cvtColor(y,cv.COLOR_RGB2GRAY).mean()
    title = f'**推荐**　{OPTIONS[rec]}　·　{reason}　　**输出**　{OPTIONS[k]}'
    desc = (f'亮度 {f[0]:.1f} → {after:.1f}　·　对比度 {f[1]:.1f}　·　暗部 {f[2]:.1%}　·　耗时 {ms:.0f} ms\n\n'
            f'最佳候选相对原图的预计 SSIM 增益 {gain:.4f}　·　保护阈值 {clf["threshold"]:.3f}')
    ranking = [[OPTIONS[i],round(float(scores[i]-scores[0]),5)] for i in scores.argsort()[::-1][:5]]
    gallery = []
    if compare:
        for i,label in enumerate(NAMES):
            a = y if i==k else enhance(x,i,net)
            scale = min(1,600/max(a.shape[:2]))
            gallery.append((cv.resize(a,(max(1,round(a.shape[1]*scale)),max(1,round(a.shape[0]*scale))),interpolation=cv.INTER_AREA),label))
    return y,title,desc,gallery,histogram(x,y),ranking

def batch(paths):
    import tempfile,zipfile,io
    from PIL import Image,ImageOps
    import numpy as np
    if not paths:
        raise gr.Error('请先选择照片')
    with tempfile.NamedTemporaryFile(delete=False,suffix='.zip') as tmp:
        target = tmp.name
    with zipfile.ZipFile(target,'w') as z:
        for i,path in enumerate(paths,1):
            with Image.open(path) as im:
                x = np.asarray(ImageOps.exif_transpose(im).convert('RGB'))
            y,k,*_ = predict(x,clf,net)
            buf = io.BytesIO()
            Image.fromarray(y).save(buf,format='PNG')
            z.writestr(f'{i:03d}_{OPTIONS[k]}.png',buf.getvalue())
    return target

with gr.Blocks(title='微光 · 照片增强') as demo:
    gr.Markdown('# 微光　/　自适应照片增强')
    version = '小样本快速模型' if mode=='quick' else '完整训练模型'
    gr.Markdown(f'{version}　·　{name}　·　{DEVICE.upper()}　　上传照片后自动选择处理方式，也可以手动切换。')
    with gr.Row():
        src = gr.Image(type='numpy',image_mode='RGB',label='原始照片',height=350,sources=['upload'],format='png')
        dst = gr.Image(label='增强结果 · 可下载 PNG',height=350,interactive=False,format='png')
    with gr.Row():
        choice = gr.Dropdown(['自动推荐']+OPTIONS,value='自动推荐',label='增强方式',scale=2)
        compare = gr.Checkbox(label='对比五种基础方法',value=False)
        go = gr.Button('增强照片',variant='primary')
    info = gr.Markdown()
    stats = gr.Markdown()
    gallery = gr.Gallery(label='方法对比',columns=5,rows=1,height=210)
    with gr.Row():
        hist = gr.Image(label="灰度直方图",interactive=False)
        ranks = gr.Dataframe(headers=["候选策略","相对原图的预测 SSIM 增益"],interactive=False)
    examples = [[str(p)] for p in sorted((ROOT/'data/test/low').glob('*.png'))[:5]]
    if examples:
        gr.Examples(examples=examples,inputs=[src],label='试用 LOL 测试照片')
    with gr.Accordion('批量处理',open=False):
        files = gr.File(file_count='multiple',file_types=['image'],label='选择多张照片')
        batch_button = gr.Button('批量自动增强')
        archive = gr.File(label='下载增强结果')
        batch_button.click(batch,files,archive)
    go.click(process,[src,choice,compare],[dst,info,stats,gallery,hist,ranks])
    src.input(lambda:(None,'','',[],None,[]),outputs=[dst,info,stats,gallery,hist,ranks])
if __name__=='__main__':
    demo.launch(inbrowser=True,server_name='127.0.0.1',share=False)
