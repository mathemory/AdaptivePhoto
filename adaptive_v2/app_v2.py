import os
os.environ['GRADIO_ANALYTICS_ENABLED']='False'
from retry import D,load,predict_v2,joblib,OPTIONS
import gradio as gr
from PIL import Image,ImageOps
import numpy as np
import tempfile,io,zipfile
model=joblib.load(D/'router.joblib')
net=load('unet')
def process(x):
    if x is None:raise gr.Error('请上传照片')
    z,k=predict_v2(x,model,net)
    return z,'U-Net（八视图平均）' if k==4 else OPTIONS[k]
def batch(paths):
    if not paths: raise gr.Error('请选择照片')
    with tempfile.NamedTemporaryFile(delete=False,suffix='.zip') as file: path=file.name
    with zipfile.ZipFile(path,'w') as archive:
        for i,p in enumerate(paths):
            with Image.open(p) as im:
                y,label=process(np.asarray(ImageOps.exif_transpose(im).convert('RGB')))
            b=io.BytesIO()
            Image.fromarray(y).save(b,format='PNG')
            archive.writestr(f'{i+1:03d}_{label}.png',b.getvalue())
    return path
with gr.Blocks(title='自适应照片增强 V2') as demo:
    gr.Markdown('# 自适应照片增强 V2')
    with gr.Row():
        src=gr.Image(type='numpy',image_mode='RGB',format='png',label='原图')
        dst=gr.Image(format='png',label='输出')
    label=gr.Textbox(label='实际策略')
    gr.Button('自动增强').click(process,src,[dst,label],api_name='process')
    files=gr.File(file_count='multiple',file_types=['image'],label='批量输入')
    result=gr.File(label='批量结果')
    gr.Button('批量增强').click(batch,files,result,api_name='batch')
if __name__=='__main__':
    import sys
    check='--check' in sys.argv
    _,url,_=demo.launch(server_name='127.0.0.1',share=False,prevent_thread_lock=check)
    if check:
        try:
            from gradio_client import Client,handle_file
            import pandas as pd
            f=pd.read_csv(D/'validation_tta.csv').file.iloc[0]
            paths=[D.parent/'data/train'/s/f for s in ('low','high')]
            cl=Client(url)
            r=cl.predict(handle_file(str(paths[0])),api_name='/process')
            z,k=process(np.asarray(Image.open(paths[0]).convert('RGB')))
            assert np.array_equal(np.asarray(Image.open(r[0])),z) and r[1]==k
            p=cl.predict([handle_file(str(a)) for a in paths],api_name='/batch')
            with zipfile.ZipFile(p) as a:
                assert len(a.namelist())==2 and a.testzip() is None
                for name,img in zip(a.namelist(),[z,np.asarray(Image.open(paths[1]).convert('RGB'))]):
                    assert np.array_equal(np.asarray(Image.open(io.BytesIO(a.read(name)))),img)
            print('PASS single and batch',f)
        finally:demo.close()
