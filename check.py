"""Verify split isolation, saved metrics, live Gradio output and batch ZIP."""
from app import demo,ROOT,mode,process,OPTIONS,clf
from gradio_client import Client,handle_file
from PIL import Image
import pandas as pd
import numpy as np
from skimage.metrics import structural_similarity
import zipfile

if __name__=='__main__':
    folder=ROOT/mode
    manifest=pd.read_csv(ROOT/'splits.csv')
    assert manifest.file.is_unique and len(manifest)==500
    assert manifest.full.value_counts().to_dict()==dict(train=350,val=35,holdout=100,test=15)
    assert set(manifest[manifest.full=='holdout'].quick)=={'unused'}
    assert clf['options']==OPTIONS
    import hashlib
    for row in manifest.itertuples():
        src=ROOT/"data"/("test" if row.full=="test" else "train")/"high"/row.file
        assert hashlib.sha256(src.read_bytes()).hexdigest()==row.group
    for key in ["full","quick"]:
        active=manifest[manifest[key]!="unused"]
        assert active.groupby("group")[key].nunique().max()==1
    for filename,group in [('oof','train'),('validation','val')]:
        df=pd.read_csv(folder/(filename+'.csv'))
        assert set(df.file)==set(manifest.loc[manifest[mode]==group,'file'])
        assert df.merge(manifest,on='file').groupby('group').fold.nunique().max()==1
        assert df.groupby('file').fold.nunique().max()==1 and not df.duplicated(['file','kind']).any()
    detail=pd.read_csv(folder/'details.csv')
    assert len(detail)==115*2*8 and not detail.duplicated(['file','kind','method']).any()
    assert set(detail.file)==set(manifest.loc[manifest[mode].isin(['review','holdout','test']),'file'])
    assert set(detail.method)>={'adaptive','fixed','oracle','U-Net'}
    summary=pd.read_csv(folder/'final_summary.csv')
    for row in summary.itertuples():
        subset=detail[(detail.split==row.split)&(detail.kind==row.kind)&(detail.method==row.method)]
        assert np.isclose(subset.ssim.mean(),row.ssim)
    test=detail.query("split=='test' and kind=='low' and method=='adaptive'")
    paths=[]
    for r in test.itertuples():
        src=ROOT/'data/test/low'/r.file
        paths.append(src)
        image=np.asarray(Image.open(src).convert('RGB'))
        ref=np.asarray(Image.open(src.parent.parent/'high'/r.file).convert('RGB'))
        result=process(image,'自动推荐',False)
        assert result[0].shape==image.shape and r.strategy in result[1]
        assert abs(structural_similarity(result[0],ref,channel_axis=2,data_range=255)-r.ssim)<1e-4
    for label in OPTIONS:
        assert process(image[:101,:119],label,False)[0].shape==(101,119,3)
    _,url,_=demo.launch(prevent_thread_lock=True,share=False,server_name='127.0.0.1')
    try:
        client=Client(url)
        result=client.predict(handle_file(str(src)),'自动推荐',True,api_name='/process')
        assert np.array_equal(np.asarray(Image.open(result[0])),process(image,'自动推荐',False)[0])
        assert len(result[3])==5 and len(result[5]['data'])==5
        Image.open(result[4]).verify()
        archive=client.predict([handle_file(str(x)) for x in paths[:2]],api_name='/batch')
        with zipfile.ZipFile(archive) as z:
            assert len(z.namelist())==2 and z.testzip() is None
        print('PASS',mode,'15 native images, all strategies, charts, single & batch API')
    finally:
        demo.close()
