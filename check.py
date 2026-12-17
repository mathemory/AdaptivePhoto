"""Exercise the actual local Gradio API including PNG output."""
from app import demo,ROOT,mode
from gradio_client import Client, handle_file
from PIL import Image
import pandas as pd

if __name__=='__main__':
    folder = ROOT/mode
    df = pd.read_csv(folder/'oof.csv')
    va = pd.read_csv(folder/'validation.csv')
    assert not set(df.file)&set(va.file)
    assert df.groupby('file').fold.nunique().max()==1
    assert len(pd.read_csv(folder/'details.csv'))==210
    src = next((ROOT/'data/test/low').glob('*.png'))
    _,url,_ = demo.launch(prevent_thread_lock=True,share=False,server_name='127.0.0.1')
    try:
        client = Client(url)
        result = client.predict(handle_file(str(src)), '自动推荐', True,api_name='/process')
        print(result[1:3])
        assert Image.open(result[0]).size==Image.open(src).size
        assert len(result[3])==5
        print('PASS')
    finally:
        demo.close()
