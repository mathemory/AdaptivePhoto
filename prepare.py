"""Restore the LOL dataset when moving to another machine."""
from pathlib import Path
import zipfile, urllib.request, shutil

data = Path(__file__).resolve().parent/'data'
data.mkdir(exist_ok=True)
for split,n in [('test',15),('train',485)]:
    path = data/(split+'py.zip')
    if not zipfile.is_zipfile(path):
        urllib.request.urlretrieve('https://huggingface.co/datasets/okita-souji/LOLv1/resolve/main/'+split+'.zip',path)
    with zipfile.ZipFile(path) as z:
        names = [Path(s).name for s in z.namelist() if s.startswith(split+'/low/') and s.endswith('.png')]
        assert len(set(names))==n
        for side in ['low','high']:
            d = data/split/side
            d.mkdir(exist_ok=True,parents=True)
            for name in names:
                with z.open(f'{split}/{side}/{name}') as src,(d/name).open('wb') as dst:
                    shutil.copyfileobj(src,dst)
    print(split,n)
