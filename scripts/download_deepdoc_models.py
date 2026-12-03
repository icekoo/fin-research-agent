"""Download only the pinned official visual models needed by the sample adapter."""
import hashlib
import json
from pathlib import Path
import urllib.request
import sys
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from src.ingestion.deepdoc_visual import REVISION


def main():
    out=ROOT/'data/models/deepdoc'/REVISION
    out.mkdir(parents=True,exist_ok=True)
    manifest={'repository':'InfiniFlow/deepdoc','revision':REVISION,'files':{}}
    for name in ['layout.onnx','tsr.onnx']:
        target=out/name
        url=f'https://huggingface.co/InfiniFlow/deepdoc/resolve/{REVISION}/{name}'
        if not target.exists():
            temp=target.with_suffix('.download')
            with urllib.request.urlopen(url,timeout=90) as response,temp.open('wb') as stream:
                while chunk:=response.read(1024*1024):stream.write(chunk)
            temp.replace(target)
        manifest['files'][name]={'url':url,'bytes':target.stat().st_size,
                                'sha256':hashlib.sha256(target.read_bytes()).hexdigest()}
    (out/'manifest.json').write_text(json.dumps(manifest,indent=2),encoding='utf8')
    print(json.dumps(manifest,indent=2))


if __name__=='__main__':main()
