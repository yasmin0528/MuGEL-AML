"""Fallback: download selected files at immutable GitHub commits, without data blobs."""
import hashlib
import json
import subprocess
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT=Path(__file__).resolve().parents[1]/'third_party/preprocessing'
SOURCES=[('paysim-fraud-detection-src','rayenlatrech/fraud-detection-paysim',('src/',)),
         ('paysim-etl-src','ShenggKai/paysim',('scripts/','sql/')),
         ('amlsim-python-lab-src','TigerGraph-DevLabs/AMLSim_Python_Lab',('notebooks/','db_scripts/'))]

def get(url):
    for attempt in range(3):
        try:
            with urllib.request.urlopen(urllib.request.Request(url,headers={'User-Agent':'preprocessing-source-fetch'}),timeout=25) as r:
                return r.read()
        except OSError:
            if attempt==2: raise
            time.sleep(2)


def main():
    ROOT.mkdir(parents=True,exist_ok=True)
    manifest=[]
    for name,repo,prefixes in SOURCES:
        dest=ROOT/name
        previous=dest/'SOURCE.json'
        commit=(json.loads(previous.read_text(encoding='utf-8'))['commit'] if previous.exists()
                else json.loads(get('https://api.github.com/repos/'+repo+'/commits/HEAD'))['sha'])
        tree=json.loads(get(f'https://api.github.com/repos/{repo}/git/trees/{commit}?recursive=1'))
        if tree.get('truncated'): raise ValueError('Incomplete repository tree')
        selected=[f for f in tree['tree'] if f['type']=='blob' and
                  (f['path'].startswith(prefixes) or ('/' not in f['path'] and f['path'].lower().startswith(('readme','license','notice','requirements','pyproject'))))]
        dest=ROOT/name; dest.mkdir(exist_ok=True)
        def download(entry):
            relative=entry['path']; path=dest/relative
            if not path.resolve().is_relative_to(dest.resolve()): raise ValueError('Unsafe path')
            data=(path.read_bytes() if path.exists() else
                  get(f'https://raw.githubusercontent.com/{repo}/{commit}/{relative}'))
            git_hash=hashlib.sha1(b'blob '+str(len(data)).encode()+b'\0'+data).hexdigest()
            if git_hash!=entry['sha']: raise ValueError('Git blob checksum mismatch: '+relative)
            if path.exists() and path.read_bytes()!=data: raise ValueError('Preserving local changes: '+str(path))
            path.parent.mkdir(parents=True,exist_ok=True); path.write_bytes(data)
            return dict(path=relative,sha256=hashlib.sha256(data).hexdigest(),git_blob=git_hash)
        with ThreadPoolExecutor(max_workers=4) as pool: files=list(pool.map(download,selected))
        info=dict(name=name,repository='https://github.com/'+repo,commit=commit,files=files,mode='verified_source_snapshot')
        (dest/'SOURCE.json').write_text(json.dumps(info,indent=2),encoding='utf-8'); manifest.append(info)
        print(f'Ready: {name}, commit={commit}, files={len(files)}',flush=True)
        (ROOT/'snapshots_manifest.json').write_text(json.dumps(manifest,indent=2),encoding='utf-8')

if __name__=='__main__': main()
