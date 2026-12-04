"""Online semantic scoring, evidence verification and caching."""
import hashlib
import json
import os
import time
import urllib.request
from pathlib import Path

from .prompts import PROMPT_VERSION, SYSTEM
from ..models.semantic import verify
PROJECT_ROOT=Path(__file__).resolve().parents[3]
DEFAULT_URLS = {
    'vllm': 'http://127.0.0.1:8000/v1',
    'deepseek': 'https://api.deepseek.com',
    'tongji': 'https://agi.tongji.edu.cn/v1',
    'soleapi': 'https://soleapi.com/v1',
}


def _provider_key(key, backend):
    if backend == 'soleapi' and not key.startswith('sk-sole-'):
        raise RuntimeError('SoleAPI requires a SoleAPI key (sk-sole-…); no request sent')
    return key


def load_api_key(config):
    backend = config.get('backend', 'deepseek')
    env_name = config.get('api_key_env')
    if env_name:
        key = os.environ.get(env_name, '').strip()
        if not key:
            raise RuntimeError(f'Missing {env_name}; no request sent')
        return _provider_key(key, backend)
    key_file = config.get('api_key_file')
    if backend == 'vllm' and not key_file:
        return None
    default_file = 'configs/tongji.local.json' if backend in ('tongji', 'soleapi') else 'configs/deepseek.local.json'
    path = Path(key_file or default_file)
    if not path.is_absolute():
        path=PROJECT_ROOT/path
    try:
        value=json.loads(path.read_text(encoding='utf-8-sig'))
    except (OSError,ValueError):
        raise RuntimeError(f'Cannot read API key configuration: {path}') from None
    key=value.get('api_key') if isinstance(value,dict) else None
    if not isinstance(key,str) or not key.strip() or key.strip()=='PASTE_YOUR_DEEPSEEK_API_KEY_HERE':
        raise RuntimeError(f'Please fill api_key in {path}; no request sent')
    return _provider_key(key.strip(), backend)

class Client:
    def __init__(self,config,cache_dir,transport=None):
        self.config=dict(config)
        self.backend = config.get('backend', 'deepseek')
        if self.backend not in DEFAULT_URLS:
            raise ValueError(f'Unsupported semantic backend: {self.backend}')
        base_url = config.get('base_url', DEFAULT_URLS[self.backend]).rstrip('/')
        if self.backend in ('vllm', 'tongji', 'soleapi'):
            if not base_url.endswith('/v1'):
                base_url += '/v1'
            self.config['base_url'] = base_url
        self.endpoint = base_url + ('/responses' if self.backend == 'soleapi' else '/chat/completions')
        self.cache=Path(cache_dir); self.cache.mkdir(parents=True,exist_ok=True)
        self.transport=transport; self.calls=0; self.hits=0; self.usage={}; self.seconds=0.; self.invalid=0
    def score(self,pack):
        identity=dict(evidence=pack,prompt=SYSTEM,config={k:self.config.get(k) for k in ('model','base_url','max_tokens')})
        if self.backend in ('vllm', 'tongji', 'soleapi'):
            identity['backend'] = self.backend
        if self.backend == 'tongji':
            identity['temperature'] = self.config.get('temperature', 0.7)
        if self.backend == 'soleapi':
            identity['temperature'] = self.config.get('temperature')
        key=hashlib.sha256(json.dumps(identity,sort_keys=True,allow_nan=False).encode()).hexdigest()
        path=self.cache/(key+'.json')
        if path.exists():
            saved=json.loads(path.read_text(encoding='utf-8'))
            if saved.get('key')!=key: raise ValueError('Corrupt semantic cache')
            self.hits+=1
        else:
            if self.calls>=self.config.get('budget',100): return None,dict(status='budget_exhausted',key=key)
            evidence_text = json.dumps(pack, ensure_ascii=False)
            max_tokens = self.config.get('max_tokens', 2048)
            if self.backend == 'soleapi':
                body = dict(model=self.config['model'], instructions=SYSTEM, input=evidence_text,
                            max_output_tokens=max_tokens, stream=False)
                if identity['temperature'] is not None:
                    body['temperature'] = identity['temperature']
            else:
                body = dict(model=self.config['model'], temperature=0, max_tokens=max_tokens,
                            messages=[dict(role='system', content=SYSTEM), dict(role='user', content=evidence_text)])
                if self.backend == 'tongji':
                    body.update(temperature=identity['temperature'], stream=False)
                else:
                    body['response_format'] = {'type':'json_object'}
            started=time.monotonic()
            if self.transport:
                response=self.transport(body)
            else:
                api_key=load_api_key(self.config)
                headers = {'Content-Type': 'application/json'}
                if self.backend == 'soleapi':
                    headers['User-Agent'] = 'MuGEL-AML/0.1'
                if api_key:
                    headers['Authorization'] = 'Bearer ' + api_key
                request = urllib.request.Request(self.endpoint, data=json.dumps(body).encode(), headers=headers)
                self.calls+=1  # Failed requests count against budget; never silently retry.
                with urllib.request.urlopen(request,timeout=self.config.get('timeout',90)) as r: response=json.load(r)
            if self.transport: self.calls+=1
            self.seconds+=time.monotonic()-started
            if self.backend == 'soleapi':
                content = None
                if response.get('status') == 'completed':
                    content = ''.join(part['text'] for item in response.get('output', [])
                                      if item.get('type') == 'message' and item.get('role') == 'assistant'
                                      for part in item.get('content', []) if part.get('type') == 'output_text')
            else:
                content=response['choices'][0]['message']['content']
            try: payload=json.loads(content)
            except (TypeError,json.JSONDecodeError): payload=None
            saved=dict(key=key,payload=payload,usage=response.get('usage',{}),model=response.get('model'),
                       response_id=response.get('id'),prompt_version=PROMPT_VERSION)
            temporary=path.with_suffix('.tmp'); temporary.write_text(json.dumps(saved,ensure_ascii=False),encoding='utf-8'); temporary.replace(path)
            for k,v in saved['usage'].items():
                if isinstance(v,(int,float)): self.usage[k]=self.usage.get(k,0)+v
        score,status=verify(saved['payload'],pack)
        if score is None: self.invalid+=1
        return score,dict(status=status,key=key,payload=saved['payload'],model=saved.get('model'))
    def stats(self):
        return dict(calls=self.calls,cache_hits=self.hits,invalid=self.invalid,usage=self.usage,seconds=self.seconds)
