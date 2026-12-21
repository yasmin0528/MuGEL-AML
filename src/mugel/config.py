"""JSON configuration with relative inheritance and environment substitution."""
import json
import os
from pathlib import Path
import re


def merge(base, override):
    result = dict(base)
    for key, value in override.items():
        old = result.get(key)
        result[key] = merge(old, value) if isinstance(old, dict) and isinstance(value, dict) else value
    return result


def load_config(path, seen=()):
    path = Path(path).resolve()
    if path in seen:
        raise ValueError(f'Configuration inheritance cycle: {path}')
    c = json.loads(path.read_text(encoding='utf-8-sig'))
    if not isinstance(c, dict):
        raise ValueError('Expected a JSON object')
    parents = c.pop('extends', [])
    if isinstance(parents, str):
        parents = [parents]
    base = {}
    for parent in parents:
        base = merge(base, load_config(path.parent/parent, (*seen, path)))
    return merge(base, c)


def resolve(config):
    if isinstance(config, dict):
        if any(key.lower() in ('api_key', 'access_token', 'password') for key in config):
            raise ValueError('Use an environment variable name or a local key file for credentials')
        return {key:resolve(value) for key,value in config.items()}
    if isinstance(config, list):
        return [resolve(value) for value in config]
    if isinstance(config, str):
        def expand(match):
            value = os.environ.get(match[1])
            if not value:
                raise ValueError(f'Missing configuration environment variable {match[1]}')
            return value
        return re.sub(r'\$\{([A-Za-z_][A-Za-z_0-9]*)\}', expand, config)
    return config


def validate(config, command):
    required = {'prepare': ('dataset', 'raw_root', 'processed_root'),
                'validate': ('dataset', 'data_dir', 'validation_dir'),
                'train': ('data_dir', 'run_dir'), 'evaluate': (), 'semantic': ('run_dir',)}[command]
    if missing := [key for key in required if not config.get(key)]:
        raise ValueError(f'{command} missing configuration fields: {", ".join(missing)}')
    if command == 'train':
        for key in ('epochs', 'batch_size', 'threads', 'timeout', 'early_stopping_patience'):
            if key in config and (not isinstance(config[key], int) or config[key] < 1):
                raise ValueError(f'{key} must be a positive integer')
    return config
