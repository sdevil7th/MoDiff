"""A read-only Accelerate weights map for verified, indexed BF16 shards."""
from collections.abc import Mapping
from pathlib import Path
from weakref import WeakValueDictionary


def _identity(path):
    stat = path.stat()
    return stat.st_dev, stat.st_ino, stat.st_size, stat.st_mtime_ns, stat.st_ctime_ns


class SafetensorsLeafMap(Mapping):
    """Validate headers eagerly and use pread only for the leaf being executed.

    The caller must first approve the snapshot paths and verify file digests.
    Accelerate owns device copies and may promote selected parameters to FP32.
    Source tensors, including any tied aliases, remain BF16.
    """

    def __init__(self, weights, paths, params, *, aliases=None, dtype=None):
        import torch
        from safetensors import safe_open

        self._weights = dict(weights)
        self._paths = {name: Path(path) for name, path in paths.items()}
        self._aliases = dict(aliases or {})
        self._ties = WeakValueDictionary()
        if dtype is not None and dtype != torch.bfloat16:
            raise ValueError('Only BF16 source weights are supported for leaf loading.')
        if (not weights or set(weights.values()) != paths.keys() or weights.keys() & self._aliases.keys()
                or weights.keys() | self._aliases.keys() != params.keys()
                or any(key not in weights or params[alias].shape != params[key].shape
                       for alias, key in self._aliases.items())):
            raise ValueError('Incomplete or inconsistent streamed component parameter set.')
        self._identities = {name: _identity(path) for name, path in self._paths.items()}
        self.disk_bytes = 0
        for name, path in self._paths.items():
            with safe_open(path, framework='pt', device='cpu', backend='pread') as shard:
                if set(shard.keys()) != {key for key, owner in weights.items() if owner == name}:
                    raise ValueError('Unexpected tensors in a streamed checkpoint shard.')
                for key in shard.keys():
                    header = shard.get_slice(key)
                    if tuple(header.get_shape()) != tuple(params[key].shape) or header.get_dtype() != 'BF16':
                        raise ValueError('Streamed tensor differs from its declared shape or precision.')
                    self.disk_bytes += params[key].numel() * 2
            self._check(name)

    def _check(self, name):
        if _identity(self._paths[name]) != self._identities[name]:
            raise RuntimeError('The verified checkpoint changed during streaming. Reload the model.')

    def __getitem__(self, key):
        from safetensors import safe_open

        source = self._aliases.get(key, key)
        name = self._weights[source]
        self._check(name)
        tied = self._ties.get(source)
        if tied is not None:
            return tied
        with safe_open(self._paths[name], framework='pt', device='cpu', backend='pread') as shard:
            self._check(name)
            value = shard.get_tensor(source)
        self._check(name)
        if source in self._aliases.values():
            self._ties[source] = value
        return value

    def __contains__(self, key):
        return key in self._weights or key in self._aliases

    def __len__(self):
        return len(self._weights) + len(self._aliases)

    def __iter__(self):
        yield from self._weights
        yield from self._aliases
