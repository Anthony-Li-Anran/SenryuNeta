"""Pure Python protocol: hashes, deadlines, document dedup and stopping rules."""
import hashlib
import json
import math
import re
import time
import unicodedata
import zlib
import heapq
from collections import Counter, defaultdict
from pathlib import Path


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(value, ensure_ascii=False, indent=2), encoding="utf-8")
    tmp.replace(path)


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def normalized(text):
    return re.sub(r"\W+", "", unicodedata.normalize("NFKC", text)).lower()


def shingles(text):
    text = normalized(text)
    return {text[i:i+5] for i in range(max(1, len(text)-4))}


class Deduplicator:
    """Bounded-memory LSH candidate search, followed by exact Jaccard.

    LSH may miss some near duplicates; report this limitation. Exact text
    duplicates are always rejected. Insert benchmarks before training data.
    """
    def __init__(self, threshold=0.8):
        self.threshold = threshold
        self.texts = []
        self.exact = set()
        self.index = defaultdict(list)

    def add(self, text):
        norm = normalized(text)
        if norm in self.exact:return False
        # Bottom-k hashed shingles approximate MinHash similarity.
        hashes = {zlib.crc32(norm[i:i+5].encode('utf-8'))
                  for i in range(max(1,len(norm)-4))}
        signature = heapq.nsmallest(64, hashes)
        candidates=set()
        for band in range(16):
            key=(band,tuple(signature[band*4:band*4+4]))
            if len(key[1])==4:candidates.update(self.index[key])
        for i in candidates:
            prior=self.texts[i]
            # Length ratio bounds Jaccard even before materializing shingles.
            if min(len(norm),len(prior))/max(len(norm),len(prior)) < self.threshold:
                continue
            a,b=shingles(norm),shingles(prior)
            if len(a & b)/len(a | b)>=self.threshold:return False
        i=len(self.texts)
        self.texts.append(norm);self.exact.add(norm)
        for band in range(16):
            key=(band,tuple(signature[band*4:band*4+4]))
            if len(key[1])==4:self.index[key].append(i)
        return True


class StopPolicy:
    def __init__(self, config, base_domain, base_general):
        self.c = config
        self.base_domain, self.base_general = base_domain, base_general
        self.best = base_domain
        self.plateau = self.passed = self.degraded = 0

    def observe(self, domain, general, step=0):
        if not all(math.isfinite(x) and x > 0 for x in [domain, general]):
            raise ValueError("Non-finite or invalid validation loss")
        r = (self.base_domain - domain) / self.base_domain
        g = (general - self.base_general) / self.base_general
        self.passed = self.passed + 1 if r >= self.c['domain_improvement'] and g <= self.c['general_degradation'] else 0
        self.degraded = self.degraded + 1 if g > self.c['general_degradation'] else 0
        if (self.best-domain)/self.best >= self.c['min_relative_improvement']:
            self.plateau = 0
            self.best = domain
        else:
            self.plateau += 1
        reason = None
        if self.degraded >= 2:
            reason = 'general_degradation'
        elif self.c.get('stop_on_validation_target', True) and self.passed >= 2:
            reason = 'validation_target'
        elif (self.c.get('stop_on_plateau', True) and step >= self.c.get('min_plateau_step', 0)
              and self.plateau >= self.c['patience']):
            reason = 'plateau'
        eligible = g <= self.c['general_degradation']
        if self.c.get('require_domain_validation_target', False):
            eligible = eligible and r >= self.c['domain_improvement']
        return {'R': r, 'G': g, 'eligible': eligible, 'stop': reason}


def check_deadline(deadline):
    if time.time() >= deadline:
        raise TimeoutError('Budget deadline reached; do not automatically restart')


def verify_manifest(directory):
    directory = Path(directory)
    m = read_json(directory / 'manifest.json')
    for filename, digest in m['files'].items():
        if sha256(directory / filename) != digest:
            raise ValueError(f'Artifact changed: {filename}')
    return m


def require_data_review(directory, manifest):
    config = manifest['config']
    if not config.get('require_data_quality_review'):
        return
    if 'quality_review.json' not in manifest['files']:
        raise ValueError('Frozen data requires a completed quality review')
    report = read_json(Path(directory) / 'quality_review.json')
    minimum = config['data_review_minimum']
    groups = config.get('data_review_groups')
    expected = groups or ('stage', 'long_stage', 'dialogue', 'general')
    if (report['status'] != 'passed'
            or report['sample_sha256'] != manifest['files']['review_samples.jsonl']
            or any(report['groups'][group]['rate'] < minimum for group in expected)
            or (groups and any(report['groups'][group]['reviewed'] != count for group, count in groups.items()))):
        raise ValueError('Data quality review did not meet the approved minimum')
