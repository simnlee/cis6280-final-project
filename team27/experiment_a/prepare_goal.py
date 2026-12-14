"""Rebuild goal.npz from a small, hash-checked subset of the course dataset."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
from pathlib import Path
import subprocess

import numpy as np

DATA = 'https://huggingface.co/datasets/YongYong/cis6280-stack-datasets-v2/resolve/main/'
RAW = 'bc-noise-4cube-20k/'
N = 240


def fetch(path, resource, digest, size, start=0):
    """Only request the specified byte range, even for the multi-GB tar shard."""
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix(path.suffix + '.part')
        subprocess.run(['curl', '-fsSL', '--retry', '4', '--max-time', '180',
                        '--range', f'{start}-{start+size-1}', '--max-filesize', str(size),
                        DATA + resource, '-o', str(tmp)], check=True)
        tmp.replace(path)
    if path.stat().st_size != size or hashlib.sha256(path.read_bytes()).hexdigest() != digest:
        raise ValueError(f'Unexpected dataset bytes for {path}. Check revision and range support.')
    return path


def train_records(cache, episodes):
    manifest = fetch(cache / 'm.part', RAW + 'manifest.json',
                     '547baaa48335084a793c6df44feab26436d774408e6d0ac256d97c948edd33ec', 2_000_001)
    text = manifest.read_text().split('"episodes": [', 1)[1].strip()
    offset = 0
    for episode in episodes:
        record, end = json.JSONDecoder().raw_decode(text)
        text = text[end:].lstrip(' \n,')
        assert record['episode_id'] == episode['episode_id'] and record['split'] == episode['split']
        if record['split'] == 'train':
            yield record, episode, offset + 3072
        # This shard has a directory entry followed by metadata and the remaining
        # members. Each header including PAX occupies 1536 bytes. Payloads align to 512.
        sizes = list(record['bytes'].values()) + [len((json.dumps(record, indent=2)+'\n').encode())]
        offset += 1536 * (1 + len(sizes)) + sum((s + 511) // 512 * 512 for s in sizes)


def prepare(cache, output):
    index_file = fetch(cache / 'index.json', 'derived/jepa-cache-4cube-20k/index.json',
                       'd46a8e9fdbf5c46c8ee6ec7acb4849bf115e91aa1d5d61e1869a87b31d45abf6', 5_592_495)
    index = json.loads(index_file.read_text())
    episodes = index['episodes']
    source = fetch(cache / 'latents.f16', 'derived/latents-smwm-c3/latents.f16',
                   '20063de887f4fdbf0eaaee91d5ed95fc3cba6f624f42953806af936c2af20a39', 38_000_001)
    latents = np.memmap(source, mode='r', dtype=np.float16, shape=(episodes[N]['start'], 192))

    def fourth_placement(job):
        record, episode, offset = job
        scene = record['scene_seed']
        path = fetch(cache / 'meta' / f'{scene}.json', RAW + 'episodes-00000-of-00040.tar',
                     record['sha256']['metadata'], record['bytes']['metadata'], offset)
        meta = json.loads(path.read_text())
        assert meta['episode_id'] == episode['episode_id'] and meta['split'] == 'train'
        steps = [v['step'] for v in meta['events']
                 if v['event'] == 'placement' and not v.get('unsettled')]
        if len(steps) >= 4:
            frame = (steps[3] + 4) // 5
            if frame < episode['length']:
                return scene, steps[3], episode['start'] + frame

    jobs = list(train_records(cache, episodes[:N]))
    with ThreadPoolExecutor(5) as pool:
        events = [event for event in pool.map(fourth_placement, jobs) if event is not None]
    assert len(jobs) == 193 and len(events) == 45
    scenes, steps, indices = np.asarray(events).T
    goal = latents[indices].astype(np.float32).mean(axis=0)
    output.parent.mkdir(parents=True, exist_ok=True)
    np.savez(output, goal=goal, source_scene=scenes, placement_step=steps, latent_index=indices,
             action_mean=np.asarray(index['action_mean'], np.float32),
             action_std=np.asarray(index['action_std'], np.float32))
    print(f'{len(events)} placement frames from {len(jobs)} train records → {output}')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--cache', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    prepare(args.cache, args.out)
