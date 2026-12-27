"""Fetch software and decrypt user-provided probe audio for the hosted runner."""
import base64
import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import urllib.request
import zipfile

ROOT = Path(__file__).resolve().parents[1]
REVISION = '11578f29d5e7d7630ffa613f850abe1dbcd6141b'


def download(url, destination, token=None):
    import requests
    headers = {'User-Agent': 'ML73952-MERT-preflight'}
    if token:
        headers.update(Authorization='Bearer '+token, Accept='application/octet-stream')
    with requests.get(url, headers=headers, stream=True, timeout=120) as response:
        response.raise_for_status()
        with destination.open('wb') as stream:
            for block in response.iter_content(chunk_size=1024*1024):
                stream.write(block)


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--synthetic', action='store_true')
    args=parser.parse_args()
    spec = json.loads((ROOT / ('results/teacher/preflight_provenance.json' if args.synthetic else 'runner_probe.json')).read_text())
    checksums = spec['files_sha256'] if args.synthetic else spec['model_sha256']
    folder = ROOT / 'data/mert95'
    folder.mkdir(parents=True, exist_ok=True)
    for name in ['config.json', 'preprocessor_config.json', 'configuration_MERT.py', 'modeling_MERT.py', 'pytorch_model.bin']:
        destination = folder / name
        download(f'https://huggingface.co/m-a-p/MERT-v1-95M/resolve/{REVISION}/{name}', destination)
        with destination.open('rb') as stream:
            digest = hashlib.file_digest(stream, 'sha256').hexdigest()
        if digest != checksums[name]:
            raise ValueError('Pinned software checksum mismatch: '+name)
    (folder / 'model_info.json').write_text(json.dumps({'sha':REVISION}), encoding='utf-8')
    if args.synthetic:
        subprocess.run([sys.executable,'-m','project.src.teacher_preflight','--synthetic',
                        '--output-dir',str(ROOT/'.runtime/mert_runner_results')],check=True)
        report=ROOT/'.runtime/mert_runner_results'
        machine={'github_run_id':os.environ.get('GITHUB_RUN_ID'),'github_sha':os.environ.get('GITHUB_SHA'),
                 'runner_os':os.environ.get('RUNNER_OS'),'logical_cpus':os.cpu_count(),
                 'disk_free_bytes':shutil.disk_usage(ROOT).free,'input_kind':'synthetic_noise_no_user_audio',
                 'full_extraction_started':False}
        (report/'runner.json').write_text(json.dumps(machine,indent=2),encoding='utf-8')
        print('Synthetic hosted preflight complete; no user audio transferred or processed.')
        return
    from nacl.secret import SecretBox
    encrypted = folder / 'probe.encrypted'
    download(spec['asset_api_url'], encrypted, os.environ.get('GITHUB_TOKEN'))
    os.environ.pop('GITHUB_TOKEN', None)
    content = encrypted.read_bytes()
    if hashlib.sha256(content).hexdigest() != spec['encrypted_sha256']:
        raise ValueError('Encrypted input checksum mismatch')
    key = base64.b64decode(os.environ.pop('PROJECT_MERT_PREFLIGHT_KEY'))
    plain = SecretBox(key).decrypt(content)
    if hashlib.sha256(plain).hexdigest() != spec['archive_sha256']:
        raise ValueError('Decrypted probe checksum mismatch')
    archive = folder / 'probe.zip'
    archive.write_bytes(plain)
    del plain, key, content
    with zipfile.ZipFile(archive) as source:
        expected = {f'fma_small/{i//1000:03d}/{i:06d}.mp3' for i in spec['track_ids']}
        if set(source.namelist()) != expected:
            raise ValueError('Probe must contain exactly the three specified training tracks')
    try:
        subprocess.run([sys.executable, '-m', 'project.src.teacher_preflight', '--archive', str(archive),
                        '--output-dir', str(ROOT / '.runtime/mert_runner_results')], check=True)
    finally:
        archive.unlink(missing_ok=True)
        encrypted.unlink(missing_ok=True)
    report = ROOT / '.runtime/mert_runner_results'
    machine = {'github_run_id':os.environ.get('GITHUB_RUN_ID'), 'github_sha':os.environ.get('GITHUB_SHA'),
               'runner_os':os.environ.get('RUNNER_OS'), 'logical_cpus':os.cpu_count(),
               'disk_free_bytes':shutil.disk_usage(ROOT).free,
               'input_tracks':spec['track_ids'], 'input_kind':'user_training_audio', 'full_extraction_started':False}
    (report / 'runner.json').write_text(json.dumps(machine, indent=2), encoding='utf-8')
    print('Hosted three-track preflight complete; no full extraction or model fitting.')


if __name__ == '__main__':
    main()
