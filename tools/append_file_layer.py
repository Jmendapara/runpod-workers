"""Read worker images on Docker Hub, and make a new tag = an existing image + one small layer.

No docker daemon and no pull of the big layers: only manifests, the image config and the one small
layer that holds /opt/worker/lib travel. `inspect` is anonymous (public images). `append` needs
DOCKERHUB_USERNAME / DOCKERHUB_TOKEN in the environment (never printed).
"""
import base64, gzip, hashlib, io, json, os, sys, tarfile, time, urllib.request, urllib.error

REG = 'https://registry-1.docker.io'
ACCEPT = ', '.join([
    'application/vnd.oci.image.index.v1+json', 'application/vnd.docker.distribution.manifest.list.v2+json',
    'application/vnd.oci.image.manifest.v1+json', 'application/vnd.docker.distribution.manifest.v2+json'])

def _req(url, method='GET', headers=None, data=None):
    req = urllib.request.Request(url, method=method, headers=headers or {}, data=data)
    try:
        with urllib.request.urlopen(req, timeout=120) as r:
            return r.status, dict(r.headers), r.read()
    except urllib.error.HTTPError as e:
        return e.code, dict(e.headers), e.read()

def token(repo, push=False):
    scope = f'repository:{repo}:pull' + (',push' if push else '')
    headers = {}
    if push:
        u, t = os.environ['DOCKERHUB_USERNAME'], os.environ['DOCKERHUB_TOKEN']
        headers['Authorization'] = 'Basic ' + base64.b64encode(f'{u}:{t}'.encode()).decode()
    st, _, body = _req(f'https://auth.docker.io/token?service=registry.docker.io&scope={scope}', headers=headers)
    if st != 200: raise SystemExit(f'token for {repo}: HTTP {st}')
    return json.loads(body)['token']

def manifest(repo, ref, tok):
    st, h, body = _req(f'{REG}/v2/{repo}/manifests/{ref}', headers={'Authorization': f'Bearer {tok}', 'Accept': ACCEPT})
    if st != 200: raise SystemExit(f'manifest {repo}:{ref}: HTTP {st} {body[:200]!r}')
    return h.get('Content-Type') or h.get('content-type'), body

def blob(repo, digest, tok):
    st, _, body = _req(f'{REG}/v2/{repo}/blobs/{digest}', headers={'Authorization': f'Bearer {tok}'})
    if st != 200: raise SystemExit(f'blob {digest}: HTTP {st}')
    if 'sha256:' + hashlib.sha256(body).hexdigest() != digest: raise SystemExit(f'blob {digest}: bytes do not match the digest')
    return body

def platform_manifest(repo, ref, tok):
    """The linux/amd64 image manifest behind a tag (the tag may be an index with attestations)."""
    ctype, body = manifest(repo, ref, tok)
    doc = json.loads(body)
    index = None
    if 'manifests' in doc:
        index = doc
        picks = [m for m in doc['manifests'] if (m.get('platform') or {}).get('os') == 'linux' and (m.get('platform') or {}).get('architecture') == 'amd64']
        if len(picks) != 1: raise SystemExit(f'{repo}:{ref}: {len(picks)} linux/amd64 manifests')
        ctype, body = manifest(repo, picks[0]['digest'], tok)
        doc = json.loads(body)
    return ctype, body, doc, index

def lib_layer(cfg, man):
    """Index of the layer made by `COPY base/lib /opt/worker/lib` (history lists empty layers too)."""
    i = -1; hits = []
    for h in cfg['history']:
        if h.get('empty_layer'): continue
        i += 1
        if '/opt/worker/lib' in (h.get('created_by') or ''): hits.append(i)
    if len(cfg['rootfs']['diff_ids']) != i + 1 or len(man['layers']) != i + 1: raise SystemExit('history and layers do not line up')
    return hits

def file_from_layer(layer_bytes, path):
    with tarfile.open(fileobj=io.BytesIO(layer_bytes), mode='r:*') as tf:
        for m in tf.getmembers():
            if m.name.lstrip('./') == path: return tf.extractfile(m).read(), m
    return None, None

def inspect(image):
    repo, tag = image.split(':')
    tok = token(repo)
    ctype, body, man, index = platform_manifest(repo, tag, tok)
    cfg = json.loads(blob(repo, man['config']['digest'], tok))
    hits = lib_layer(cfg, man)
    out = {'image': image, 'index': bool(index), 'manifestType': ctype, 'layers': len(man['layers']), 'layerTypes': sorted({l['mediaType'] for l in man['layers']}),
           'libLayers': hits, 'cmd': cfg['config'].get('Cmd'), 'entrypoint': cfg['config'].get('Entrypoint'), 'arch': cfg.get('architecture')}
    later = []
    for i in hits:
        data, member = file_from_layer(blob(repo, man['layers'][i]['digest'], tok), 'opt/worker/lib/collectors.py')
        if data is not None:
            out.update(collectorsSha=hashlib.sha256(data).hexdigest(), collectorsBytes=len(data), mode=oct(member.mode), uid=member.uid, gid=member.gid, layerIndex=i, layerSize=man['layers'][i]['size'])
            out['_collectors'] = data
    # a later small layer could carry the file again (it would win): look at every layer under 2 MB after the lib one
    for i, l in enumerate(man['layers']):
        if 'layerIndex' in out and i > out['layerIndex'] and l['size'] < 2_000_000:
            d, _ = file_from_layer(blob(repo, l['digest'], tok), 'opt/worker/lib/collectors.py')
            if d is not None: later.append(i)
    out['laterOverrides'] = later
    return out, (repo, tag, tok, ctype, man, cfg)

def make_layer(path, data, mode=0o600, mtime=None):
    """A one-file layer: (gzip bytes, sha256 of the gzip, sha256 of the plain tar)."""
    raw = io.BytesIO()
    with tarfile.open(fileobj=raw, mode='w', format=tarfile.PAX_FORMAT) as tf:
        ti = tarfile.TarInfo(path); ti.size = len(data); ti.mode = mode; ti.uid = ti.gid = 0; ti.uname = ti.gname = 'root'; ti.mtime = int(mtime or time.time())
        tf.addfile(ti, io.BytesIO(data))
    plain = raw.getvalue()
    gz = io.BytesIO()
    with gzip.GzipFile(fileobj=gz, mode='wb', mtime=0) as g: g.write(plain)
    packed = gz.getvalue()
    return packed, 'sha256:' + hashlib.sha256(packed).hexdigest(), 'sha256:' + hashlib.sha256(plain).hexdigest()

def push_blob(repo, data, digest, tok):
    st, _, _ = _req(f'{REG}/v2/{repo}/blobs/{digest}', method='HEAD', headers={'Authorization': f'Bearer {tok}'})
    if st == 200: return 'exists'
    st, h, body = _req(f'{REG}/v2/{repo}/blobs/uploads/', method='POST', headers={'Authorization': f'Bearer {tok}', 'Content-Length': '0'})
    if st != 202: raise SystemExit(f'start upload: HTTP {st} {body[:200]!r}')
    loc = h.get('Location') or h.get('location')
    if loc.startswith('/'): loc = REG + loc
    st, _, body = _req(loc + ('&' if '?' in loc else '?') + 'digest=' + digest, method='PUT', data=data,
                       headers={'Authorization': f'Bearer {tok}', 'Content-Type': 'application/octet-stream', 'Content-Length': str(len(data))})
    if st != 201: raise SystemExit(f'upload blob: HTTP {st} {body[:200]!r}')
    return 'uploaded'

def append(image, new_tag, path, data, created_by, dry=False):
    """new_tag = image + one layer holding `data` at `path`. Returns a summary."""
    info, (repo, tag, _tok, ctype, man, cfg) = inspect(image)
    packed, digest, diff_id = make_layer(path, data)
    layer_type = man['layers'][-1]['mediaType']
    if 'zstd' in layer_type: layer_type = layer_type.replace('zstd', 'gzip')
    if not layer_type.endswith('gzip'): raise SystemExit(f'unexpected layer type {layer_type}')
    cfg2 = json.loads(json.dumps(cfg))
    cfg2['rootfs']['diff_ids'].append(diff_id)
    cfg2['history'].append({'created': time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()), 'created_by': created_by, 'comment': f'appended to {image}'})
    cfg_bytes = json.dumps(cfg2, separators=(',', ':')).encode()
    cfg_digest = 'sha256:' + hashlib.sha256(cfg_bytes).hexdigest()
    man2 = json.loads(json.dumps(man))
    man2['config'] = {**man['config'], 'digest': cfg_digest, 'size': len(cfg_bytes)}
    man2['layers'].append({'mediaType': layer_type, 'digest': digest, 'size': len(packed)})
    man_bytes = json.dumps(man2, separators=(',', ':')).encode()
    summary = {'from': image, 'to': f'{repo}:{new_tag}', 'layers': len(man2['layers']), 'newLayer': digest, 'newLayerBytes': len(packed), 'manifest': 'sha256:' + hashlib.sha256(man_bytes).hexdigest()}
    if dry: return summary
    tok = token(repo, push=True)
    summary['layerBlob'] = push_blob(repo, packed, digest, tok)
    summary['configBlob'] = push_blob(repo, cfg_bytes, cfg_digest, tok)
    st, _, body = _req(f'{REG}/v2/{repo}/manifests/{new_tag}', method='PUT', data=man_bytes, headers={'Authorization': f'Bearer {tok}', 'Content-Type': ctype})
    if st not in (200, 201): raise SystemExit(f'put manifest {repo}:{new_tag}: HTTP {st} {body[:300]!r}')
    return summary

USAGE = '''usage:
  append_file_layer.py inspect <image:tag> [...]            what each image holds at /opt/worker/lib/collectors.py
  append_file_layer.py append <image:tag> <new tag> <path in image> <local file> [--dry]
append needs DOCKERHUB_USERNAME and DOCKERHUB_TOKEN in the environment.'''

if __name__ == '__main__':
    if len(sys.argv) < 3 or sys.argv[1] not in ('inspect', 'append'):
        raise SystemExit(USAGE)
    if sys.argv[1] == 'append':
        image, new_tag, path, local = sys.argv[2:6]
        with open(local, 'rb') as f:
            content = f.read()
        print(json.dumps(append(image, new_tag, path.lstrip('/'), content, f'COPY {os.path.basename(local)} /{path.lstrip("/")} # append_file_layer.py', dry='--dry' in sys.argv)))
    if sys.argv[1] == 'inspect':
        for image in sys.argv[2:]:
            info, _ = inspect(image)
            data = info.pop('_collectors', None)
            if data is not None and os.environ.get('SAVE_DIR'):
                open(os.path.join(os.environ['SAVE_DIR'], image.replace('/', '_').replace(':', '__') + '.collectors.py'), 'wb').write(data)
            print(json.dumps(info))
