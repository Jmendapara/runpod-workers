#!/usr/bin/env python3
"""New krea-2-desirex image tag = an existing one + the krea-2-turbo LoRA layers (one file per layer), by reference.

Both apps let a Krea 2 LoRA run on DesireX too, so its image needs the files that are baked into krea-2-turbo (the
others are served from R2). Nothing is downloaded or rebuilt: Docker Hub mounts the layers from the krea-2-turbo
repository, so the files are byte-identical (Krea_Amateur_V4 is gone from Civitai and cannot be downloaded again).
A plain `build.sh krea-2-desirex` image has none of them: set DST_TAG to it and run this on top.

    python3 models/krea-2-desirex/add-krea-loras.py <new tag>          # dry run
    python3 models/krea-2-desirex/add-krea-loras.py <new tag> --push
"""
import base64, copy, datetime, hashlib, json, os, re, sys, urllib.request, urllib.error
NS = "jmendapara"
SRC, SRC_TAG = f"{NS}/krea-2-turbo-runpod-worker", "2026-12-05-1723-de77284"
DST, DST_TAG = f"{NS}/krea-2-desirex-runpod-worker", "2026-12-29-0754-daf21c4"
WANT = {40: "KNP_000003000", 41: "realism_engine_krea2_v3.1", 42: "Krea2MythP0rtr4itStyle", 43: "RealisticSnapshotKrea2",
        44: "MysticXXX_KREA2_v3", 46: "Krea_2_zidiusArt_Melancholy_v2", 47: "Krea_Amateur_V4", 49: "Verite_realism",
        50: "snofs_krea_v1_6", 51: "AltGirl_Krea2_V2"}
ACC = ",".join(["application/vnd.oci.image.index.v1+json", "application/vnd.docker.distribution.manifest.list.v2+json",
                "application/vnd.oci.image.manifest.v1+json", "application/vnd.docker.distribution.manifest.v2+json"])
push = "--push" in sys.argv
new_tag = sys.argv[1]
env = open(os.environ.get("ENV_FILE") or os.path.join(os.path.dirname(os.path.abspath(__file__)), "../../.env")).read() if push else ""
val = lambda k: re.search(rf"^(?:export )?{k}=(.*)$", env, re.M).group(1).strip().strip("\"'")
def token():
    q = f"https://auth.docker.io/token?service=registry.docker.io&scope=repository:{DST}:pull,push&scope=repository:{SRC}:pull"
    r = urllib.request.Request(q)
    if push: r.add_header("Authorization", "Basic " + base64.b64encode(f"{val('DOCKERHUB_USERNAME')}:{val('DOCKERHUB_TOKEN')}".encode()).decode())
    return json.load(urllib.request.urlopen(r))["token"]
TOK = token()
class NoAuthRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        n = super().redirect_request(req, fp, code, msg, headers, newurl)
        if n: n.headers.pop("Authorization", None)
        return n
op = urllib.request.build_opener(NoAuthRedirect)
def call(method, url, data=None, headers={}):
    if url.startswith("/"): url = "https://registry-1.docker.io" + url
    r = urllib.request.Request(url, data=data, method=method, headers={"Authorization": "Bearer " + TOK, "Accept": ACC, **headers})
    return op.open(r)
def image(repo, tag):
    r = call("GET", f"/v2/{repo}/manifests/{tag}"); m = json.load(r); t = r.headers["Content-Type"]
    if "manifests" in m:
        d = [x for x in m["manifests"] if x.get("platform", {}).get("architecture") == "amd64"][0]["digest"]
        r = call("GET", f"/v2/{repo}/manifests/{d}"); m = json.load(r); t = r.headers["Content-Type"]
    return m, t, json.load(call("GET", f"/v2/{repo}/blobs/{m['config']['digest']}"))
sm, _, sc = image(SRC, SRC_TAG); dm, dt, dc = image(DST, DST_TAG)
assert len(sm["layers"]) == len(sc["rootfs"]["diff_ids"]) and len(dm["layers"]) == len(dc["rootfs"]["diff_ids"])
cfg, man = copy.deepcopy(dc), copy.deepcopy(dm)
layer_type = dm["layers"][-1]["mediaType"]
now = datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
for i, name in WANT.items():
    l = sm["layers"][i]
    man["layers"].append({"mediaType": layer_type, "digest": l["digest"], "size": l["size"]})
    cfg["rootfs"]["diff_ids"].append(sc["rootfs"]["diff_ids"][i])
    cfg.setdefault("history", []).append({"created": now, "created_by": f"layer of {SRC}:{SRC_TAG}: /comfyui/models/loras/{name}.safetensors"})
cfg["created"] = now
blob = json.dumps(cfg, separators=(",", ":")).encode(); cd = "sha256:" + hashlib.sha256(blob).hexdigest()
man["config"] = {**man["config"], "digest": cd, "size": len(blob)}
body = json.dumps(man, separators=(",", ":")).encode()
print("manifest type", dt, "| layers", len(dm["layers"]), "->", len(man["layers"]), "| added GB", round(sum(sm["layers"][i]["size"] for i in WANT) / 1e9, 2))
if not push: sys.exit("dry run")
try: call("HEAD", f"/v2/{DST}/manifests/{new_tag}"); sys.exit("tag exists already")
except urllib.error.HTTPError as e: assert e.code == 404, e
for i, name in WANT.items():
    d = sm["layers"][i]["digest"]
    r = call("POST", f"/v2/{DST}/blobs/uploads/?mount={d}&from={SRC}", data=b"")
    assert r.status == 201, f"{name}: not mounted ({r.status})"
    print("mounted", name)
r = call("POST", f"/v2/{DST}/blobs/uploads/", data=b""); loc = r.headers["Location"]
r = call("PUT", loc + ("&" if "?" in loc else "?") + "digest=" + cd, data=blob, headers={"Content-Type": "application/octet-stream"}); assert r.status == 201
r = call("PUT", f"/v2/{DST}/manifests/{new_tag}", data=body, headers={"Content-Type": dt}); print("pushed", r.status, r.headers.get("Docker-Content-Digest"))
m, _, c = image(DST, new_tag); print("read back: layers", len(m["layers"]), "diff_ids", len(c["rootfs"]["diff_ids"]), f"\n{DST}:{new_tag}")
