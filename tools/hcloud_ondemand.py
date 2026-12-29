#!/usr/bin/env python3
"""Hetzner Cloud side of tools/remote-build.sh's on-demand build server.

remote-build.sh calls this to find, create and delete the build server. It is
not meant to be run by hand. Standard library only.

    hcloud_ondemand.py find          print the build server as KEY=VALUE lines (nothing if none)
    hcloud_ondemand.py ensure        reuse the build server or create one; print KEY=VALUE lines
    hcloud_ondemand.py delete [ID]   delete the build server (all of them without ID)

Environment:
    HCLOUD_TOKEN         Hetzner Cloud API token, read and write (required; never printed)
    HCLOUD_SERVER_TYPE   server type to create               (default cpx52)
    HCLOUD_LOCATION      locations to try, in order          (default hel1,fsn1,nbg1)
    HCLOUD_IMAGE         OS image                            (default ubuntu-24.04)
    RPW_SSH_KEY          private key used to log in; created if missing
    RPW_KNOWN_HOSTS      file that pins the server's SSH host key

How a new server is made safe to send build secrets to:
  * it is created with our public key and no root password, and password
    logins are switched off;
  * its SSH host key is generated here and handed over through cloud-init, so
    the first connection is already verified against RPW_KNOWN_HOSTS instead
    of trusting whatever answers on that address.
"""
import json
import os
import subprocess
import sys
import tempfile
import time
import urllib.error
import urllib.request
from datetime import datetime, timezone

API = "https://api.hetzner.cloud/v1"
LABEL = "rpw-build"          # every build server carries this label; nothing else does
TOKEN = os.environ.get("HCLOUD_TOKEN", "")
SERVER_TYPE = os.environ.get("HCLOUD_SERVER_TYPE") or "cpx52"
LOCATIONS = [x.strip() for x in (os.environ.get("HCLOUD_LOCATION") or "hel1,fsn1,nbg1").split(",") if x.strip()]
IMAGE = os.environ.get("HCLOUD_IMAGE") or "ubuntu-24.04"
SSH_KEY = os.path.expanduser(os.environ.get("RPW_SSH_KEY") or "~/.ssh/rpw_build_ed25519")
KNOWN_HOSTS = os.path.expanduser(os.environ.get("RPW_KNOWN_HOSTS") or "~/.ssh/rpw_build_known_hosts")


def log(msg):
    print(f"    {msg}", file=sys.stderr, flush=True)


def fail(msg, code=1):
    print(f"ERROR: {msg}", file=sys.stderr, flush=True)
    sys.exit(code)


class ApiError(Exception):
    def __init__(self, status, code, message):
        super().__init__(f"{message} ({code}, HTTP {status})")
        self.status, self.code, self.message = status, code, message


def api(method, path, body=None):
    req = urllib.request.Request(
        API + path,
        method=method,
        data=json.dumps(body).encode() if body is not None else None,
        headers={"Authorization": f"Bearer {TOKEN}", "Content-Type": "application/json"},
    )
    try:
        with urllib.request.urlopen(req, timeout=60) as resp:
            raw = resp.read()
            return json.loads(raw) if raw else {}
    except urllib.error.HTTPError as e:
        try:
            err = json.loads(e.read() or b"{}").get("error", {})
        except ValueError:
            err = {}
        raise ApiError(e.code, err.get("code", "unknown"), err.get("message", e.reason)) from None
    except urllib.error.URLError as e:
        fail(f"cannot reach the Hetzner Cloud API: {e.reason}")


def epoch(iso):
    return int(datetime.fromisoformat(iso.replace("Z", "+00:00")).astimezone(timezone.utc).timestamp())


def build_servers():
    servers = api("GET", f"/servers?label_selector={LABEL}&per_page=50").get("servers", [])
    return sorted(servers, key=lambda s: s["created"])


def emit(server, reused):
    created = epoch(server["created"])
    loc = (server.get("location") or (server.get("datacenter") or {}).get("location") or {}).get("name", "")
    fields = {
        "id": server["id"],
        "name": server["name"],
        "ip": (server["public_net"].get("ipv4") or {}).get("ip", ""),
        "status": server["status"],
        "type": server["server_type"]["name"],
        "location": loc,
        "created": created,
        "age_min": max(0, int(time.time()) - created) // 60,
        "reused": 1 if reused else 0,
    }
    for k, v in fields.items():
        print(f"{k}={v}")


def delete_server(server_id):
    try:
        api("DELETE", f"/servers/{server_id}")
    except ApiError as e:
        if e.status != 404:
            raise


def usable_server():
    """The running build server, if there is one. Powered-off ones are leftovers
    (the server stops itself when it cannot delete itself) and are deleted."""
    found = None
    for s in build_servers():
        if s["status"] == "off":
            log(f"deleting leftover powered-off build server {s['name']}")
            delete_server(s["id"])
        elif s["status"] in ("running", "initializing", "starting") and found is None:
            found = s
        elif found is not None:
            log(f"note: a second build server exists: {s['name']} ({s['status']}); remove it with: remote-build.sh destroy")
    return found


def ensure_login_key():
    """Make sure our key pair exists and its public half is in the project. Returns the key id."""
    os.makedirs(os.path.dirname(SSH_KEY), mode=0o700, exist_ok=True)
    if not os.path.exists(SSH_KEY):
        log(f"creating the build-server login key {SSH_KEY}")
        subprocess.run(["ssh-keygen", "-q", "-t", "ed25519", "-N", "", "-C", "runpod-workers-build", "-f", SSH_KEY], check=True)
    if not os.path.exists(SSH_KEY + ".pub"):
        pub = subprocess.run(["ssh-keygen", "-y", "-f", SSH_KEY], check=True, capture_output=True, text=True).stdout
        with open(SSH_KEY + ".pub", "w") as fh:
            fh.write(pub)
    kind, blob = open(SSH_KEY + ".pub").read().split()[:2]
    for k in api("GET", "/ssh_keys?per_page=50").get("ssh_keys", []):
        if k["public_key"].split()[:2] == [kind, blob]:
            return k["id"]
    name = f"runpod-workers-build-{blob[-8:].replace('/', '_').replace('+', '-')}"
    return api("POST", "/ssh_keys", {"name": name, "public_key": f"{kind} {blob}"})["ssh_key"]["id"]


def new_host_key():
    """A fresh SSH host key for the server: (private key text, public key line)."""
    with tempfile.TemporaryDirectory() as d:
        path = os.path.join(d, "host")
        subprocess.run(["ssh-keygen", "-q", "-t", "ed25519", "-N", "", "-C", "rpw-build-host", "-f", path], check=True)
        return open(path).read(), " ".join(open(path + ".pub").read().split()[:2])


def cloud_config(host_private, host_public):
    indented = "\n".join("    " + line for line in host_private.strip().splitlines())
    return f"""#cloud-config
ssh_pwauth: false
disable_root: false
ssh_deletekeys: true
ssh_genkeytypes: []
ssh_keys:
  ed25519_private: |
{indented}
  ed25519_public: {host_public}
write_files:
  - path: /etc/ssh/sshd_config.d/00-rpw-build.conf
    permissions: "0600"
    content: |
      PasswordAuthentication no
      KbdInteractiveAuthentication no
      PermitRootLogin prohibit-password
runcmd:
  # If remote-build.sh never arms the self-delete watchdog (it lost its
  # connection right after creating us), power off instead of idling.
  - systemd-run --quiet --unit=rpw-deadman --on-active=20min /bin/sh -c '[ -e /run/rpw/armed ] || poweroff'
  - systemctl disable --now apt-daily.timer apt-daily-upgrade.timer unattended-upgrades.service || true
  - DEBIAN_FRONTEND=noninteractive apt-get -o DPkg::Lock::Timeout=300 update -q
  - DEBIAN_FRONTEND=noninteractive apt-get -o DPkg::Lock::Timeout=300 install -y -q git curl python3-yaml python3-jsonschema
  - curl -fsSL https://get.docker.com | sh
"""


def create_server():
    key_id = ensure_login_key()
    host_private, host_public = new_host_key()
    body = {
        "name": "rpw-build-" + time.strftime("%Y%m%d-%H%M%S", time.gmtime()),
        "server_type": SERVER_TYPE,
        "image": IMAGE,
        "ssh_keys": [key_id],
        "labels": {LABEL: "1"},
        "user_data": cloud_config(host_private, host_public),
        "start_after_create": True,
        "public_net": {"enable_ipv4": True, "enable_ipv6": True},
    }
    server, last = None, None
    for loc in LOCATIONS:
        try:
            server = api("POST", "/servers", dict(body, location=loc))["server"]
            break
        except ApiError as e:
            last = e
            if e.code in ("resource_unavailable", "placement_error", "unsupported_error") or e.status in (412, 422):
                log(f"{SERVER_TYPE} cannot be created in {loc}: {e.message}; trying the next location")
                continue
            raise
    if server is None:
        fail(f"could not create a {SERVER_TYPE} in any of {', '.join(LOCATIONS)}: {last}")
    ip = server["public_net"]["ipv4"]["ip"]
    fd = os.open(KNOWN_HOSTS, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
    with os.fdopen(fd, "w") as fh:
        fh.write(f"{ip} {host_public}\n")
    return server


def wait_running(server):
    deadline = time.time() + 300
    while server["status"] != "running":
        if time.time() > deadline:
            fail(f"{server['name']} did not start within 5 minutes (status: {server['status']})")
        time.sleep(3)
        server = api("GET", f"/servers/{server['id']}")["server"]
    return server


def main():
    cmd = sys.argv[1] if len(sys.argv) > 1 else ""
    if not TOKEN:
        fail("HCLOUD_TOKEN is not set", 2)
    try:
        if cmd == "find":
            s = usable_server()
            if s:
                emit(s, True)
        elif cmd == "ensure":
            s = usable_server()
            reused = s is not None
            if s is None:
                s = create_server()
            emit(wait_running(s), reused)
        elif cmd == "delete":
            ids = sys.argv[2:] or [s["id"] for s in build_servers()]
            for i in ids:
                delete_server(i)
                print(f"deleted={i}")
        else:
            fail(f"unknown command '{cmd}' (find | ensure | delete)", 2)
    except ApiError as e:
        if e.status == 401:
            fail(f"the Hetzner Cloud API rejected HCLOUD_TOKEN: {e.message}")
        if e.code == "resource_limit_exceeded":
            fail(f"Hetzner refused to create a {SERVER_TYPE}: {e.message}. The account's limits are at "
                 "https://console.hetzner.com/limits; delete another server or set a smaller HCLOUD_SERVER_TYPE")
        fail(f"Hetzner Cloud API: {e}")


if __name__ == "__main__":
    main()
