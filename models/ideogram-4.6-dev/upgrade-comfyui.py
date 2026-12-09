"""Move this image's ComfyUI to the first release with Ideogram 4.6 (v0.48.0), then check its nodes.

The shared base ships an older ComfyUI; other models keep it. Non-zero exit fails the build.
"""
import os
import subprocess
import sys

COMFY = "/comfyui"
TAG = "v0.48.0"
REPO = "https://github.com/Comfy-Org/ComfyUI.git"


def run(*args: str) -> None:
    print("+", " ".join(args), flush=True)
    subprocess.run(args, check=True)


def main() -> int:
    if not os.path.isdir(os.path.join(COMFY, ".git")):
        run("git", "-C", COMFY, "init", "-q")
        run("git", "-C", COMFY, "remote", "add", "origin", REPO)
    run("git", "-C", COMFY, "fetch", "-q", "--depth", "1", REPO, f"refs/tags/{TAG}")
    run("git", "-C", COMFY, "reset", "-q", "--hard", "FETCH_HEAD")
    run(sys.executable, "-m", "pip", "install", "-q", "--root-user-action=ignore", "-r", os.path.join(COMFY, "requirements.txt"))

    nodes = open(os.path.join(COMFY, "comfy_extras", "nodes_ideogram4.py"), encoding="utf-8").read()
    missing = [name for name in ("Ideogram46MagicPrompt", "Ideogram46Snapback") if name not in nodes]
    if missing:
        print(f"ComfyUI {TAG} is missing {missing}", file=sys.stderr)
        return 1
    version = open(os.path.join(COMFY, "comfyui_version.py"), encoding="utf-8").read().strip()
    print(f"ComfyUI upgraded: {version}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
