"""post_install: copy the in-repo VoxCPM2 node pack into ComfyUI's custom_nodes."""
import shutil
import sys
from pathlib import Path

SRC = Path(__file__).resolve().parent / "nodes" / "osg_voxcpm2"
DST = Path("/comfyui/custom_nodes/osg_voxcpm2")


def main() -> int:
    if not SRC.is_dir():
        print(f"FATAL: node source missing: {SRC}", file=sys.stderr)
        return 1
    if DST.exists():
        shutil.rmtree(DST)
    shutil.copytree(SRC, DST)
    print(f"Installed {SRC.name} -> {DST}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
