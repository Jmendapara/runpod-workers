"""Verify the VoxCPM2 stack at build time. Non-zero exit fails the build."""
import os
import sys


def main() -> int:
    import torch
    import torchaudio
    import transformers
    from transformers import LlamaTokenizerFast, WhisperForConditionalGeneration, WhisperProcessor  # noqa: F401
    from voxcpm import VoxCPM  # noqa: F401
    from voxcpm.model.voxcpm2 import VoxCPM2Model

    # The node calls these with these names; a package bump that renames them must fail here.
    for name in ("from_local", "build_prompt_cache", "merge_prompt_cache", "generate_with_prompt_cache"):
        if not hasattr(VoxCPM2Model, name):
            print(f"FATAL: VoxCPM2Model.{name} is gone", file=sys.stderr)
            return 1

    root = "/comfyui/models/voxcpm2"
    for rel in ("VoxCPM2/config.json", "VoxCPM2/model.safetensors", "VoxCPM2/audiovae.pth", "VoxCPM2/tokenizer.json",
                "whisper-large-v3-turbo/config.json", "whisper-large-v3-turbo/model.safetensors"):
        if not os.path.isfile(os.path.join(root, rel)):
            print(f"FATAL: missing {root}/{rel}", file=sys.stderr)
            return 1
    LlamaTokenizerFast.from_pretrained(f"{root}/VoxCPM2")
    if not os.path.isfile("/comfyui/custom_nodes/osg_voxcpm2/__init__.py"):
        print("FATAL: osg_voxcpm2 node not installed", file=sys.stderr)
        return 1
    print("Verification OK: voxcpm importable, weights + node present")
    print(f"  torch={torch.__version__} CUDA={torch.version.cuda} torchaudio={torchaudio.__version__} transformers={transformers.__version__}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
