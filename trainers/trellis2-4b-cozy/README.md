# trellis2-4b-cozy

The CozyGPU desktop app's name for the TRELLIS.2-4B worker: built on OpenSourceGen's working `trainers/trellis2-4b` image
(see the Dockerfile: its compiled extensions and weights, with the CozyGPU worker files on top), built under its own name so the CozyGPU catalog pins
`cozygpu/trellis2-4b-cozy-runpod-worker:<tag>` like its other `-cozy` workers.

With no R2 variables set the handler runs in CozyGPU volume mode (`trainers/trellis2-4b/cozy.py`):
pictures arrive inline or on the network volume, outputs go back as base64 or volume keys.

    ./tools/remote-build.sh --namespace cozygpu -y start trellis2-4b-cozy
