# CozyGPU's TRELLIS.2-4B worker: OpenSourceGen's working image (its compiled CUDA extensions, Python packages and
# weights, unchanged) with the CozyGPU worker files on top (cozy.py and the volume-mode handler).
# A full rebuild of trainers/trellis2-4b (cozygpu/trellis2-4b-cozy-runpod-worker:2026-12-07-0316-3c31bc7) failed
# every job with "CUDA error: no kernel image is available for execution on the device", so this image reuses
# the build that runs on OpenSourceGen instead of compiling again.
ARG OSG_IMAGE=jmendapara/trellis2-4b-runpod-worker:2026-11-25-1020-d6f6f59
FROM ${OSG_IMAGE}
COPY trainers/trellis2-4b/*.py /app/worker/
