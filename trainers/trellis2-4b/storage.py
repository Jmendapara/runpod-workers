"""Which bucket a job reads from and writes to. Pure Python (boto3 is imported on first use), so it is
unit-tested on a laptop.

Same contract as the ComfyUI workers (base/lib/r2.py): the endpoint's default bucket comes from the
BUCKET_* / R2_* env; BUCKET_PROFILES is a JSON allowlist of named targets and a job picks one with
input.bucket_profile, so one endpoint can serve several apps and environments. A job that names a profile
the endpoint does not list is refused: it must never fall back to another environment's bucket.
"""
from __future__ import annotations

import json
import os
from dataclasses import dataclass, field

PROFILES_ENV = "BUCKET_PROFILES"
PROFILE_KEYS = frozenset({"bucket", "input_bucket", "endpoint_url", "access_key_id", "secret_access_key"})


@dataclass(frozen=True)
class BucketTarget:
    endpoint_url: str
    access_key_id: str
    secret_access_key: str = field(repr=False)
    bucket: str = ""
    input_bucket: str = ""
    profile: str | None = None

    def describe(self) -> str:
        """Safe to log: no credentials."""
        return f"{f'profile {self.profile!r}' if self.profile else 'endpoint default'}: bucket={self.bucket}"


def _env(name: str) -> str:
    return (os.environ.get(name) or "").strip()


def load_profiles(raw: str | None = None) -> dict[str, dict]:
    """BUCKET_PROFILES as a dict ({} when unset). Anything malformed raises, so the worker refuses to boot."""
    raw = _env(PROFILES_ENV) if raw is None else raw
    if not raw or not raw.strip():
        return {}
    try:
        parsed = json.loads(raw)
    except json.JSONDecodeError as exc:
        raise ValueError(f"{PROFILES_ENV} is not valid JSON: {exc}") from None
    if not isinstance(parsed, dict):
        raise ValueError(f"{PROFILES_ENV} must be a JSON object of profile name to settings")
    for name, profile in parsed.items():
        if not name.strip() or not isinstance(profile, dict):
            raise ValueError(f"{PROFILES_ENV}[{name!r}] must be a named object")
        unknown = sorted(set(profile) - PROFILE_KEYS)
        if unknown:
            raise ValueError(f"{PROFILES_ENV}[{name!r}] has unknown keys: {unknown}")
        for key, value in profile.items():
            if value is not None and (not isinstance(value, str) or not value.strip()):
                raise ValueError(f"{PROFILES_ENV}[{name!r}].{key} must be a non-empty string when set")
        if not profile.get("bucket"):
            raise ValueError(f"{PROFILES_ENV}[{name!r}] needs a 'bucket'")
        if bool(profile.get("access_key_id")) != bool(profile.get("secret_access_key")):
            raise ValueError(f"{PROFILES_ENV}[{name!r}] must set both access_key_id and secret_access_key, or neither")
    return parsed


def resolve_target(profile_name: str | None) -> BucketTarget:
    """The bucket for a job. ValueError (safe to show the caller) when it cannot be resolved."""
    endpoint, access, secret = _env("BUCKET_ENDPOINT_URL"), _env("BUCKET_ACCESS_KEY_ID"), _env("BUCKET_SECRET_ACCESS_KEY")
    if profile_name is None:
        bucket = _env("R2_BUCKET_NAME")
        input_bucket = _env("R2_INPUT_BUCKET_NAME") or bucket
    else:
        profiles = load_profiles()
        profile = profiles.get(profile_name)
        if profile is None:
            raise ValueError(f"Unknown bucket_profile '{profile_name}'. This endpoint allows: {', '.join(sorted(profiles)) or 'none'}")
        endpoint = (profile.get("endpoint_url") or "").strip() or endpoint
        if profile.get("access_key_id"):
            access, secret = profile["access_key_id"].strip(), profile["secret_access_key"].strip()
        bucket = profile["bucket"].strip()
        input_bucket = (profile.get("input_bucket") or "").strip() or bucket
    missing = [n for n, v in (("endpoint URL", endpoint), ("access key id", access), ("secret access key", secret), ("bucket", bucket)) if not v]
    if missing:
        raise ValueError(f"R2 is not configured for {f'bucket_profile {profile_name!r}' if profile_name else 'this endpoint'} (missing {', '.join(missing)})")
    return BucketTarget(endpoint, access, secret, bucket, input_bucket, profile_name)


_clients: dict[BucketTarget, object] = {}


def client(target: BucketTarget):
    """One S3 client per target, kept for the life of the worker."""
    if target not in _clients:
        import boto3
        from botocore.config import Config

        _clients[target] = boto3.client(
            "s3",
            endpoint_url=target.endpoint_url,
            aws_access_key_id=target.access_key_id,
            aws_secret_access_key=target.secret_access_key,
            region_name="auto",
            config=Config(signature_version="s3v4", s3={"addressing_style": "path"}, retries={"max_attempts": 5, "mode": "standard"}),
        )
    return _clients[target]
