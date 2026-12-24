"""Files with keys or password hashes, readable only by the user running the app."""

import os
import secrets
import sys
import uuid


def write_private_text(path, content):
    """Replace path atomically with a file that other system users cannot read."""
    temp_path = path.with_name(f".{path.name}.{uuid.uuid4().hex}.tmp")
    try:
        _create_private(temp_path, content)
        os.replace(temp_path, path)
    finally:
        temp_path.unlink(missing_ok=True)


def restrict_to_owner(path):
    """Remove other users' access to a file saved by an older version of the app."""
    try:
        path.chmod(0o600)
    except FileNotFoundError:
        pass
    except OSError as exc:
        print(f"Could not restrict access to {path}: {exc}", file=sys.stderr)


def load_or_create_secret(path):
    """Return the random secret in path, creating it once even if several workers start together."""
    if not path.exists():
        temp_path = path.with_name(f".{path.name}.{uuid.uuid4().hex}.tmp")
        try:
            _create_private(temp_path, secrets.token_hex(32))
            try:
                os.link(temp_path, path)  # Fails if another worker created it first.
            except FileExistsError:
                pass
        finally:
            temp_path.unlink(missing_ok=True)
    value = path.read_text(encoding="utf-8").strip()
    if not value:
        raise RuntimeError(f"{path} is empty. Delete it and restart to create a new secret.")
    return value


def _create_private(path, content):
    descriptor = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    with os.fdopen(descriptor, "w", encoding="utf-8") as handle:
        handle.write(content)
