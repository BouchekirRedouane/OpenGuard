
from __future__ import annotations

import hashlib
from typing import Tuple

from cryptography.exceptions import InvalidSignature
from cryptography.hazmat.primitives.asymmetric.ed25519 import (
    Ed25519PrivateKey,
    Ed25519PublicKey,
)
from cryptography.hazmat.primitives.serialization import (
    Encoding,
    NoEncryption,
    PrivateFormat,
    PublicFormat,
)

from ....utils.logging import OpenGuardLogger

_MODULE_TAG = {"module_tag": "AGENTGUARD-Crypto"}


# Key Generation
def generate_keypair() -> Tuple[str, str]:
    """
    Generate a fresh Ed25519 key pair.

    Returns
    -------
    (private_key_hex, public_key_hex)
        Both are lowercase hex strings.
        Private key raw bytes: 32 bytes → 64 hex chars.
        Public key raw bytes:  32 bytes → 64 hex chars.
    """
    private_key: Ed25519PrivateKey = Ed25519PrivateKey.generate()
    public_key: Ed25519PublicKey = private_key.public_key()

    private_bytes = private_key.private_bytes(
        encoding=Encoding.Raw,
        format=PrivateFormat.Raw,
        encryption_algorithm=NoEncryption(),
    )
    public_bytes = public_key.public_bytes(
        encoding=Encoding.Raw,
        format=PublicFormat.Raw,
    )
    return private_bytes.hex(), public_bytes.hex()


# Signing

def sign(private_key_hex: str, message: bytes) -> str:
    """
    Sign *message* with the Ed25519 private key.

    Parameters
    ----------
    private_key_hex : str
        64-character lowercase hex string.
    message : bytes
        Arbitrary bytes to sign.

    Returns
    -------
    str
        128-character lowercase hex string (64-byte Ed25519 signature).

    Raises
    ------
    ValueError
        If the private key hex is malformed.
    """
    try:
        raw = bytes.fromhex(private_key_hex)
    except ValueError as exc:
        raise ValueError(f"Malformed private key hex: {exc}") from exc

    private_key = Ed25519PrivateKey.from_private_bytes(raw)
    signature_bytes = private_key.sign(message)
    return signature_bytes.hex()


# Verification
def verify(public_key_hex: str, message: bytes, signature_hex: str) -> bool:
    """
    Verify an Ed25519 *signature* over *message* using *public_key_hex*.

    Returns
    -------
    bool
        True   signature is cryptographically valid.
        False  signature is invalid, key is malformed, or signature hex
                is malformed (never raises; logs the specific cause).
    """
    logger = OpenGuardLogger.get_logger()
    try:
        pub_bytes = bytes.fromhex(public_key_hex)
        sig_bytes = bytes.fromhex(signature_hex)
    except ValueError as exc:
        logger.warning(
                f"verify(): hex decode failed  %s", exc,
                extra=_MODULE_TAG,
            )
        return False

    try:
        public_key = Ed25519PublicKey.from_public_bytes(pub_bytes)
        public_key.verify(sig_bytes, message)
        return True
    except InvalidSignature:
        logger.warning(
                f"verify(): signature is invalid", 
                extra=_MODULE_TAG,
            )
        return False
    except Exception as exc:  # pragma: no cover
        logger.warning(
                f"verify(): unexpected error  %s", exc, 
                extra=_MODULE_TAG,
            )
        
        return False


# Fingerprinting
def fingerprint(public_key_hex: str) -> str:
    """
    Return a short, human-readable fingerprint of a public key.

    Implementation: SHA-256 of the raw public key bytes, first 8 bytes,
    formatted as colon-separated hex pairs (OpenSSH-style but truncated).

    Example: "a3:f7:2c:01:bb:d4:e9:c2"
    """
    raw = bytes.fromhex(public_key_hex)
    digest = hashlib.sha256(raw).digest()
    pairs = [f"{b:02x}" for b in digest[:8]]
    return ":".join(pairs)


# Utility: hash arbitrary content for logging
def content_hash(data: bytes) -> str:
    """Return hex-encoded SHA-256 of *data*."""
    return hashlib.sha256(data).hexdigest()
