"""NanoKVM web login for authenticated MJPEG captures."""

from __future__ import annotations

import base64
import hashlib
import json
import re
import secrets
from urllib.parse import quote

import httpx
from cryptography.hazmat.primitives import padding
from cryptography.hazmat.primitives.ciphers import Cipher, algorithms, modes

from app.config import NanoKvmConfig

SESSION_COOKIE = "nano-kvm-token"
MAX_FRAME_BYTES = 4 * 1024 * 1024
_COOKIE_VALUE = re.compile(r"[\x21\x23-\x2b\x2d-\x3a\x3c-\x5b\x5d-\x7e]+")


def encode_password(password: str) -> str:
    """Encode the password in the CryptoJS/OpenSSL format used by NanoKVM."""
    salt = secrets.token_bytes(8)
    block = b""
    key_and_iv = bytearray()
    for _ in range(3):
        block = hashlib.md5(block + b"nanokvm-sipeed-2024" + salt, usedforsecurity=False).digest()
        key_and_iv.extend(block)
    padder = padding.PKCS7(128).padder()
    plaintext = padder.update(password.encode()) + padder.finalize()
    encryptor = Cipher(algorithms.AES(key_and_iv[:32]), modes.CBC(key_and_iv[32:])).encryptor()
    ciphertext = encryptor.update(plaintext) + encryptor.finalize()
    return quote(base64.b64encode(b"Salted__" + salt + ciphertext).decode(), safe="")


async def login(client: httpx.AsyncClient, config: NanoKvmConfig, frame_url: str) -> None:
    password = config.password.get_secret_value()
    if config.login_mode == "encrypted":
        password = encode_password(password)
    client.cookies.delete(SESSION_COOKIE)
    async with client.stream(
        "POST", config.login_url, json={"username": config.username, "password": password}
    ) as response:
        response.raise_for_status()
        body = bytearray()
        async for chunk in response.aiter_bytes():
            if len(body) + len(chunk) > 64 * 1024:
                raise ValueError("NanoKVM login response exceeds 64 KiB")
            body.extend(chunk)

    try:
        reply = json.loads(body)
        code = reply["code"]
    except (UnicodeError, ValueError, TypeError, KeyError):
        raise ValueError("Invalid NanoKVM login response") from None
    if type(code) is not int or code != 0:
        raise ValueError("NanoKVM web login rejected")

    frame_request = httpx.Request("GET", frame_url)
    client.cookies.set_cookie_header(frame_request)
    cookies = frame_request.headers.get("cookie", "").split("; ")
    if any(cookie.startswith(f"{SESSION_COOKIE}=") and cookie.split("=", 1)[1] for cookie in cookies):
        return

    # Older firmware returns the token in the JSON payload.
    data = reply.get("data")
    token = data.get("token") if isinstance(data, dict) else None
    if isinstance(token, str) and token != "disabled" and _COOKIE_VALUE.fullmatch(token):
        client.cookies.set(SESSION_COOKIE, token, path=httpx.URL(frame_url).path)
        return
    raise ValueError("NanoKVM login returned no usable session cookie")
