"""HTTP TLS configuration for mounted certificate directories."""

from __future__ import annotations

import os
import ssl
from pathlib import Path


def mounted_ca_context() -> ssl.SSLContext | bool:
    """Keep system roots and also accept ordinary PEM files in SSL_CERT_DIR."""
    directories = os.getenv("SSL_CERT_DIR")
    if not directories:
        return True  # Use HTTPX defaults, including SSL_CERT_FILE if set.

    context = ssl.create_default_context()
    for directory in directories.split(os.pathsep):
        if directory and (path := Path(directory)).is_dir():
            for cert in path.iterdir():
                if cert.suffix.lower() in {".crt", ".pem"} and cert.is_file():
                    context.load_verify_locations(cafile=str(cert))
    return context
