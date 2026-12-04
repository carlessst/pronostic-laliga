"""Connectors de dades."""
from __future__ import annotations

import logging
import urllib.request
from pathlib import Path

log = logging.getLogger(__name__)


def download(url: str, dest: Path, timeout: int = 30) -> bool:
    """Descarrega `url` a `dest`. Retorna False (sense llançar) si falla."""
    try:
        req = urllib.request.Request(url, headers={"User-Agent": "laliga-predictor/0.1 (ús personal)"})
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            data = resp.read()
        if not data:
            return False
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_bytes(data)
        return True
    except Exception as exc:  # noqa: BLE001 - qualsevol error de xarxa és "font caiguda"
        log.warning("No s'ha pogut descarregar %s: %s", url, exc)
        return False
