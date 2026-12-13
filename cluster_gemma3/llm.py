"""Cliente común hacia el servidor Ollama del job.

Llama directo a la API nativa de Ollama (/api/chat) con httpx, que ya viene
instalado con el cliente `ollama`. Así funciona con cualquier versión del
cliente y permite apagar el "thinking" (Qwen 3.x, Gemma 4) con think=False.
No requiere openai ni API key.
"""
import os
import threading
import time
from typing import Dict, List, Optional, Tuple

import httpx

DEFAULT_HOST = os.getenv("LLM_HOST", os.getenv("OLLAMA_HOST", "http://127.0.0.1:11434"))
if not DEFAULT_HOST.startswith("http"):
    DEFAULT_HOST = "http://" + DEFAULT_HOST
DEFAULT_MODEL = os.getenv("LLM_MODEL", "gemma3:27b")
DEFAULT_NUM_CTX = int(os.getenv("OLLAMA_CONTEXT_LENGTH", "8192"))
DEFAULT_TIMEOUT = float(os.getenv("LLM_TIMEOUT", "900"))

_lock = threading.Lock()
_clients: Dict[str, httpx.Client] = {}


def parse_think(value) -> Optional[bool]:
    """'true'/'false' -> bool; vacío/'none'/None -> None (no se manda a Ollama)."""
    if value is None:
        return None
    v = str(value).strip().lower()
    if v in ("", "none", "default"):
        return None
    return v in ("1", "true", "yes", "on")


def get_client(host: str = DEFAULT_HOST) -> httpx.Client:
    with _lock:
        if host not in _clients:
            _clients[host] = httpx.Client(base_url=host, timeout=DEFAULT_TIMEOUT, trust_env=False)
        return _clients[host]


def chat(
    messages: List[Dict[str, str]],
    model: str = DEFAULT_MODEL,
    host: str = DEFAULT_HOST,
    temperature: float = 0.0,
    max_tokens: int = 1024,
    num_ctx: int = DEFAULT_NUM_CTX,
    think: Optional[bool] = None,
    retries: int = 3,
) -> Tuple[Optional[str], Optional[str]]:
    """Devuelve (texto, error). Reintenta con backoff exponencial."""
    client = get_client(host)
    payload = {
        "model": model,
        "messages": messages,
        "stream": False,
        "options": {
            "temperature": temperature,
            "num_predict": max_tokens,
            "num_ctx": num_ctx,  # evita que Ollama trunque el prompt del juez
        },
    }
    if think is not None:
        payload["think"] = think
    last_error = None
    for attempt in range(retries):
        try:
            r = client.post("/api/chat", json=payload)
            if r.status_code != 200:
                raise RuntimeError(f"HTTP {r.status_code}: {r.text[:300]}")
            content = (r.json().get("message") or {}).get("content") or ""
            if not content.strip():
                raise RuntimeError("respuesta vacía (¿se acabaron los tokens en el thinking?)")
            return content, None
        except Exception as exc:  # noqa: BLE001
            last_error = str(exc)
            if attempt < retries - 1:
                time.sleep(2 ** (attempt + 1))
    return None, last_error


try:  # tqdm es opcional
    from tqdm import tqdm as progress
except ImportError:  # pragma: no cover
    def progress(iterable, total=None, **_):
        total = total or (len(iterable) if hasattr(iterable, "__len__") else None)
        for i, item in enumerate(iterable, 1):
            if i == 1 or i % 10 == 0 or i == total:
                print(f"  {i}/{total}", flush=True)
            yield item
