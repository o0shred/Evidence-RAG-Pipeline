"""Shared embedding models and query-embedding helpers.

Owns the process-wide FastEmbed dense and sparse (BM25) model singletons used
by retrieval, the article index, the semantic cache, and the data pipeline.
Keeping them here (rather than in ``data_pipeline.ingest``) means the API
server does not have to import the batch-ingestion module and its heavy
dependencies just to embed a query, and every consumer shares one copy of
each model instead of loading its own.
"""

# Environment/cache setup must run before FastEmbed and Hugging Face are
# imported so they pick up the project-local cache locations.
# ruff: noqa: E402

import logging
import os
import threading
from functools import lru_cache

_project_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

# Automatically inject CUDA, cuDNN, and ONNX Runtime DLL directories on Windows
if os.name == "nt":
    _site_pkgs = os.path.join(_project_root, ".venv", "Lib", "site-packages")
    _cuda_dirs = [
        os.path.join(_site_pkgs, "nvidia", "cudnn", "bin"),
        os.path.join(_site_pkgs, "nvidia", "cublas", "bin"),
        os.path.join(_site_pkgs, "onnxruntime", "capi"),
        r"C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v12.4\bin",
        os.environ.get("CUDA_PATH", ""),
        os.environ.get("CUDNN_PATH", ""),
    ]
    for _d in _cuda_dirs:
        if not _d:
            continue
        _bin_d = os.path.join(_d, "bin") if os.path.isdir(os.path.join(_d, "bin")) else _d
        if os.path.isdir(_bin_d):
            os.environ["PATH"] = _bin_d + os.pathsep + os.environ.get("PATH", "")
            try:
                os.add_dll_directory(_bin_d)
            except Exception:
                pass

# Cache directories (portable: uses env var or project-relative default)
cache_dir = os.environ.get("WIKIMIND_CACHE_DIR", os.path.join(_project_root, "data", "cache"))
os.makedirs(cache_dir, exist_ok=True)
os.environ.setdefault("HF_HOME", os.path.join(cache_dir, "huggingface"))
os.environ.setdefault("FASTEMBED_CACHE_PATH", os.path.join(cache_dir, "fastembed"))

from fastembed import SparseTextEmbedding, TextEmbedding

from backend.config import get_settings

logger = logging.getLogger(__name__)

_dense_model: TextEmbedding | None = None
_sparse_model: SparseTextEmbedding | None = None

# Guards lazy model construction: concurrent first requests must not each
# load their own copy of a model.
_init_lock = threading.Lock()


def get_dense_model() -> TextEmbedding:
    """Lazy initialize the dense embedding model."""
    global _dense_model
    if _dense_model is None:
        with _init_lock:
            if _dense_model is None:
                settings = get_settings()
                logger.info("Initializing dense embedding model: %s", settings.embedding_model)
                try:
                    _dense_model = TextEmbedding(
                        model_name=settings.embedding_model,
                        providers=["CUDAExecutionProvider", "CPUExecutionProvider"],
                    )
                except Exception as exc:
                    logger.warning("CUDA embedding provider unavailable (%s); using CPU.", exc)
                    _dense_model = TextEmbedding(
                        model_name=settings.embedding_model,
                        providers=["CPUExecutionProvider"],
                    )
    return _dense_model


def get_sparse_model() -> SparseTextEmbedding:
    """Lazy initialize the sparse BM25 embedding model."""
    global _sparse_model
    if _sparse_model is None:
        with _init_lock:
            if _sparse_model is None:
                logger.info("Initializing sparse embedding model: Qdrant/bm25")
                try:
                    _sparse_model = SparseTextEmbedding(
                        model_name="Qdrant/bm25",
                        providers=["CUDAExecutionProvider", "CPUExecutionProvider"],
                    )
                except Exception as exc:
                    logger.warning("CUDA sparse provider unavailable (%s); using CPU.", exc)
                    _sparse_model = SparseTextEmbedding(
                        model_name="Qdrant/bm25", providers=["CPUExecutionProvider"]
                    )
    return _sparse_model


# ---------------------------------------------------------------------------
# Query embeddings (memoized)
# ---------------------------------------------------------------------------
# One request embeds the same query text several times (article discovery,
# hybrid search, semantic-cache lookup and store). Memoizing the result turns
# the repeats into dictionary lookups. Results are immutable tuples so cached
# values cannot be mutated by a caller.


@lru_cache(maxsize=512)
def embed_query_dense(text: str) -> tuple[float, ...]:
    """Return the dense embedding for a query string. Blocking (CPU-bound)."""
    return tuple(next(iter(get_dense_model().embed([text]))).tolist())


@lru_cache(maxsize=512)
def embed_query_sparse(text: str) -> tuple[tuple[int, ...], tuple[float, ...]]:
    """Return ``(indices, values)`` of the sparse BM25 embedding. Blocking."""
    sparse = next(iter(get_sparse_model().embed([text])))
    return tuple(sparse.indices.tolist()), tuple(sparse.values.tolist())
