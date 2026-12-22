"""Vector database management using FAISS with local and remote asset resolution."""

from pathlib import Path
from typing import List, Optional, Tuple, Union
import numpy as np
from article_curator.config.settings import settings
from article_curator.utils.logger import get_logger

logger = get_logger("retrieval.vector_store")


class VectorStoreError(Exception):
    """Base exception for vector store operations."""


class IndexNotFoundError(VectorStoreError):
    """Raised when the FAISS index file cannot be found."""


def find_local_file(filename: str, search_roots: Optional[List[Path]] = None) -> Path:
    """Search for a file across candidate root directories.

    Args:
        filename: Name of the file to search for.
        search_roots: Optional list of directory paths to inspect.

    Returns:
        Resolved absolute Path.

    Raises:
        FileNotFoundError: If the file is not found in any search root.
    """
    explicit = Path(filename)
    if explicit.is_absolute() and explicit.exists():
        return explicit

    roots = search_roots or settings.data_search_roots
    for root in roots:
        candidate = root / filename
        if candidate.exists() and candidate.is_file():
            logger.debug("Found local artifact %s at %s", filename, candidate)
            return candidate

    raise FileNotFoundError(f"Could not find artifact {filename} in search roots: {roots}")


def resolve_vector_asset(
    filename: str,
    allow_download: Optional[bool] = None,
    repo_id: Optional[str] = None,
    subdir: Optional[str] = None,
) -> Path:
    """Resolve an index or chunk file locally, or download from Hugging Face Hub if permitted.

    Args:
        filename: Name of the asset file.
        allow_download: Whether remote download is allowed if missing locally.
        repo_id: Hugging Face repo ID.
        subdir: Optional subdirectory inside the HF repo.

    Returns:
        Path to the local or downloaded file.

    Raises:
        IndexNotFoundError: If the asset cannot be found locally or remotely.
    """
    try:
        return find_local_file(filename)
    except FileNotFoundError:
        pass

    allow = (
        allow_download
        if allow_download is not None
        else settings.vector_db.allow_hf_assets_download
    )
    if not allow:
        raise IndexNotFoundError(
            f"Asset {filename} not found locally, and remote download is disabled."
        )

    target_repo = repo_id or settings.vector_db.hf_assets_repo_id
    if not target_repo:
        raise IndexNotFoundError(
            f"Asset {filename} not found locally and no Hugging Face repo ID configured."
        )

    logger.info("Attempting to download %s from Hugging Face repo %s", filename, target_repo)
    try:
        from huggingface_hub import hf_hub_download

        sub = (subdir or settings.vector_db.hf_assets_subdir).strip("/")
        candidate_paths = [f"{sub}/{filename}" if sub else filename, filename]

        for candidate in candidate_paths:
            try:
                downloaded = hf_hub_download(
                    repo_id=target_repo,
                    filename=candidate,
                    repo_type="model",
                )
                logger.info("Successfully downloaded %s to %s", candidate, downloaded)
                return Path(downloaded)
            except Exception as dl_err:
                logger.debug("Failed download candidate %s: %s", candidate, dl_err)

    except ImportError:
        logger.warning("huggingface_hub not installed; cannot download remote assets.")
    except Exception as exc:
        logger.error("Download failed for %s: %s", filename, exc)

    raise IndexNotFoundError(
        f"Could not resolve asset {filename} locally or from {target_repo}"
    )


class _NumpyFlatL2Index:
    """Lightweight in-memory pure NumPy L2 index fallback when faiss is not installed."""

    def __init__(self, d: int) -> None:
        self.d = d
        self._vectors = np.empty((0, d), dtype=np.float32)

    @property
    def ntotal(self) -> int:
        return self._vectors.shape[0]

    def add(self, x: np.ndarray) -> None:
        if x.ndim == 1:
            x = x.reshape(1, -1)
        self._vectors = np.vstack([self._vectors, x.astype(np.float32)])

    def search(self, x: np.ndarray, k: int) -> Tuple[np.ndarray, np.ndarray]:
        if x.ndim == 1:
            x = x.reshape(1, -1)
        if self.ntotal == 0:
            return np.empty((x.shape[0], 0), dtype=np.float32), np.empty((x.shape[0], 0), dtype=np.int64)
        k = max(1, min(k, self.ntotal))
        diff = self._vectors[np.newaxis, :, :] - x[:, np.newaxis, :]
        dist_sq = np.sum(diff ** 2, axis=2)
        indices = np.argsort(dist_sq, axis=1)[:, :k]
        distances = np.take_along_axis(dist_sq, indices, axis=1)
        return distances.astype(np.float32), indices.astype(np.int64)


class FaissVectorStore:
    """Wrapper around FAISS index operations with pure-numpy fallback."""

    def __init__(self, dimension: Optional[int] = None) -> None:
        self.dimension = dimension
        self.index = None

    @classmethod
    def create_l2(cls, dimension: int) -> "FaissVectorStore":
        """Create a new Flat L2 index with the given dimensionality.

        Args:
            dimension: Embedding vector dimension.

        Returns:
            FaissVectorStore instance.
        """
        store = cls(dimension=dimension)
        try:
            import faiss
            store.index = faiss.IndexFlatL2(dimension)
            logger.info("Created new FAISS IndexFlatL2 with dimension %d", dimension)
        except ImportError:
            logger.warning("FAISS not found; using pure-NumPy L2 index fallback.")
            store.index = _NumpyFlatL2Index(dimension)
        return store

    @classmethod
    def load(cls, file_path: Union[str, Path]) -> "FaissVectorStore":
        """Load an existing index from disk."""
        path = Path(file_path)
        if not path.exists():
            raise IndexNotFoundError(f"Index file does not exist: {path}")

        try:
            import faiss
            index = faiss.read_index(str(path))
            store = cls(dimension=index.d)
            store.index = index
            logger.info("Loaded FAISS index with %d vectors (dimension=%d)", index.ntotal, index.d)
            return store
        except ImportError:
            logger.warning("FAISS not found; attempting NumPy load fallback from %s", path)
            try:
                vectors = np.load(str(path))
                store = cls(dimension=vectors.shape[1])
                store.index = _NumpyFlatL2Index(vectors.shape[1])
                store.index.add(vectors)
                return store
            except Exception as exc:
                raise VectorStoreError(f"Failed to load index fallback: {exc}") from exc
        except Exception as exc:
            raise VectorStoreError(f"Failed to read FAISS index from {path}: {exc}") from exc

    def add(self, vectors: np.ndarray) -> None:
        """Add embedding vectors to the index.

        Args:
            vectors: 2D numpy array of vectors (float32).

        Raises:
            VectorStoreError: If the index is uninitialized or dimensions mismatch.
        """
        if self.index is None:
            raise VectorStoreError("Cannot add vectors to uninitialized FAISS index.")

        if vectors.size == 0:
            logger.warning("Attempted to add empty vector array to FAISS index.")
            return

        float_vectors = vectors.astype(np.float32)
        if float_vectors.ndim == 1:
            float_vectors = float_vectors.reshape(1, -1)

        if float_vectors.shape[1] != self.dimension:
            raise VectorStoreError(
                f"Vector dimension mismatch: expected {self.dimension}, got {float_vectors.shape[1]}"
            )

        self.index.add(float_vectors)
        logger.info("Added %d vectors to index. Total: %d", float_vectors.shape[0], self.total_vectors)

    def search(self, query_vector: np.ndarray, top_k: int = 5) -> Tuple[np.ndarray, np.ndarray]:
        """Search the index for the nearest neighbors to a query vector.

        Args:
            query_vector: 1D or 2D query vector (float32).
            top_k: Number of nearest neighbors to retrieve.

        Returns:
            Tuple of (distances_array, indices_array).

        Raises:
            VectorStoreError: If the index is uninitialized or search fails.
        """
        if self.index is None or self.index.ntotal == 0:
            logger.warning("FAISS search called on empty or uninitialized index.")
            return np.empty((1, 0), dtype=np.float32), np.empty((1, 0), dtype=np.int64)

        vec = query_vector.astype(np.float32)
        if vec.ndim == 1:
            vec = vec.reshape(1, -1)

        k = max(1, min(top_k, self.index.ntotal))
        distances, indices = self.index.search(vec, k)
        return distances, indices

    def save(self, file_path: Union[str, Path]) -> None:
        """Save the vector index to disk.

        Args:
            file_path: Destination path.
        """
        if self.index is None:
            raise VectorStoreError("Cannot save uninitialized vector index.")

        path = Path(file_path)
        path.parent.mkdir(parents=True, exist_ok=True)

        try:
            import faiss
            if hasattr(self.index, "_vectors"):
                # Converting numpy fallback to faiss index before saving if faiss is available
                idx = faiss.IndexFlatL2(self.dimension)
                idx.add(self.index._vectors)
                faiss.write_index(idx, str(path))
            else:
                faiss.write_index(self.index, str(path))
            logger.info("FAISS index saved to %s (%d vectors)", path, self.index.ntotal)
        except ImportError:
            if hasattr(self.index, "_vectors"):
                np.save(str(path), self.index._vectors)
                logger.info("NumPy vector index saved to %s (%d vectors)", path, self.index.ntotal)
            else:
                raise VectorStoreError("Cannot save FAISS index without faiss library.")

    @property
    def total_vectors(self) -> int:
        """Return the total number of vectors in the index."""
        return self.index.ntotal if self.index is not None else 0
