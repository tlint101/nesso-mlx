# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 nesso-mlx contributors
# Adapted from recursionpharma/nesso (Apache-2.0) for Apple MLX.

"""CCD (Chemical Component Dictionary) loader and lazy SQLite index.

Supports two storage backends with 100% identical RDKit Mol parity (atoms,
properties including ``name``/``alt_name``/``leaving_atom``/``PDB_NAME``,
bonds, stereochemistry, and all 3D conformers):

1. Upstream-compatible ``ccd.pkl`` (default ``.model/nesso/ccd.pkl``) with
   SHA-256 verification for the canonical file, security warnings on untrusted
   custom ``--ccd`` pickles, and explicit memory release (``release_ccd_dict`` /
   ``CCDStore.close``).
2. Optional lazy SQLite index (default ``.model/nesso/ccd.sqlite``) storing
   per-code RDKit binary blobs serialized with
   ``Chem.PropertyPickleOptions.AllProps``, keeping routine RSS around ~5 MB
   instead of ~1.2 GB for unpickling the full 49,744-entry pickle.
"""

from __future__ import annotations

import gc
import hashlib
import os
import pickle
import sqlite3
import threading
import warnings
from collections import OrderedDict
from collections.abc import Iterator, Mapping
from pathlib import Path
from types import TracebackType
from typing import Any, Self

import rdkit
from rdkit import Chem

# Ensure RDKit preserves atom/mol properties (notably `atom.GetProp("name")`,
# `alt_name`, `leaving_atom`, `PDB_NAME`) whenever Mol objects are pickled or
# serialized across threads/processes.
_PICKLE_ALL_PROPS: Any = (
    Chem.PropertyPickleOptions.AllProps if hasattr(Chem, "PropertyPickleOptions") else 0
)
if hasattr(Chem, "SetDefaultPickleProperties") and hasattr(
    Chem, "PropertyPickleOptions"
):
    Chem.SetDefaultPickleProperties(_PICKLE_ALL_PROPS)

# 20 canonical amino acids + UNK, matching upstream `nesso/data/inference.py`.
STANDARD_AA: tuple[str, ...] = (
    "ALA",
    "ARG",
    "ASN",
    "ASP",
    "CYS",
    "GLN",
    "GLU",
    "GLY",
    "HIS",
    "ILE",
    "LEU",
    "LYS",
    "MET",
    "PHE",
    "PRO",
    "SER",
    "THR",
    "TRP",
    "TYR",
    "VAL",
    "UNK",
)

DEFAULT_MODEL_DIR = Path(".model")
DEFAULT_CCD_FILENAME = "ccd.pkl"
DEFAULT_CCD_SQLITE_FILENAME = "ccd.sqlite"
DEFAULT_CCD_SHA256 = "7ed0ccd3903f19627926a5e41a5c0b5309c127a071cb9498dcae96926799ffd8"

SQLITE_SCHEMA_VERSION = "1"
_SHA256_CHUNK_BYTES = 1024 * 1024


def default_ccd_path(model_dir: Path | str = DEFAULT_MODEL_DIR) -> Path:
    """Return the default ``ccd.pkl`` location under ``model_dir``."""
    return Path(model_dir) / "nesso" / DEFAULT_CCD_FILENAME


def default_ccd_sqlite_path(model_dir: Path | str = DEFAULT_MODEL_DIR) -> Path:
    """Return the default lazy ``ccd.sqlite`` location under ``model_dir``."""
    return Path(model_dir) / "nesso" / DEFAULT_CCD_SQLITE_FILENAME


def compute_sha256(path: Path | str) -> str:
    """Stream-compute the lowercase hex SHA-256 digest of ``path``."""
    digest = hashlib.sha256()
    with Path(path).open("rb") as f:
        while chunk := f.read(_SHA256_CHUNK_BYTES):
            digest.update(chunk)
    return digest.hexdigest()


def verify_ccd_sha256(
    path: Path | str,
    expected_sha256: str = DEFAULT_CCD_SHA256,
) -> str:
    """Verify the SHA-256 digest of a CCD pickle before unpickling.

    Raises ``FileNotFoundError`` if missing and ``ValueError`` on digest
    mismatch. Returns the verified hex digest.
    """
    p = Path(path)
    if not p.is_file():
        msg = f"CCD pickle file not found: {p}"
        raise FileNotFoundError(msg)
    actual = compute_sha256(p)
    if actual.lower() != expected_sha256.lower():
        msg = (
            f"SHA-256 verification failed for {p}: "
            f"expected {expected_sha256}, got {actual}. "
            "Refusing to unpickle potentially corrupted or tampered file."
        )
        raise ValueError(msg)
    return actual


def warn_untrusted_pickle(path: Path | str, *, kind: str = "CCD") -> None:
    """Emit a security warning before calling ``pickle.load()`` on custom files."""
    warnings.warn(
        f"Loading custom {kind} pickle file {Path(path)!s} via Python pickle. "
        "Pickle files can execute arbitrary code when loaded; only load custom "
        f"{kind} pickles from trusted sources.",
        UserWarning,
        stacklevel=3,
    )


def serialize_mol(mol: Chem.Mol) -> bytes:
    """Serialize an RDKit ``Mol`` with ``PropertyPickleOptions.AllProps``."""
    return bytes(mol.ToBinary(_PICKLE_ALL_PROPS))


def deserialize_mol(blob: bytes) -> Chem.Mol:
    """Deserialize an RDKit ``Mol`` previously produced by :func:`serialize_mol`."""
    mol = Chem.Mol(blob)  # type: ignore[call-overload]
    if mol is None:
        msg = "Failed to deserialize RDKit Mol from SQLite binary blob"
        raise ValueError(msg)
    return mol


def load_ccd_mol_dict(
    path: Path | str | None = None,
    *,
    model_dir: Path | str = DEFAULT_MODEL_DIR,
    expected_sha256: str | None = None,
    verify_default_sha256: bool = True,
    warn_on_custom: bool = True,
) -> dict[str, Chem.Mol]:
    """Load ``dict[CCD_id, Chem.Mol]`` from ``ccd.pkl``.

    Parameters
    ----------
    path
        Path to a CCD pickle. Defaults to ``<model_dir>/nesso/ccd.pkl``.
    model_dir
        Model root directory used when ``path`` is ``None`` or to check whether
        ``path`` points to the canonical default ``ccd.pkl``.
    expected_sha256
        Optional explicit SHA-256 digest to enforce before unpickling.
    verify_default_sha256
        If ``True`` (default), enforce :data:`DEFAULT_CCD_SHA256` whenever the
        resolved path is the default ``<model_dir>/nesso/ccd.pkl``.
    warn_on_custom
        If ``True`` (default), emit a :class:`UserWarning` when unpickling a
        custom ``--ccd`` file without an explicit verified SHA-256.
    """
    default_path = default_ccd_path(model_dir)
    is_default = path is None
    resolved = default_path if path is None else Path(path)
    if not resolved.is_file():
        msg = f"CCD pickle file not found: {resolved}"
        raise FileNotFoundError(msg)

    if not is_default:
        try:
            is_default = resolved.resolve() == default_path.resolve()
        except OSError:
            is_default = False

    if expected_sha256 is not None:
        verify_ccd_sha256(resolved, expected_sha256)
    elif is_default and verify_default_sha256:
        verify_ccd_sha256(resolved, DEFAULT_CCD_SHA256)
    elif warn_on_custom:
        warn_untrusted_pickle(resolved, kind="CCD")

    with resolved.open("rb") as f:
        obj = pickle.load(f)

    if not isinstance(obj, dict):
        msg = f"Expected dict[str, Mol] in {resolved}, got {type(obj).__name__}"
        raise TypeError(msg)
    return obj


def release_ccd_dict(ccd_dict: dict[str, Chem.Mol] | None) -> None:
    """Explicitly clear an in-memory ``ccd.pkl`` dict and reclaim Python RSS."""
    if ccd_dict is not None:
        ccd_dict.clear()
    gc.collect()


def build_ccd_sqlite_index(
    ccd_pkl_path: Path | str | None = None,
    sqlite_path: Path | str | None = None,
    *,
    model_dir: Path | str = DEFAULT_MODEL_DIR,
    ccd_dict: Mapping[str, Chem.Mol] | None = None,
    overwrite: bool = False,
    expected_sha256: str | None = None,
    verify_default_sha256: bool = True,
    warn_on_custom: bool = True,
    batch_size: int = 2000,
) -> Path:
    """Build an atomic lazy SQLite index from ``ccd.pkl`` (or an in-memory dict).

    Every RDKit ``Mol`` is stored via ``mol.ToBinary(AllProps)`` so atom
    properties (``name``, ``alt_name``, ``leaving_atom``, ``_CIPRank``), mol
    properties (``PDB_NAME``), stereochemistry, and all 3D conformers survive
    round-tripping identically to ``ccd.pkl``.
    """
    dst = (
        default_ccd_sqlite_path(model_dir) if sqlite_path is None else Path(sqlite_path)
    )
    if dst.exists() and not overwrite:
        return dst

    dst.parent.mkdir(parents=True, exist_ok=True)
    owns_dict = False
    source_sha256 = ""
    loaded_dict: dict[str, Chem.Mol] | None = None

    if ccd_dict is None:
        src = (
            default_ccd_path(model_dir) if ccd_pkl_path is None else Path(ccd_pkl_path)
        )
        loaded_dict = load_ccd_mol_dict(
            src,
            model_dir=model_dir,
            expected_sha256=expected_sha256,
            verify_default_sha256=verify_default_sha256,
            warn_on_custom=warn_on_custom,
        )
        source_sha256 = (
            expected_sha256
            if expected_sha256 is not None
            else (
                DEFAULT_CCD_SHA256
                if verify_default_sha256
                and src.resolve() == default_ccd_path(model_dir).resolve()
                else compute_sha256(src)
            )
        )
        items_map: Mapping[str, Chem.Mol] = loaded_dict
        owns_dict = True
    else:
        items_map = ccd_dict

    tmp_path = dst.with_name(f".{dst.name}.{os.getpid()}.tmp")
    if tmp_path.exists():
        tmp_path.unlink()

    try:
        conn = sqlite3.connect(str(tmp_path))
        try:
            conn.execute("PRAGMA journal_mode = OFF")
            conn.execute("PRAGMA synchronous = OFF")
            conn.execute("PRAGMA temp_store = MEMORY")
            conn.execute(
                "CREATE TABLE metadata (key TEXT PRIMARY KEY, value TEXT NOT NULL)"
            )
            conn.execute(
                "CREATE TABLE components ("
                "code TEXT PRIMARY KEY, "
                "mol_blob BLOB NOT NULL"
                ")"
            )

            batch: list[tuple[str, bytes]] = []
            count = 0
            with conn:
                for code, mol in items_map.items():
                    if mol is None:
                        continue
                    batch.append((str(code), serialize_mol(mol)))
                    count += 1
                    if len(batch) >= batch_size:
                        conn.executemany(
                            "INSERT OR REPLACE INTO components (code, mol_blob) "
                            "VALUES (?, ?)",
                            batch,
                        )
                        batch.clear()
                if batch:
                    conn.executemany(
                        "INSERT OR REPLACE INTO components (code, mol_blob) "
                        "VALUES (?, ?)",
                        batch,
                    )
                    batch.clear()

                meta_rows = [
                    ("schema_version", SQLITE_SCHEMA_VERSION),
                    ("rdkit_version", str(rdkit.__version__)),
                    ("pickle_options", "AllProps"),
                    ("entry_count", str(count)),
                    ("source_sha256", source_sha256),
                ]
                conn.executemany(
                    "INSERT INTO metadata (key, value) VALUES (?, ?)",
                    meta_rows,
                )
        finally:
            conn.close()

        os.replace(tmp_path, dst)
    except Exception:
        if tmp_path.exists():
            tmp_path.unlink()
        raise
    finally:
        if owns_dict:
            release_ccd_dict(loaded_dict)

    return dst


def read_sqlite_metadata(sqlite_path: Path | str) -> dict[str, str]:
    """Read metadata key-value pairs from a ``ccd.sqlite`` index."""
    p = Path(sqlite_path)
    if not p.is_file():
        msg = f"CCD SQLite index not found: {p}"
        raise FileNotFoundError(msg)
    uri = f"file:{p.resolve()}?mode=ro"
    conn = sqlite3.connect(uri, uri=True)
    try:
        rows = conn.execute("SELECT key, value FROM metadata").fetchall()
    finally:
        conn.close()
    return {str(k): str(v) for k, v in rows}


def verify_ccd_sqlite_index(
    sqlite_path: Path | str,
    *,
    require_standard_aa: bool = True,
) -> dict[str, str]:
    """Validate integrity of a ``ccd.sqlite`` index and return its metadata."""
    meta = read_sqlite_metadata(sqlite_path)
    if meta.get("schema_version") != SQLITE_SCHEMA_VERSION:
        msg = (
            f"Unsupported ccd.sqlite schema_version={meta.get('schema_version')!r} "
            f"(expected {SQLITE_SCHEMA_VERSION!r})"
        )
        raise ValueError(msg)

    with CCDStore.from_sqlite(sqlite_path) as store:
        expected_count = int(meta.get("entry_count", "-1"))
        actual_count = len(store)
        if expected_count >= 0 and actual_count != expected_count:
            msg = (
                f"Corrupt ccd.sqlite: metadata entry_count={expected_count}, "
                f"actual row count={actual_count}"
            )
            raise ValueError(msg)

        if require_standard_aa:
            missing = [aa for aa in STANDARD_AA if aa not in store]
            if missing:
                msg = f"ccd.sqlite is missing standard amino acids: {missing}"
                raise ValueError(msg)
            # Smoke-check atom 'name' property on ALA
            ala = store["ALA"]
            if not any(a.HasProp("name") for a in ala.GetAtoms()):
                msg = "ccd.sqlite ALA atoms are missing 'name' property"
                raise ValueError(msg)
    return meta


class CCDStore(Mapping[str, Chem.Mol]):
    """Thread-safe ``Mapping[str, Chem.Mol]`` backed by ``ccd.sqlite`` or a dict.

    Returns fresh ``Chem.Mol`` copies on lookup so callers cannot mutate cached
    entries, and supports deterministic memory release via :meth:`close` or as
    a context manager.
    """

    def __init__(
        self,
        *,
        sqlite_path: Path | str | None = None,
        mol_dict: dict[str, Chem.Mol] | None = None,
        owns_dict: bool = False,
        cache_size: int = 256,
    ) -> None:
        if (sqlite_path is None) == (mol_dict is None):
            msg = "Provide exactly one of 'sqlite_path' or 'mol_dict'"
            raise ValueError(msg)

        self._lock = threading.RLock()
        self._closed = False
        self._owns_dict = owns_dict
        self._mol_dict: dict[str, Chem.Mol] | None = mol_dict
        self._sqlite_path: Path | None = (
            Path(sqlite_path) if sqlite_path is not None else None
        )
        self._conn: sqlite3.Connection | None = None
        self._cache: OrderedDict[str, Chem.Mol] = OrderedDict()
        self._cache_size = max(int(cache_size), 32)
        self._count: int | None = None

        if self._sqlite_path is not None:
            if not self._sqlite_path.is_file():
                msg = f"CCD SQLite index not found: {self._sqlite_path}"
                raise FileNotFoundError(msg)
            uri = f"file:{self._sqlite_path.resolve()}?mode=ro"
            self._conn = sqlite3.connect(uri, uri=True, check_same_thread=False)

    @classmethod
    def from_sqlite(
        cls,
        sqlite_path: Path | str | None = None,
        *,
        model_dir: Path | str = DEFAULT_MODEL_DIR,
        cache_size: int = 256,
    ) -> CCDStore:
        """Open a lazy read-only SQLite-backed :class:`CCDStore`."""
        path = (
            default_ccd_sqlite_path(model_dir)
            if sqlite_path is None
            else Path(sqlite_path)
        )
        return cls(sqlite_path=path, cache_size=cache_size)

    @classmethod
    def from_pickle(
        cls,
        ccd_path: Path | str | None = None,
        *,
        model_dir: Path | str = DEFAULT_MODEL_DIR,
        expected_sha256: str | None = None,
        verify_default_sha256: bool = True,
        warn_on_custom: bool = True,
    ) -> CCDStore:
        """Load ``ccd.pkl`` into an owned :class:`CCDStore`."""
        mol_dict = load_ccd_mol_dict(
            ccd_path,
            model_dir=model_dir,
            expected_sha256=expected_sha256,
            verify_default_sha256=verify_default_sha256,
            warn_on_custom=warn_on_custom,
        )
        return cls(mol_dict=mol_dict, owns_dict=True)

    @classmethod
    def from_dict(
        cls,
        mol_dict: dict[str, Chem.Mol],
        *,
        owns_dict: bool = False,
    ) -> CCDStore:
        """Wrap an existing in-memory ``dict[str, Chem.Mol]``."""
        return cls(mol_dict=mol_dict, owns_dict=owns_dict)

    @property
    def backend(self) -> str:
        """Return ``'sqlite'`` or ``'pickle'``."""
        return "sqlite" if self._conn is not None else "pickle"

    @property
    def is_closed(self) -> bool:
        return self._closed

    def _ensure_open(self) -> None:
        if self._closed:
            msg = "CCDStore is closed"
            raise RuntimeError(msg)

    def __getitem__(self, code: str) -> Chem.Mol:
        with self._lock:
            self._ensure_open()
            if self._mol_dict is not None:
                return Chem.Mol(self._mol_dict[code])

            assert self._conn is not None
            cached = self._cache.get(code)
            if cached is not None:
                self._cache.move_to_end(code)
                return Chem.Mol(cached)

            row = self._conn.execute(
                "SELECT mol_blob FROM components WHERE code = ?",
                (code,),
            ).fetchone()
            if row is None:
                raise KeyError(code)
            mol = deserialize_mol(row[0])
            self._cache[code] = mol
            if len(self._cache) > self._cache_size:
                # Evict oldest non-standard-AA entry first when possible.
                evicted = False
                for k in list(self._cache.keys()):
                    if k not in STANDARD_AA:
                        del self._cache[k]
                        evicted = True
                        break
                if not evicted:
                    self._cache.popitem(last=False)
            return Chem.Mol(mol)

    def __contains__(self, code: object) -> bool:
        if not isinstance(code, str):
            return False
        with self._lock:
            self._ensure_open()
            if self._mol_dict is not None:
                return code in self._mol_dict
            if code in self._cache:
                return True
            assert self._conn is not None
            row = self._conn.execute(
                "SELECT 1 FROM components WHERE code = ? LIMIT 1",
                (code,),
            ).fetchone()
            return row is not None

    def __iter__(self) -> Iterator[str]:
        with self._lock:
            self._ensure_open()
            if self._mol_dict is not None:
                keys = list(self._mol_dict.keys())
            else:
                assert self._conn is not None
                keys = [
                    str(r[0]) for r in self._conn.execute("SELECT code FROM components")
                ]
        return iter(keys)

    def __len__(self) -> int:
        with self._lock:
            self._ensure_open()
            if self._mol_dict is not None:
                return len(self._mol_dict)
            if self._count is None:
                assert self._conn is not None
                row = self._conn.execute("SELECT COUNT(*) FROM components").fetchone()
                self._count = int(row[0]) if row is not None else 0
            return self._count

    def load_standard_aa_mols(self) -> dict[str, Chem.Mol | None]:
        """Return fresh copies of the 21 standard amino acid RDKit mols."""
        return {aa: self.get(aa) for aa in STANDARD_AA}

    def close(self) -> None:
        """Close the SQLite connection or release owned pickle memory."""
        with self._lock:
            if self._closed:
                return
            self._closed = True
            self._cache.clear()
            if self._conn is not None:
                self._conn.close()
                self._conn = None
            if self._mol_dict is not None:
                if self._owns_dict:
                    release_ccd_dict(self._mol_dict)
                self._mol_dict = None

    def __enter__(self) -> Self:
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        tb: TracebackType | None,
    ) -> None:
        self.close()


def open_ccd(
    ccd_path: Path | str | None = None,
    *,
    model_dir: Path | str = DEFAULT_MODEL_DIR,
    sqlite_path: Path | str | None = None,
    prefer_sqlite: bool = True,
    auto_build_sqlite: bool = False,
    expected_sha256: str | None = None,
    verify_default_sha256: bool = True,
    warn_on_custom: bool = True,
    cache_size: int = 256,
) -> CCDStore:
    """Open a :class:`CCDStore` from SQLite or ``ccd.pkl``.

    Resolution order:
    1. If ``ccd_path`` ends with ``.sqlite`` / ``.db``, open directly as SQLite.
    2. If ``ccd_path`` is ``None`` and ``prefer_sqlite`` is ``True``:
       - If ``sqlite_path`` (default ``<model_dir>/nesso/ccd.sqlite``) exists,
         open it lazily (~5 MB RSS).
       - Else if ``auto_build_sqlite`` is ``True``, build ``ccd.sqlite`` from
         ``<model_dir>/nesso/ccd.pkl``, release the pickle dict, and open
         ``ccd.sqlite``.
    3. Otherwise load ``ccd_path`` (or ``<model_dir>/nesso/ccd.pkl``) as a
       pickle-backed :class:`CCDStore`.
    """
    if ccd_path is not None:
        p = Path(ccd_path)
        if p.suffix.lower() in (".sqlite", ".sqlite3", ".db"):
            return CCDStore.from_sqlite(p, cache_size=cache_size)
        return CCDStore.from_pickle(
            p,
            model_dir=model_dir,
            expected_sha256=expected_sha256,
            verify_default_sha256=verify_default_sha256,
            warn_on_custom=warn_on_custom,
        )

    idx_path = (
        default_ccd_sqlite_path(model_dir) if sqlite_path is None else Path(sqlite_path)
    )
    if prefer_sqlite and idx_path.is_file():
        return CCDStore.from_sqlite(idx_path, cache_size=cache_size)

    if prefer_sqlite and auto_build_sqlite:
        build_ccd_sqlite_index(
            ccd_pkl_path=default_ccd_path(model_dir),
            sqlite_path=idx_path,
            model_dir=model_dir,
            expected_sha256=expected_sha256,
            verify_default_sha256=verify_default_sha256,
            warn_on_custom=warn_on_custom,
        )
        return CCDStore.from_sqlite(idx_path, cache_size=cache_size)

    return CCDStore.from_pickle(
        None,
        model_dir=model_dir,
        expected_sha256=expected_sha256,
        verify_default_sha256=verify_default_sha256,
        warn_on_custom=warn_on_custom,
    )


def load_standard_aa_mols(
    ccd: Mapping[str, Chem.Mol] | Path | str | None = None,
    *,
    model_dir: Path | str = DEFAULT_MODEL_DIR,
    prefer_sqlite: bool = True,
    warn_on_custom: bool = True,
) -> dict[str, Chem.Mol | None]:
    """Load the 21 standard amino acid RDKit mols from a CCD mapping or path.

    If ``ccd`` is ``None`` and no default CCD file is requested (matching
    upstream ``load_standard_aa_mols(None)``), returns ``{aa: None, ...}``; pass
    a path or mapping (or ``CCDStore``) to populate them.
    """
    if ccd is None:
        return {aa: None for aa in STANDARD_AA}
    if isinstance(ccd, CCDStore):
        return ccd.load_standard_aa_mols()
    if isinstance(ccd, Mapping):
        return {
            aa: (Chem.Mol(ccd[aa]) if ccd.get(aa) is not None else None)
            for aa in STANDARD_AA
        }

    with open_ccd(
        ccd,
        model_dir=model_dir,
        prefer_sqlite=prefer_sqlite,
        warn_on_custom=warn_on_custom,
    ) as store:
        return store.load_standard_aa_mols()
