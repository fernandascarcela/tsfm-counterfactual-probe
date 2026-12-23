"""On-disk cache of ABIDES seed-replay pairs, one file per seed.

A pair is the expensive and deterministic part of an ABIDES episode: two kernel runs at
one seed, binned to bars (:func:`dotime_market.data.abides_builder.run_metaorder_pair`).
Everything after it is cheap. Standardization, the hard or soft encoding and the query
draw happen in ``abides_episode`` and stay out of the cache, so one stored pair serves
every encoding and every suite that contains its seed.

Layout::

    <cache_dir>/<key digest>/config.json       what the digest stands for, for a reader
    <cache_dir>/<key digest>/seed_<seed>.npz   the two binned runs and their own metadata

The key is the simulation request with every default filled in. A request that spells
out a default therefore finds the same entry as one that omits it, and a changed default
opens a new directory instead of reusing pairs it no longer describes. Every entry
repeats its key and its seed, and :func:`load_pair` refuses an entry that does not match
the request, so a moved or renamed file cannot pass for another seed or configuration.

This module does not know the simulator. It needs numpy and the standard library only,
which is what lets a machine without ABIDES read a cache that another machine filled.
The decisions that need the simulator live in ``abides_builder``: what goes into the
key, and whether a stored pair still equals a fresh run.
"""

from __future__ import annotations

import hashlib
import json
import operator
import os
import uuid
import zipfile
from pathlib import Path
from typing import Any, Callable, Optional

import numpy as np

__all__ = [
    "FORMAT_VERSION",
    "RUN_ARRAYS",
    "RUN_SCALARS",
    "StaleCacheError",
    "canonical",
    "differing_fields",
    "entry_path",
    "key_digest",
    "load_pair",
    "store_pair",
]

# Part of the key digest: a change of the file layout below must open new directories
# instead of letting old files be parsed as the new layout.
FORMAT_VERSION = 1

# The fields of one binned run, exactly as ``abides_builder._run_and_bin`` returns them.
# store_pair refuses any other set, so a field added to the builder cannot be dropped
# from the cache without anyone noticing.
RUN_ARRAYS = ("times", "mid", "flow", "volume")
RUN_SCALARS = ("submitted", "onset_bar", "end_bar")
_RUNS = ("obs", "int")


class StaleCacheError(RuntimeError):
    """A stored pair no longer equals a fresh simulation of the same request.

    Raised by ``abides_builder`` when it simulates a cached seed again and gets other
    values. The simulator, the builder or the numerical stack changed after the cache was
    filled, so none of its entries can be trusted as ground truth any more.

    Args:
        *args: The message, which names the seed, the entry, the differing fields and
            what wrote the entry.
    """


def canonical(value: Any) -> Any:
    """Reduce a request to plain JSON types, so that equal requests get equal keys.

    Tuples and lists become lists and numpy scalars become Python scalars. Without this
    an execution window passed as a tuple and the same window read back from JSON as a
    list would count as two different requests.

    Args:
        value: A scalar, ``None``, a string, or lists, tuples and dicts of those.

    Returns:
        The same content built from ``None``, bool, int, float, str, list and dict.

    Raises:
        TypeError: If the value holds a type that has no stable JSON form.
    """
    if value is None or isinstance(value, (bool, str)):
        return value
    if isinstance(value, np.bool_):
        return bool(value)
    if isinstance(value, (int, np.integer)):
        return int(value)
    if isinstance(value, (float, np.floating)):
        return float(value)
    if isinstance(value, (list, tuple)):
        return [canonical(item) for item in value]
    if isinstance(value, dict):
        return {str(name): canonical(item) for name, item in value.items()}
    raise TypeError(f"cannot use a {type(value).__name__} in a cache key: {value!r}")


def key_digest(key: dict) -> str:
    """Name the directory that holds every seed of one request.

    Args:
        key: The request without its seed, as ``abides_builder`` builds it.

    Returns:
        Sixteen hexadecimal characters of the SHA-256 of the canonical key.

    Raises:
        TypeError: If the key holds a type :func:`canonical` rejects.
        ValueError: If the key holds a NaN or an infinite number. Such a value never
            equals itself, so the entry could not be matched to its request again.
    """
    text = json.dumps({"format": FORMAT_VERSION, "key": canonical(key)}, sort_keys=True,
                      separators=(",", ":"), allow_nan=False)
    return hashlib.sha256(text.encode()).hexdigest()[:16]


def entry_path(cache_dir: str | os.PathLike, key: dict, seed: int) -> Path:
    """Locate the file of one seed.

    Args:
        cache_dir: Root of the cache.
        key: The request without its seed.
        seed: Simulation seed.

    Returns:
        ``<cache_dir>/<key digest>/seed_<seed>.npz``. The file need not exist.

    Raises:
        TypeError: If the seed is not an integer or the key cannot be canonicalized.
        ValueError: If the key holds a NaN or an infinite number.
    """
    return Path(cache_dir) / key_digest(key) / f"seed_{operator.index(seed)}.npz"


def _atomic_write(path: Path, write: Callable[[Any], Any]) -> None:
    """Write a file so that no reader ever sees part of it.

    Args:
        path: Final location.
        write: Called with a binary file handle and expected to write the whole content.

    Returns:
        None.

    Raises:
        OSError: If the directory is not writable. Whatever ``write`` raises passes
            through, after the partial file is removed.
    """
    # Fill jobs get killed, and several jobs may fill one cache at once. A name unique to
    # this writer keeps two jobs out of each other's half-written file, and os.replace
    # swaps the finished file in atomically, so a later run finds either no entry or a
    # complete one, never a truncated one.
    tmp = path.with_name(f".{path.name}.{os.getpid()}.{uuid.uuid4().hex[:8]}.tmp")
    try:
        with open(tmp, "xb") as handle:
            write(handle)
        os.replace(tmp, path)
    except BaseException:
        tmp.unlink(missing_ok=True)
        raise


def store_pair(cache_dir: str | os.PathLike, key: dict, seed: int, obs: dict, intv: dict,
               provenance: Optional[dict] = None) -> Path:
    """Store the two binned runs of one seed.

    Args:
        cache_dir: Root of the cache. Created if missing.
        key: The request without its seed.
        seed: Simulation seed.
        obs: Binned run without the metaorder, with exactly the fields in
            ``RUN_ARRAYS`` and ``RUN_SCALARS``.
        intv: Binned run with the metaorder, same fields.
        provenance: What produced the pair, stored for diagnosis only. It is not part of
            the key, because a machine that only reads the cache cannot recompute it.

    Returns:
        Path of the written entry.

    Raises:
        ValueError: If a run has other fields than the cache knows, or the key or the
            provenance holds a NaN or an infinite number.
        TypeError: If an array has an object dtype, a scalar is not an integer, or the
            key or provenance cannot be canonicalized.
        OSError: If the cache directory is not writable.
    """
    path = entry_path(cache_dir, key, seed)
    arrays: dict[str, np.ndarray] = {}
    for tag, run in zip(_RUNS, (obs, intv)):
        if set(run) != set(RUN_ARRAYS) | set(RUN_SCALARS):
            raise ValueError(
                f"the {tag} run has fields {sorted(run)}, the cache stores "
                f"{sorted(RUN_ARRAYS + RUN_SCALARS)}. Extend the cache schema and bump "
                "FORMAT_VERSION before storing a different run layout."
            )
        for name in RUN_ARRAYS:
            array = np.asarray(run[name])
            # Entries are read with allow_pickle=False, so an object array would be
            # written as a pickle that no later run could load. Fail at the source.
            if array.dtype.hasobject:
                raise TypeError(f"{tag}.{name} has an object dtype and cannot be cached")
            arrays[f"{tag}_{name}"] = array
        for name in RUN_SCALARS:
            arrays[f"{tag}_{name}"] = np.asarray(operator.index(run[name]), dtype=np.int64)
    meta = {"format": FORMAT_VERSION, "seed": operator.index(seed), "key": canonical(key),
            "provenance": canonical(provenance or {})}
    arrays["meta"] = np.asarray(json.dumps(meta, sort_keys=True, allow_nan=False))

    path.parent.mkdir(parents=True, exist_ok=True)
    described = path.parent / "config.json"
    if not described.exists():
        text = json.dumps({"format": FORMAT_VERSION, "key": canonical(key)}, indent=2,
                          sort_keys=True)
        _atomic_write(described, lambda handle: handle.write(text.encode()))
    _atomic_write(path, lambda handle: np.savez_compressed(handle, **arrays))
    return path


def load_pair(cache_dir: str | os.PathLike, key: dict,
              seed: int) -> Optional[tuple[dict, dict, dict]]:
    """Read the stored pair of one seed, if there is one.

    Args:
        cache_dir: Root of the cache.
        key: The request without its seed.
        seed: Simulation seed.

    Returns:
        ``None`` if the seed is not cached. Otherwise ``(obs, intv, provenance)``, with
        both runs laid out as the simulator returns them: float arrays per bar and plain
        integers.

    Raises:
        ValueError: If the file cannot be read, or if it belongs to another seed, key or
            file layout than the one requested.
        TypeError: If the seed is not an integer or the key cannot be canonicalized.
    """
    path = entry_path(cache_dir, key, seed)
    if not path.exists():
        return None
    try:
        with np.load(path, allow_pickle=False) as stored:
            meta = json.loads(stored["meta"].item())
            runs = [
                {**{name: stored[f"{tag}_{name}"] for name in RUN_ARRAYS},
                 # Plain ints, as the simulator returns them. The cached and the
                 # simulated path then run the same arithmetic on the same types.
                 **{name: int(stored[f"{tag}_{name}"]) for name in RUN_SCALARS}}
                for tag in _RUNS
            ]
    except (OSError, ValueError, KeyError, EOFError, zipfile.BadZipFile) as exc:
        raise ValueError(f"unreadable ABIDES pair cache entry {path}: {exc}") from exc
    want = {"format": FORMAT_VERSION, "seed": operator.index(seed), "key": canonical(key)}
    got = {name: meta.get(name) for name in want} if isinstance(meta, dict) else None
    if got != want:
        raise ValueError(
            f"cache entry {path} does not belong to this request. It describes {got} and "
            f"the request is {want}. The file was moved or renamed by hand."
        )
    return runs[0], runs[1], meta.get("provenance", {})


def differing_fields(first: tuple[dict, dict], second: tuple[dict, dict]) -> list[str]:
    """Name the fields in which two pairs differ.

    Args:
        first: ``(obs, intv)`` runs of one pair.
        second: ``(obs, intv)`` runs of the other pair.

    Returns:
        Names such as ``"int.mid"``, in a fixed order. Empty if the pairs are identical.

    Raises:
        KeyError: If a run lacks one of the fields in ``RUN_ARRAYS`` or ``RUN_SCALARS``.
    """
    names: list[str] = []
    for tag, run_a, run_b in zip(_RUNS, first, second):
        for name in RUN_ARRAYS:
            a, b = np.asarray(run_a[name]), np.asarray(run_b[name])
            # Bytes and not values. A bar without any quote holds a NaN, which must equal
            # itself here, and a pair that came back in another dtype must not pass.
            if a.dtype != b.dtype or a.shape != b.shape or a.tobytes() != b.tobytes():
                names.append(f"{tag}.{name}")
        names.extend(f"{tag}.{name}" for name in RUN_SCALARS if run_a[name] != run_b[name])
    return names
