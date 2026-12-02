"""What the app serves, and how it gets there at startup (ONLINE).

``StoreHolder`` is the one place the request handlers read the served variants from, together with
the load ``phase`` and the download progress. ``Loader`` is the background thread that downloads the
deploy store from the pinned HF Dataset revision, opens and checks it, preloads it and hands it to the
holder (design ``docs/designs/publish_demo.md`` §3).

Option 1 (load-then-serve): phase ``starting`` -> ``ready`` (or ``degraded``).
Option 2 (default store + one swap): ``default`` -> ``loading`` -> ``full`` (or ``degraded``).
"""

from __future__ import annotations

import contextlib
import logging
import threading
import time
from collections.abc import Callable, Iterator
from dataclasses import asdict, dataclass, field
from enum import StrEnum
from pathlib import Path

from satfinder.app.variant import Variant, check_same_geometry, variant_name
from satfinder.config import Region, check_region_layer
from satfinder.features.codec_store import open_store
from satfinder.features.store import FeatureStore

log = logging.getLogger("satfinder.runtime")


class Phase(StrEnum):
    STARTING = "starting"  # option 1: nothing served yet
    READY = "ready"  # option 1 (and fixed local holders): the deploy store is served
    DEFAULT = "default"  # option 2: the small default store is served
    LOADING = "loading"  # option 2: default served, full store downloading
    FULL = "full"  # option 2: the full store replaced the default one
    DEGRADED = "degraded"  # loading failed; whatever was served stays


@dataclass
class Timings:
    """Wall-clock seconds since boot of each startup step (None = not reached)."""

    boot: float = field(default_factory=time.time)
    download_start: float | None = None
    download_end: float | None = None
    preload_s: float | None = None  # duration of the preload
    ready: float | None = None  # option 1: ready; option 2: swap done

    def mark(self, name: str) -> None:
        setattr(self, name, round(time.time() - self.boot, 3))

    def as_dict(self) -> dict:
        d = asdict(self)
        d.pop("boot")
        return d


class StoreHolder:
    """The served variants, the load phase and the download progress.

    Every request reads the holder once at its start and keeps that ``Variant`` until it finishes, so a
    request never mixes two stores. ``set`` replaces the served variants (one on the Space; several side
    by side for local ``serve.py --features a b``).
    """

    def __init__(self, variants: dict[str, Variant] | None = None, phase: Phase | None = None):
        variants = dict(variants or {})
        check_same_geometry(variants)
        self._variants = variants
        self._lock = threading.Lock()
        self.phase = phase or (Phase.READY if variants else Phase.STARTING)
        self.progress: tuple[int, int] | None = None  # bytes done, bytes total
        self.timings = Timings()
        # option 2: the swap waits for the running search (SearchGate.exclusive); a no-op otherwise
        self.exclusive: Callable[[], contextlib.AbstractContextManager] = contextlib.nullcontext

    @classmethod
    def fixed(cls, stores: FeatureStore | dict[str, FeatureStore]) -> StoreHolder:
        """A holder that never loads anything (local runs, tests)."""
        stores = stores if isinstance(stores, dict) else {variant_name(stores): stores}
        if not stores:
            raise ValueError("no feature store given")
        return cls({k: Variant.of(k, s) for k, s in stores.items()})

    def variants(self) -> dict[str, Variant]:
        with self._lock:
            return dict(self._variants)

    def current(self, name: str | None = None) -> Variant | None:
        """The named variant, or the first one; ``None`` while nothing is served.

        Raises ``KeyError`` for an unknown name."""
        with self._lock:
            if not self._variants:
                return None
            if name is None:
                return next(iter(self._variants.values()))
            if name not in self._variants:
                raise KeyError(name)
            return self._variants[name]

    def set(self, variant: Variant) -> None:
        """Serve ``variant`` instead of whatever was served (waits for the running search)."""
        with self.exclusive(), self._lock:
            self._variants = {variant.name: variant}


Download = Callable[[str, str, str, Path], None]  # repo, revision, store, local_dir


def hub_download(repo: str, revision: str, store: str, local_dir: Path) -> None:
    """Download ``<store>/**`` of the Dataset ``repo`` at ``revision`` into ``local_dir/<store>``."""
    from huggingface_hub import snapshot_download

    snapshot_download(
        repo_id=repo,
        repo_type="dataset",
        revision=revision,
        allow_patterns=f"{store}/**",
        local_dir=local_dir,
    )


def hub_total_bytes(repo: str, revision: str, store: str) -> int:
    """Total size of ``<store>/**`` in the Dataset (for the progress display)."""
    from huggingface_hub import HfApi

    files = HfApi().list_repo_tree(
        repo, path_in_repo=store, recursive=True, revision=revision, repo_type="dataset"
    )
    return sum(getattr(f, "size", 0) or 0 for f in files)


def dir_bytes(path: Path) -> int:
    return sum(f.stat().st_size for f in path.rglob("*") if f.is_file()) if path.exists() else 0


class Loader(threading.Thread):
    """Download → open → check → preload → ``on_ready`` → ``holder.set``, in a background thread.

    Any failure sets ``degraded`` and keeps whatever is served (logged, never raised)."""

    def __init__(
        self,
        holder: StoreHolder,
        *,
        repo: str,
        revision: str,
        store: str,
        local_dir: Path,
        region: Region,
        on_ready: Callable[[Variant], None] | None = None,
        download: Download = hub_download,
        total_bytes: Callable[[str, str, str], int] = hub_total_bytes,
        attempts: int = 3,
        backoff: tuple[float, ...] = (5.0, 20.0),
        progress_every: float = 2.0,
        preload: bool = True,
    ) -> None:
        super().__init__(name="satfinder-loader", daemon=True)
        self.holder, self.repo, self.revision, self.store = holder, repo, revision, store
        self.local_dir, self.region, self.on_ready = Path(local_dir), region, on_ready
        self._download, self._total = download, total_bytes
        self.attempts, self.backoff, self.progress_every = attempts, backoff, progress_every
        self.preload = preload
        self.error: Exception | None = None

    def run(self) -> None:
        h = self.holder
        swap = h.phase in (Phase.DEFAULT, Phase.LOADING)
        try:
            if swap:
                h.phase = Phase.LOADING
            h.timings.mark("download_start")
            with self._progress():
                self._download_with_retries()
            h.timings.mark("download_end")
            store = open_store(self.local_dir / self.store)
            if store.schema.schema_id != self.store:
                raise ValueError(
                    f"downloaded store is {store.schema.schema_id}, deploy.yaml expects {self.store}"
                )
            check_region_layer(self.region, store.schema.imagery_layer)
            if self.preload:
                t0 = time.perf_counter()
                store.preload()
                h.timings.preload_s = round(time.perf_counter() - t0, 3)
            variant = Variant.of(variant_name(store), store)
            if self.on_ready is not None:
                self.on_ready(variant)
            h.set(variant)
            h.timings.mark("ready")
            h.phase = Phase.FULL if swap else Phase.READY
            log.info("serving %s (%d blocks), phase %s", self.store, len(store), h.phase)
        except Exception as e:  # noqa: BLE001 - any failure degrades, the app keeps serving
            self.error = e
            h.phase = Phase.DEGRADED
            log.exception("loading the deploy store failed; phase degraded")

    def _download_with_retries(self) -> None:
        for i in range(self.attempts):
            try:
                self._download(self.repo, self.revision, self.store, self.local_dir)
                return
            except Exception:
                if i == self.attempts - 1:
                    raise
                wait = self.backoff[min(i, len(self.backoff) - 1)] if self.backoff else 0.0
                log.warning("download attempt %d failed; retrying in %.0f s", i + 1, wait)
                time.sleep(wait)

    @contextlib.contextmanager
    def _progress(self) -> Iterator[None]:
        """Poll the on-disk size of the target directory against the Dataset's total."""
        stop = threading.Event()
        target = self.local_dir / self.store

        def poll() -> None:
            try:
                total = self._total(self.repo, self.revision, self.store)
            except Exception:  # noqa: BLE001 - progress is cosmetic
                log.warning("could not read the Dataset size; no progress shown")
                return
            while not stop.is_set():
                self.holder.progress = (min(dir_bytes(target), total), total)
                stop.wait(self.progress_every)

        t = threading.Thread(target=poll, name="satfinder-progress", daemon=True)
        t.start()
        try:
            yield
        finally:
            stop.set()
            t.join(timeout=5)
            if self.holder.progress is not None:
                total = self.holder.progress[1]
                self.holder.progress = (total, total)
