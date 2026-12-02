"""The online runtime (demo Space) must not need torch, timm or opencv: those are offline-only."""

import subprocess
import sys

ONLINE = [
    "satfinder.config",
    "satfinder.features.schema",
    "satfinder.features.store",
    "satfinder.imagery.geo",
    "satfinder.retrieval.prototypes",
    "satfinder.app.api",
    "satfinder.app.runtime",
    "satfinder.app.variant",
    "satfinder.app.search_gate",
    "satfinder.app.presets",
    "satfinder.deploy",
    "satfinder.app.session_service",
    "satfinder.annotations.db",
    "satfinder.annotations.sessions",
    "satfinder.features.aggregate",
    "satfinder.proposals.components",
    "satfinder.proposals.nms",
    "satfinder.retrieval.linear",
    "satfinder.retrieval.selection",
    "satfinder.retrieval.scan",
]


def test_online_modules_do_not_import_heavy_offline_deps() -> None:
    code = (
        "import sys\n"
        + "".join(f"import {m}\n" for m in ONLINE)
        + "bad = [m for m in ('torch', 'timm', 'cv2', 'torchvision', 'pyvips') if m in sys.modules]\n"
        + "print(','.join(bad)); sys.exit(1 if bad else 0)\n"
    )
    r = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True)
    assert r.returncode == 0, (
        f"online code imports offline-only packages: {r.stdout.strip() or r.stderr[-400:]}"
    )
