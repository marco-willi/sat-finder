import json

import pytest
from publish_store import check_publishable

from store_helpers import write_store


def test_raw_store_is_refused(tmp_path) -> None:
    sid = write_store(tmp_path)
    with pytest.raises(SystemExit, match="no codec"):
        check_publishable(tmp_path / sid)


def test_codec_store_passes(tmp_path) -> None:
    sid = write_store(tmp_path)
    root = tmp_path / sid
    schema = json.loads((root / "schema.json").read_text())
    (root / "schema.json").write_text(json.dumps({**schema, "codec": "pca256_int8"}))
    (root / "codec.json").write_text("{}")
    check_publishable(root)
