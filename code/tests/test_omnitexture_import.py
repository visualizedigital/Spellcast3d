"""Selection of image references after importing a 3D file, on every platform."""
from pathlib import Path
from types import SimpleNamespace

import pytest

from spellcast import projects
from spellcast.adapters import omnitexture


@pytest.mark.parametrize("imported", [True, {}, {"materials": []}])
def test_import_uses_the_current_pictures_and_ignores_an_older_generated_mesh(tmp_path: Path, imported):
    mesh = {"imported": imported, "source": "mesh/import_001/bunker.glb"}
    chosen, side, stale = "images/bunker.png", "images/side.png", "mesh/views/0_front.png"
    for rel in (mesh["source"], chosen, side, stale):
        path = tmp_path / rel
        path.parent.mkdir(parents=True, exist_ok=True)
        path.touch()
    ctx = SimpleNamespace(prop_dir=tmp_path, abs=lambda rel: tmp_path / rel)
    prop = {"mesh": mesh, "images": {"chosen": chosen}}
    assert projects.made_from_one_picture(prop) is None
    assert omnitexture.examples_of(ctx, prop) == [("front", tmp_path / chosen)]
    prop["images"]["views"] = [{"view": "front", "src": chosen}, {"view": "left", "src": side}]
    assert omnitexture.references(ctx, prop) == [tmp_path / chosen, tmp_path / side]
    assert omnitexture.examples_of(ctx, {"mesh": mesh}) == []

    # A generated model still uses its original input after a different picture is selected.
    generated = {"mesh": {"source": chosen}, "images": {"chosen": side}}
    assert omnitexture.examples_of(ctx, generated) == [("front", tmp_path / chosen)]
