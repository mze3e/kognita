import pytest

from kognita.packs.catalog import PackError, content_hash, read_pack_files
from kognita.packs.discovery import installed_controls
from test_packs import _pack_dir


@pytest.fixture
def installation(tmp_path, monkeypatch):
    _pack_dir(tmp_path, "clinical", {"location": "YY"})
    site = tmp_path / "user"
    (site / "__init__.py").write_text("raise AssertionError('package imported')")
    root = site / "clinical"
    meta = root / "pack.toml"
    meta.write_text(meta.read_text() + 'ontology = "clinical"\n[facts]\nactor_location = "string"\n')
    info = tmp_path / "clinical-1.dist-info"
    info.mkdir()
    (info / "METADATA").write_text("Name: clinical\nVersion: 1\n")
    (info / "entry_points.txt").write_text("[kognita.control_packs]\nclinical = user.clinical\n")
    (info / "RECORD").write_text("user/clinical/pack.toml,,\nuser/clinical/policy/location.yaml,,\n")
    monkeypatch.syspath_prepend(str(tmp_path))
    return root, info


def discover(tmp_path):
    return installed_controls(user_root=tmp_path / "local", managed_root=tmp_path / "managed")


def test_metadata_only_and_local_shadow(tmp_path, installation):
    root, _ = installation
    assert discover(tmp_path)["clinical"] == (root, content_hash(read_pack_files(root)))
    (tmp_path / "local" / "Clinical").mkdir(parents=True)
    with pytest.raises(PackError, match="shadowed"):
        discover(tmp_path)


@pytest.mark.parametrize("attack", ["duplicate", "escape", "unowned", "code", "link", "fixtures"])
def test_bad_installations(tmp_path, installation, attack):
    root, info = installation
    if attack == "duplicate":
        import shutil
        other = tmp_path / "second-1.dist-info"
        shutil.copytree(info, other)
        (other / "METADATA").write_text("Name: second\nVersion: 1\n")
    elif attack == "escape":
        (info / "entry_points.txt").write_text("[kognita.control_packs]\nclinical = ../other\n")
    elif attack == "unowned":
        (info / "RECORD").write_text("user/clinical/pack.toml,,\n")
    elif attack == "code":
        (root / "plugin.py").touch()
    elif attack == "link":
        (root / "linked").symlink_to(info)
    else:
        with (root / "pack.toml").open("a") as stream:
            stream.write("[clients]\n")
    with pytest.raises(PackError):
        discover(tmp_path)
