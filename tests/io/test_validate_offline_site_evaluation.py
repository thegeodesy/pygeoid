import pytest

from pygeoid.io._site_config import _read_site_config

REQUEST = """
version = 1
[model]
path = "coefficients.gfc"
max_degree = 0
[sites]
path = "sites.csv"
roles = ["longitude", "id", "latitude"]
angle_unit = "rad"
height_unit = "km"
height_mode = "constant"
height = 0.25
delimiter = ","
[output]
path = "results.csv"
quantities = ["potential", "inward"]
potential_unit = "m^2/s^2"
acceleration_unit = "mGal"
"""


def read(tmp_path, text=REQUEST):
    path = tmp_path / "request.toml"
    path.write_text(text)
    return _read_site_config(path)


def test_parse_without_opening_inputs_or_output(tmp_path, monkeypatch):
    other = tmp_path / "elsewhere"
    other.mkdir()
    request = tmp_path / "request.toml"
    request.write_text(REQUEST)
    monkeypatch.chdir(other)
    config = _read_site_config(request)
    assert config.model == tmp_path / "coefficients.gfc"
    assert config.sites == tmp_path / "sites.csv"
    assert config.destination == tmp_path / "results.csv"
    assert config.roles == ("longitude", "id", "latitude")
    assert config.max_degree == 0
    assert config.angle_unit == "rad" and config.height_unit == "km"
    assert config.missing_height == 0.25
    assert config.quantities == ("potential", "inward")
    assert config.longitude_bounds == (-180, 180)
    assert not any(p.exists() for p in (config.model, config.sites, config.destination))


def test_column_layout_and_exact_member(tmp_path):
    text = REQUEST.replace(
        "max_degree = 0",
        'max_degree = 2190\nmember = "dir/a.gfc"\nsha256 = "' + "a" * 64 + '"',
    )
    text = text.replace('"latitude"]', '"latitude", "height"]').replace(
        'height_mode = "constant"\nheight = 0.25', 'height_mode = "column"'
    )
    config = read(tmp_path, text)
    assert config.max_degree == 2190 and config.member == "dir/a.gfc"
    assert config.sha256 == "a" * 64
    assert config.missing_height is None and config.roles[-1] == "height"


@pytest.mark.parametrize(
    ("old", "new"),
    [
        ("version = 1", "version = true"),
        ("version = 1", "version = 2"),
        ("version = 1", "version = 1\nextra = true"),
        ("max_degree = 0", "max_degree = true"),
        ("max_degree = 0", "max_degree = 2191"),
        ("max_degree = 0", 'max_degree = 0\nsha256 = "wrong"'),
        ("max_degree = 0", 'max_degree = 0\nmember = "dir/"'),
        ('"longitude", "id", "latitude"', '"longitude", "id", "longitude"'),
        ('"longitude", "id", "latitude"', '"longitude", "id", "latitude", "height"'),
        ('height_mode = "constant"', 'height_mode = "column"'),
        ("height = 0.25", "height = inf"),
        ('height_unit = "km"', 'height_unit = "ft"'),
        ('angle_unit = "rad"', 'angle_unit = "m"'),
        ('delimiter = ","', 'delimiter = ","\nlongitude_bounds = [0, 361]'),
        ('"potential", "inward"', '"potential", "potential"'),
        ('"potential", "inward"', '"potential"'),
        ('"potential", "inward"', '"potential", "gravity_anomaly"'),
        ('path = "coefficients.gfc"', 'path = "https://example.invalid/model.gfc"'),
        ('path = "sites.csv"', 'path = "//remote.example/data.csv"'),
        ('path = "results.csv"', 'path = "./sites.csv"'),
        ('path = "results.csv"', 'path = "request.toml"'),
        ('path = "results.csv"', 'path = "file:///tmp/result"'),
    ],
)
def test_invalid(tmp_path, old, new):
    with pytest.raises(ValueError):
        read(tmp_path, REQUEST.replace(old, new))


@pytest.mark.parametrize("link", ["symbolic", "hard"])
def test_existing_alias(tmp_path, link):
    source = tmp_path / "sites.csv"
    source.write_bytes(b"original")
    destination = tmp_path / "results.csv"
    if link == "symbolic":
        destination.symlink_to(source)
    else:
        destination.hardlink_to(source)
    with pytest.raises(ValueError, match="alias"):
        read(tmp_path)
    assert source.read_bytes() == b"original"
