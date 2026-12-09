import json, os
from mdt_pre81 import dwg

J = os.path.join(os.path.dirname(__file__), "..", "data", "planta_viaria", "planta_viaria.json")


def test_planta_json():
    d = json.load(open(J, encoding="utf-8"))
    assert len(d["tabela"]) == 32
    assert {c["id"] for c in d["camadas"]} >= {"dwg_estradas", "dwg_corregos", "dwg_limite"}
    lon, lat = d["camadas"][0]["geojson"]["features"][0]["geometry"]["coordinates"][0][:2]
    assert -50.6 < lon < -49.6 and -21.5 < lat < -20.7      # Zacarias/SP


def test_webmap_planta(tmp_path):
    from mdt_pre81 import webmap
    d = json.load(open(J, encoding="utf-8"))
    dados, _ = webmap.montar_dados(planta=d)
    assert any(c["id"] == "dwg_estradas" for c in dados["camadas"]) and dados["planta"]["tabela"]
