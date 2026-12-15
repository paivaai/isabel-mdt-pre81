"""Planta Viária (DWG) -> camadas vetoriais + tabela de vias para o webmap.

O DWG é convertido para DXF com `dwg2dxf` (LibreDWG) e lido com um parser próprio (o DXF do LibreDWG
não é aceito por todas as bibliotecas). O resultado (GeoJSON em EPSG:4326 + tabela) é salvo em
`data/planta_viaria/planta_viaria.json`, e é isso que o webmap consome — o DWG/LibreDWG só é preciso
para refazer a conversão (`python -m mdt_pre81.dwg arquivo.dwg`).
"""
import collections
import json
import math
import os
import re
import shutil
import subprocess
import sys

CRS_PADRAO = "EPSG:31982"   # SIRGAS 2000 / UTM 22S (o DWG não declara o datum; ver README)

# camada do DWG -> (id da camada no webmap, rótulo, estilo)
GRUPOS = collections.OrderedDict([
    ("limite", ("Limite do município / divisa confrontante", dict(color="#111111", weight=2.5, dashArray="8 5"))),
    ("estradas", ("Estradas e vias (planta viária)", dict(color="#e53935", weight=3))),
    ("corregos", ("Córregos e cursos d'água (DWG)", dict(color="#1e88e5", weight=2))),
    ("propriedades", ("Limites de propriedades / glebas", dict(color="#8d6e63", weight=1, fillOpacity=0.0))),
    ("linhao", ("Linhão de transmissão / servidão", dict(color="#2e7d32", weight=2.5, dashArray="2 6"))),
    ("outros", ("Outros elementos (lagoa, cercas, divisas)", dict(color="#8e24aa", weight=1.5))),
])
CAMADA_GRUPO = {
    "DIVISA CONFRONTANTES": "limite",
    "ESTRADA_NAO_PAVIMENTADA": "estradas", "ESTRADAS_NAO_PAVIMENTADAS": "estradas", "ESTRADAS": "estradas",
    "ESTRADA_MUNICIPAL": "estradas", "ESTRADA_NAO_DENOMINADA": "estradas", "VEREDAS": "estradas",
    "CORREGO": "corregos", "CURSOS_DAGUA": "corregos",
    "": "propriedades", "MATRICULA_1$686": "propriedades", "POLIGONO_SIGEF": "propriedades",
    "SERVIDAO_DE_PASSAGEM_DE_RTAT": "linhao", "REDE_DE_TRANSMISSAO": "linhao", "EIXO LINHÃO": "linhao",
    "LAGOA": "outros", "CERCA": "outros", "CERCA DIVISA": "outros", "DIVISAS": "outros",
}
# O desenho está num referencial girado 90° (no sentido anti-horário é preciso girar para o norte real):
# real = R(90°)·(p − PIVO) + DESTINO. Ajustado à hidrografia da ANA (pico nítido em 90°) e conferido com
# pontos de controle marcados no mapa (erro ≈ 150 m).
ROT_GRAUS = 90.0
PIVO = (611400.0, 7672000.0)
DESTINO = (597675.0, 7671490.0)
NOMES_ESTRADA = ("ESTRADA", "VEREDA")


def transforma(p, rot=None, pivo=PIVO, destino=DESTINO):
    """Leva um ponto do referencial do DWG para UTM real (aplicando a rotação de 90°)."""
    r = math.radians(ROT_GRAUS if rot is None else rot)
    x, y = p[0] - pivo[0], p[1] - pivo[1]
    return (destino[0] + x * math.cos(r) - y * math.sin(r), destino[1] + x * math.sin(r) + y * math.cos(r))


def converter(dwg, dxf, bin_dwg2dxf=None):
    exe = bin_dwg2dxf or shutil.which("dwg2dxf")
    if not exe:
        raise RuntimeError("dwg2dxf (LibreDWG) não encontrado — instale-o ou use o JSON já convertido.")
    subprocess.run([exe, "-y", "-o", dxf, dwg], check=True)
    return dxf


def _pares(path):
    with open(path, encoding="utf-8", errors="replace") as f:
        it = iter(f)
        for a in it:
            b = next(it, None)
            if b is None:
                break
            try:
                yield int(a.strip()), b.rstrip("\r\n")
            except ValueError:
                continue


def entidades(dxf):
    """Lista de entidades da seção ENTITIES: [{'type':..., 't':[(código, valor), ...]}]."""
    out, atual, dentro, esp = [], None, False, None
    for c, v in _pares(dxf):
        if c == 0:
            if atual is not None:
                out.append(atual); atual = None
            if v == "SECTION":
                esp = "?"
            elif v == "ENDSEC":
                dentro = False; esp = None
            elif dentro:
                atual = dict(type=v, t=[])
            continue
        if esp == "?" and c == 2:
            dentro = (v == "ENTITIES"); esp = None
            continue
        if atual is not None:
            atual["t"].append((c, v))
    if atual is not None:
        out.append(atual)
    return out


def _g(e, c, d=None):
    for k, v in e["t"]:
        if k == c:
            return v
    return d


def _arco(cx, cy, r, a0, a1, passo=5.0):
    if a1 <= a0:
        a1 += 360
    n = max(2, int((a1 - a0) / passo))
    return [(cx + r * math.cos(math.radians(a0 + (a1 - a0) * i / n)), cy + r * math.sin(math.radians(a0 + (a1 - a0) * i / n)))
            for i in range(n + 1)]


def geometrias(ents):
    """Linhas (camada, [(x,y)...], fechada) e textos (camada, (x,y), texto)."""
    linhas, textos, i, n = [], [], 0, len(ents)
    while i < n:
        e = ents[i]; t = e["type"]; lay = _g(e, 8, "")
        try:
            if t == "LINE":
                linhas.append((lay, [(float(_g(e, 10)), float(_g(e, 20))), (float(_g(e, 11)), float(_g(e, 21)))], False))
            elif t == "LWPOLYLINE":
                xs = [float(v) for k, v in e["t"] if k == 10]; ys = [float(v) for k, v in e["t"] if k == 20]
                if len(xs) > 1:
                    linhas.append((lay, list(zip(xs, ys)), bool(int(_g(e, 70, "0") or 0) & 1)))
            elif t == "POLYLINE":
                pts, j = [], i + 1
                while j < n and ents[j]["type"] == "VERTEX":
                    pts.append((float(_g(ents[j], 10)), float(_g(ents[j], 20)))); j += 1
                if len(pts) > 1:
                    linhas.append((lay, pts, bool(int(_g(e, 70, "0") or 0) & 1)))
                i = j - 1
            elif t == "ARC":
                linhas.append((lay, _arco(float(_g(e, 10)), float(_g(e, 20)), float(_g(e, 40)), float(_g(e, 50)), float(_g(e, 51))), False))
            elif t in ("TEXT", "MTEXT"):
                tx = (_g(e, 1, "") or "").strip()
                if tx:
                    textos.append((lay, (float(_g(e, 10, 0)), float(_g(e, 20, 0))), tx))
        except (TypeError, ValueError):
            pass
        i += 1
    return linhas, textos


def tabela_vias(textos):
    """Reconstrói a tabela 'MALHA VIÁRIA' (camada TABELAS) a partir da posição dos textos."""
    T = [(p, t) for l, p, t in textos if l == "TABELAS"]
    nums = [(p, t) for p, t in T if re.fullmatch(r"\d{2}", t) and p[0] < 607000]
    xnum = sorted(set(round(p[0]) for p, _ in nums))
    if not nums:
        return []
    ymax = max(p[1] for p, _ in nums) + 40
    linhas = collections.defaultdict(list)
    for p, t in T:
        if p[0] >= xnum[0] + 100 and p[1] <= ymax and not (re.fullmatch(r"\d{2}", t) and p[0] < 607000):
            linhas[round(p[1] / 20)].append((p[0], p[1], t))

    def col(x):
        return 0 if x < 610500 else 1 if x < 614500 else 2 if x < 618500 else 3 if x < 620900 else 4 if x < 622100 else 5
    reg = []
    for v in linhas.values():
        r = [""] * 6
        for x, y, t in sorted(v):
            r[col(x)] = (r[col(x)] + " " + t).strip()
        reg.append((sum(y for _, y, _ in v) / len(v), r))
    reg.sort(reverse=True)
    por_n = collections.OrderedDict()
    for yy, r in reg:
        n = min(nums, key=lambda a: abs(a[0][1] - yy))[1]
        d = por_n.setdefault(n, [""] * 6)
        for k in range(6):
            if r[k]:
                d[k] = (d[k] + " " + r[k]).strip()
    campos = ("via", "inicio", "final", "bairros", "largura", "extensao")
    out = []
    for n, r in sorted(por_n.items()):
        d = dict(n=n, **dict(zip(campos, r)))
        d["extensao"] = d["extensao"].replace(" m", "").strip()
        m = re.search(r"ZCR\s*[–-]?\s*(\d+)", d["via"])
        d["codigo"] = "ZCR-" + m.group(1) if m else ""
        t = re.search(r"(?:Trecho|Tr\.)\s*0*(\d+)", d["via"])
        d["trecho"] = t.group(1) if t else ""
        out.append(d)
    return out


def _rotulos_vias(textos):
    """Textos 'Estrada Municipal ZCR-xxx [- Trecho nn]' no mapa -> [(xy, codigo, trecho)]."""
    out = []
    for l, p, t in textos:
        if p[0] < 580000:
            continue
        m = re.search(r"ZCR\s*[–-]?\s*(\d+)", t)
        if m and re.match(r"(Estrada|Estr)", t, re.I):
            tr = re.search(r"(?:Trecho|Tr\.)\s*0*(\d+)", t)
            out.append((p, "ZCR-" + m.group(1), tr.group(1) if tr else ""))
    return out


def construir(dwg=None, dxf=None, crs=CRS_PADRAO, tol_m=3.0):
    import geopandas as gpd
    from shapely.geometry import LineString, Point, mapping
    from shapely.ops import linemerge, unary_union
    if dxf is None:
        dxf = os.path.splitext(dwg)[0] + ".dxf"
        converter(dwg, dxf)
    linhas, textos = geometrias(entidades(dxf))
    ok0 = ok = lambda p: 560000 < p[0] < 660000 and 7600000 < p[1] < 7720000
    tabela = tabela_vias(textos)
    if tabela and not any(r["n"] == "32" for r in tabela):   # a linha 32 só existe no PDF (conferida visualmente)
        tabela.append(dict(n="32", via="Estrada Municipal ZCR-461", inicio="Estrada Vicinal ZCR-225 - José Vitor dos Santos - Km 2,47",
                           final="Início da Estrada Municipal ZCR-468 - Entrada da Caturama", bairros="Teixeiras", largura="12,00",
                           extensao="1.185,00", codigo="ZCR-461", trecho="", fonte="PDF"))
    rot = _rotulos_vias(textos)
    por_cod = {}
    for r in tabela:
        por_cod.setdefault((r["codigo"], r["trecho"]), r)
        por_cod.setdefault((r["codigo"], ""), r)

    rot = [(transforma(p), c, t) for p, c, t in rot]
    textos = [(l, transforma(p), t) for l, p, t in textos if ok(p)]
    ok = lambda p: True   # filtro já aplicado no referencial do DWG
    linhas = [(l, [transforma(p) for p in pts], f) for l, pts, f in linhas if ok0(pts[0])]
    feats = collections.defaultdict(list)
    for lay, pts, fechada in linhas:
        g = CAMADA_GRUPO.get(lay)
        if g is None or len(pts) < 2:
            continue
        if g == "propriedades" and lay == "" and len(pts) < 3 and LineString(pts).length < 2:
            continue
        feats[g].append(dict(camada_dwg=lay or "(sem nome)", geometry=LineString(pts)))
    saida = collections.OrderedDict()
    nomes_corrego = [(p, t) for l, p, t in textos if re.match(r"C[óo]rrego", t) and ok(p)]
    for g, (rotulo, estilo) in GRUPOS.items():
        if not feats[g]:
            continue
        gdf = gpd.GeoDataFrame(feats[g], crs=crs)
        if g == "estradas":
            rows = []
            for _, r in gdf.iterrows():
                geom = r.geometry; best = None
                for p, cod, tr in rot:
                    d = geom.distance(Point(p))
                    if d < 400 and (best is None or d < best[0]):
                        best = (d, cod, tr)
                row = dict(camada_dwg=r.camada_dwg, geometry=geom, nome="", codigo="")
                if best:
                    ref = por_cod.get((best[1], best[2])) or por_cod.get((best[1], ""))
                    row["codigo"] = best[1]
                    if ref:
                        row.update(nome=ref["via"], n=ref["n"], inicio=ref["inicio"], final=ref["final"], bairros=ref["bairros"],
                                   largura_m=ref["largura"], extensao_m=ref["extensao"])
                rows.append(row)
            gdf = gpd.GeoDataFrame(rows, crs=crs)
        if g == "corregos":
            nm = []
            for geom in gdf.geometry:
                b = min(((geom.distance(Point(p)), t) for p, t in nomes_corrego), default=(1e9, ""))
                nm.append(b[1] if b[0] < 150 else "")
            gdf["nome"] = nm
        gdf = gdf.to_crs("EPSG:4326")
        tol = tol_m / 111000.0
        gdf["geometry"] = gdf.geometry.simplify(tol, preserve_topology=False)
        gdf = gdf[~gdf.geometry.is_empty]
        fc = json.loads(gdf.to_json(drop_id=True))
        for f in fc["features"]:      # arredonda coordenadas (~1 cm) e limpa propriedades vazias
            f["geometry"]["coordinates"] = _arred(f["geometry"]["coordinates"])
            f["properties"] = {k: v for k, v in f["properties"].items() if v not in (None, "", float("nan"))}
        saida[g] = dict(id="dwg_" + g, rotulo=rotulo, estilo=estilo, geojson=fc, n=len(fc["features"]))
    # rótulos das estradas (pontos) para o mapa
    pts = []
    from pyproj import Transformer
    tr = Transformer.from_crs(crs, "EPSG:4326", always_xy=True)
    vistos = set()
    for p, cod, t in rot:
        chave = (cod, round(p[0] / 300), round(p[1] / 300))
        if chave in vistos:
            continue
        vistos.add(chave)
        x, y = tr.transform(*p)
        ref = por_cod.get((cod, ""))
        pts.append(dict(lon=round(x, 6), lat=round(y, 6), codigo=cod, n=(ref or {}).get("n", "")))
    return dict(crs_assumido=crs, tabela=tabela, camadas=list(saida.values()), rotulos=pts)


def _arred(c):
    if isinstance(c, (list, tuple)) and c and isinstance(c[0], (int, float)):
        return [round(c[0], 7), round(c[1], 7)]
    return [_arred(x) for x in c]


def salvar(dados, saida):
    os.makedirs(os.path.dirname(saida), exist_ok=True)
    json.dump(dados, open(saida, "w", encoding="utf-8"), ensure_ascii=False, separators=(",", ":"))
    return saida


if __name__ == "__main__":
    arq = sys.argv[1]
    out = sys.argv[2] if len(sys.argv) > 2 else "data/planta_viaria/planta_viaria.json"
    d = construir(dxf=arq) if arq.endswith(".dxf") else construir(dwg=arq)
    salvar(d, out)
    print(out, os.path.getsize(out) / 1e6, "MB;", [(c["id"], c["n"]) for c in d["camadas"]], "vias:", len(d["tabela"]))
