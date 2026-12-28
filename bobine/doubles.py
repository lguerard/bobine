"""Deux personnes nommées qui n'en font sans doute qu'une. Fonctions pures :
le signaler, jamais les réunir."""

import unicodedata
from typing import Dict, List, NamedTuple, Set

import numpy as np

from bobine import learn
from bobine.strays import spread

NEAR = 0.40                # mêmes visages, quels que soient les noms
CLOSE = 0.50               # un nom contient l'autre (« Léa », « Léa Martin »)
CENTER = 0.60              # au-delà, inutile de comparer visage par visage
FACES = 40                 # visages comparés par personne
TOGETHER = 2               # vues ensemble sur autant de photos : deux personnes


class Double(NamedTuple):
    a: str
    b: str
    name: bool             # signalées pour leur nom, sinon pour leurs visages


def plain(name: str) -> List[str]:
    """Mots du nom, sans casse, accents ni ponctuation."""
    text = "".join(c for c in unicodedata.normalize("NFD", name) if not unicodedata.combining(c)).casefold()
    return "".join(c if c.isalnum() else " " for c in text).split()


def pairs(names: Dict[str, str], faces: Dict[str, np.ndarray], photos: Dict[str, Set[str]]) -> List[Double]:
    """Paires à signaler, les noms identiques puis les visages les plus proches."""
    ids = [p for p in names if len(faces.get(p, ()))]
    if len(ids) < 2:
        return []
    some = {p: np.stack(spread(list(faces[p]), FACES)) for p in ids}
    words = {p: plain(names[p]) for p in ids}
    centers = np.stack([some[p].mean(axis=0) for p in ids])
    centers /= np.maximum(np.linalg.norm(centers, axis=1, keepdims=True), 1e-9)
    far, out = 1 - centers @ centers.T, []
    for i, a in enumerate(ids):
        for j in range(i + 1, len(ids)):
            b = ids[j]
            same = bool(words[a]) and words[a] == words[b]
            if not same and far[i, j] > CENTER:
                continue
            if len(photos[a] & photos[b]) >= TOGETHER:
                continue
            gap = max(float(learn.distances(some[x], some[y], np.arange(len(some[x]))[None])[0])
                      for x, y in ((a, b), (b, a)))
            part = bool(words[a] and words[b]) and (set(words[a]) <= set(words[b]) or set(words[b]) <= set(words[a]))
            if same or gap <= (CLOSE if part else NEAR):
                out.append((not same, gap, Double(a, b, same)))
    return [d for *_, d in sorted(out)]


def selftest() -> None:
    assert plain(" Léa-Lou d'Été ") == ["lea", "lou", "d", "ete"] and plain("!?") == []
    rng = np.random.default_rng(2)
    unit = lambda v: v / np.linalg.norm(v, axis=-1, keepdims=True)
    lea, tom = unit(rng.normal(size=(2, 512)))
    some = lambda who, blur: unit(who + blur * unit(rng.normal(size=(9, 512)))).astype(np.float32)
    faces = {"a": some(lea, .5), "b": some(lea, .5), "c": some(tom, .5), "d": some(tom, 1.25)}
    alone, look = {p: {p} for p in faces}, lambda n, p: [(d.a, d.b, d.name) for d in pairs(n, faces, p)]
    assert look({"a": "Léa", "b": "Mimi", "c": "Tom"}, alone) == [("a", "b", False)]
    assert look({"a": "Léa", "b": "Mimi"}, {"a": {"x", "y"}, "b": {"y", "x"}}) == []
    assert look({"a": "Léa", "b": "Mimi"}, {"a": {"x", "y"}, "b": {"y"}}) == [("a", "b", False)]
    assert look({"a": "Léa", "c": "lea"}, alone) == [("a", "c", True)] and look({"a": "?", "c": "!"}, alone) == []
    # Un nom qui contient l'autre rend un peu moins exigeant, sans suffire.
    assert look({"c": "Tom", "d": "Jo"}, alone) == [] and look({"c": "Tom", "d": "Tom B"}, alone) == [("c", "d", False)]
    assert look({"a": "Tom", "c": "Tom B"}, alone) == [] and pairs({}, {}, {}) == []
