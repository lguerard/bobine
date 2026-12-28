"""Visages rangés chez la mauvaise personne. Fonctions pures.

Les intrus viennent souvent à plusieurs (tout un album de Marie chez Paul) et se
ressemblent entre eux : comparer un visage aux autres de Paul ne suffit pas. On
découpe donc chaque personne en morceaux très homogènes, on part du plus gros,
et on y rattache de proche en proche les morceaux qui lui ressemblent plus qu'à
toute autre personne (les âges se rejoignent ainsi par étapes). Ce qui reste au
bout est suspect.
"""

from typing import List, NamedTuple, Sequence, Tuple

import numpy as np

from bobine import learn
from bobine.learn import Answer

JOIN = 0.55                      # ressemblance au centre pour être du même morceau
STEPS = (0.35, 0.45, 0.55, 0.62)  # rattachement, du plus net au moins net
FAR = STEPS[-1]                  # au-delà, ne ressemble plus à la personne
DOUBLE = 0.40                    # plus strict : la personne est déjà sur la photo
GAIN = 0.08                      # écart à partir duquel l'autre personne est proposée
TESTS, REFS = 8, 40              # visages comparés par morceau, et servant d'exemples
AUTO_GAIN = 0.20                 # jamais automatique en dessous
AUTO_FAR = 0.50                  # ni si l'autre personne ne ressemble pas nettement


class Stray(NamedTuple):
    faces: Tuple[str, ...]
    owner: str                   # identifiant de la personne où ils sont
    person: str                  # et de celle à qui ils ressemblent ; "" : à personne
    name: str
    own: float                   # distance à la personne actuelle
    near: float                  # à celle proposée
    runner_up: float             # à la suivante
    together: bool = False       # celle proposée est déjà sur une de ces photos
    others: Tuple[str, ...] = () # autres personnes possibles, au plus deux
    rival: str = ""              # nom de celle de runner_up

    @property
    def distance(self) -> float:
        """Du plus net (petit) au moins net, pour learn.order et learn.limit."""
        return 1 - (self.own - self.near)


def spread(items: Sequence, n: int) -> List:
    """``n`` éléments étalés sur toute la liste."""
    if len(items) <= n:
        return list(items)
    return [items[i * (len(items) - 1) // (n - 1)] for i in range(n)] if n > 1 else list(items[:1])


def pieces(faces: np.ndarray, join: float = JOIN) -> List[List[int]]:
    """Découpe en morceaux homogènes, du plus gros au plus petit."""
    sums = np.empty((16, faces.shape[1]), np.float32)
    centers = np.empty_like(sums)
    k = 0
    for x in faces:
        if k:
            sims = centers[:k] @ x
            j = int(sims.argmax())
        if not k or sims[j] < join:
            if k == len(sums):
                sums, centers = np.concatenate([sums, sums]), np.concatenate([centers, centers])
            j, k = k, k + 1
            sums[j] = 0
        sums[j] += x
        centers[j] = sums[j] / max(float(np.linalg.norm(sums[j])), 1e-9)
    out: List[List[int]] = [[] for _ in range(k)]
    for i in range(0, len(faces), 4096):
        for n, j in enumerate((faces[i:i + 4096] @ centers[:k].T).argmax(axis=1)):
            out[j].append(i + n)
    return sorted((p for p in out if p), key=len, reverse=True)


def attach(parts: List[np.ndarray], owner: np.ndarray, trusted: np.ndarray, double: np.ndarray,
           count: int) -> Tuple[np.ndarray, np.ndarray]:
    """(distance de chaque morceau à chaque personne, morceaux à leur place).
    ``owner`` : numéro de la personne ; ``trusted`` : morceaux sûrs au départ."""
    tests = [spread(p, TESTS) for p in parts]
    rows = np.full((len(parts), TESTS), -1)
    at = 0
    for i, t in enumerate(tests):
        rows[i, :len(t)] = np.arange(at, at + len(t))
        at += len(t)
    faces = np.stack([v for t in tests for v in t])
    top = np.full((len(faces), count, learn.NEAREST), np.nan, np.float32)
    table = np.full((len(parts), count), 2.0)
    mine = np.arange(len(parts))
    trusted = trusted.copy()

    def add(new: np.ndarray) -> None:
        for k in np.unique(owner[new]):
            refs = np.stack([v for i in new if owner[i] == k for v in spread(parts[i], REFS)])
            sims = np.concatenate([np.nan_to_num(top[:, k], nan=-9), faces @ refs.T], axis=1)
            best = np.partition(sims, -learn.NEAREST, axis=1)[:, -learn.NEAREST:]
            top[:, k] = np.where(best < -2, np.nan, best)
            near = np.nanmean(top[:, k], axis=1)
            table[:, k] = 1 - np.nanmedian(np.where(rows >= 0, near[rows], np.nan), axis=1)

    add(np.flatnonzero(trusted))
    for step in STEPS:
        while True:
            own = table[mine, owner]
            others = table.copy()
            others[mine, owner] = 9
            limit = np.where(double, min(step, DOUBLE), step)
            new = np.flatnonzero(~trusted & (own <= limit) & (own <= others.min(axis=1) + GAIN))
            if not len(new):
                break
            trusted[new] = True
            add(new)
    return table, trusted


def automatic(s: Stray, answers: Sequence[Answer], top) -> bool:
    if top is None or not s.person or s.together or s.near > AUTO_FAR \
            or s.runner_up - s.near < learn.RUNNER_UP or learn.is_control(s.faces[0]):
        return False
    own = learn.person_limit(answers, s.name, top)
    return own is not None and s.distance <= own


def selftest() -> None:
    rng = np.random.default_rng(1)
    unit = lambda v: v / np.linalg.norm(v, axis=-1, keepdims=True)
    paul, marie, other = unit(rng.normal(size=(3, 512))).astype(np.float32)
    some = lambda who, n: unit(who + .6 * unit(rng.normal(size=(n, 512)))).astype(np.float32)
    old = unit(paul + 1.3 * unit(rng.normal(size=512)))            # Paul, enfant
    faces = np.concatenate([some(paul, 30), some(marie, 9), some(old, 8), some(other, 5)])
    cut = pieces(faces)
    assert sorted(i for p in cut for i in p) == list(range(52)) and len(cut) == 4
    kind = [("paul", 30), ("marie", 9), ("enfant", 8), ("autre", 5)]
    assert [len(p) for p in cut] == [n for _, n in kind]
    parts = [faces[p] for p in cut] + [some(marie, 20)]
    table, fine = attach(parts, np.array([0, 0, 0, 0, 1]), np.array([True, False, False, False, True]),
                         np.zeros(5, bool), 2)
    assert list(fine) == [True, False, True, False, True]          # les âges se rejoignent, pas Marie
    assert table[1, 1] < .4 < FAR < table[1, 0] and table[3].min() > FAR
    s = Stray(("00000001-0",), "p", "m", "Marie", .9, .35, .8)
    said = [Answer(.3 + i / 100, "marie", True) for i in range(30)]
    limit = learn.limit(said, 1 - AUTO_GAIN)[0]
    assert automatic(s, said, limit) and not automatic(s, said, None) and not automatic(s, [], limit)
    assert not automatic(s._replace(person=""), said, limit) and not automatic(s._replace(own=.5), said, limit)
    assert not automatic(s._replace(runner_up=.4), said, limit) and not automatic(s._replace(together=True), said, limit)
