"""Ce que la page apprend : à quel point deux visages doivent se ressembler,
dans CETTE photothèque, pour qu'une fusion soit sûre. Fonctions pures.

Un groupe sans nom est comparé à toutes les photos des personnes nommées :
pour chacun de ses visages, la moyenne des 3 plus proches, puis la médiane.
La personne la mieux fournie en exemples (âges, lunettes, lumières) est donc
mieux retrouvée : chaque fusion améliore les suivantes.

Les réponses fixent la limite automatique. Rangées de la ressemblance la plus
nette à la moins nette, elle avance tant qu'il n'y a que des « oui », en
gardant toujours BEYOND « oui » plus difficiles qu'elle : on ne range seul que
ce qui est plus facile que ce qui a été vérifié. Un « non » retient d'abord la
personne concernée (elle a un sosie) ; chez deux personnes, il arrête tout.
"""

from typing import List, NamedTuple, Optional, Sequence, Tuple

import numpy as np

NEED = 20              # réponses « oui » avant toute fusion automatique
BEYOND = 10            # dont autant de plus difficiles que la limite
TOLERANCE = 0.02       # un « non » sur 50 « oui » n'arrête pas tout
AUTO_MAX = 0.60        # jamais automatique au-delà, quoi qu'il arrive
ASK_MAX = 0.72         # au-delà, la suggestion n'aide plus
RUNNER_UP = 0.08       # écart exigé avec la deuxième personne (frères, sœurs)
ALSO = 0.12            # autres personnes montrées à côté de la suggestion : au plus à cet écart
OWN_NO = 0.03          # rester en deçà du « non » le plus net de cette personne
PERSON_YES = 3         # « oui » pour une personne avant de la ranger seule
CONTROL = 15           # une fusion automatique sur 15 est quand même demandée
NEAREST = 3


class Answer(NamedTuple):
    distance: float
    person: str        # nom, en minuscules
    ok: bool
    forgiven: bool = False   # d'avant une remise à zéro de la retenue de cette personne


class Match(NamedTuple):
    group: str
    person: str        # identifiant
    name: str
    distance: float
    runner_up: float   # distance de la meilleure personne d'un AUTRE nom
    together: bool     # vus ensemble sur une même photo
    others: Tuple[str, ...] = ()   # autres personnes possibles, au plus deux
    rival: str = ""    # nom de celle de runner_up


def distances(faces: np.ndarray, person: np.ndarray, rows: np.ndarray) -> np.ndarray:
    """Distance de chaque groupe à une personne. ``rows`` : pour chaque groupe,
    les lignes de ``faces`` (complété par -1)."""
    sims = faces @ person.T
    k = min(NEAREST, person.shape[0])
    best = np.partition(sims, -k, axis=1)[:, -k:].mean(axis=1)
    table = np.where(rows >= 0, best[rows], np.nan)
    return 1 - np.nanmedian(table, axis=1)


def proven(answers: Sequence[Answer]) -> Tuple[List[float], Optional[float]]:
    """(« oui » avant la première vraie confusion, distance de celle-ci)."""
    yes: List[float] = []
    noes = 0
    doubles = set()                            # personnes qu'on a confondues
    for a in sorted(answers, key=lambda a: (a.distance, a.ok)):
        if a.ok:
            yes.append(a.distance)
            continue
        noes += 1
        doubles.add(a.person)
        if len(doubles) > 1 and noes > TOLERANCE * len(yes):
            return yes, a.distance
    return yes, None


def limit(answers: Sequence[Answer], cap: float = AUTO_MAX) -> Tuple[Optional[float], int]:
    """(limite automatique, « oui » encore nécessaires)."""
    yes, _ = proven(answers)
    if len(yes) < NEED:
        return None, NEED - len(yes)
    return min(yes[-1 - BEYOND], cap), 0


def paused(answers: Sequence[Answer]) -> bool:
    """Assez de « oui », mais des confusions chez plusieurs personnes arrêtent tout."""
    return limit(answers)[0] is None and sum(a.ok for a in answers) >= NEED


def standing(answers: Sequence[Answer], name: str, top: Optional[float]) -> Tuple[str, Optional[float], int]:
    """Où en est une personne : (état, sa limite, « oui » encore nécessaires)."""
    own = person_limit(answers, name, AUTO_MAX if top is None else top)
    if own is None:
        return "few", None, PERSON_YES - sum(a.ok and not a.forgiven for a in answers if a.person == name.casefold())
    if top is None:
        return "waiting", None, 0
    return ("held" if own < top else "auto"), own, 0


def person_limit(answers: Sequence[Answer], name: str, top: float) -> Optional[float]:
    own = [a for a in answers if a.person == name.casefold() and not a.forgiven]
    if sum(a.ok for a in own) < PERSON_YES:
        return None
    return min([top] + [a.distance - OWN_NO for a in own if not a.ok])


def is_control(group: str) -> bool:
    return int(group.replace("-", "")[:8], 16) % CONTROL == 0


def automatic(m: Match, answers: Sequence[Answer], top: Optional[float]) -> bool:
    if top is None or m.together or is_control(m.group) or m.runner_up - m.distance < RUNNER_UP:
        return False
    own = person_limit(answers, m.name, top)
    return own is not None and m.distance <= own


def order(matches: List[Match], answers: Sequence[Answer], top: Optional[float]) -> List[Match]:
    """Questions, la plus instructive d'abord : sauter en avant tant que les
    réponses sont « oui » (la limite suit), puis resserrer autour du premier
    « non », enfin le reste du plus net au moins net."""
    todo = sorted(matches, key=lambda m: m.distance)
    if not todo:
        return []
    checks = [m for m in todo if top is not None and m.distance <= top]
    if checks:                                 # contrôles et cas ambigus sous la limite
        return checks + [m for m in todo if m.distance > top]
    yes, wall = proven(answers)
    front = yes[-1] if yes else 0.0
    ahead = [m for m in todo if front < m.distance < (wall or ASK_MAX)]
    if not ahead:
        return todo
    step = len(ahead) // 2 if wall else min(len(todo) // 40, len(ahead) - 1)
    first = ahead[step]
    return [first] + [m for m in todo if m is not first]


def coming(matches: List[Match], answers: Sequence[Answer], cap: float = AUTO_MAX, alone=None) -> List[Match]:
    """Questions suivantes, après un « oui » puis après un « non » à la première ;
    ``alone`` : ce qui serait alors rangé sans être demandé."""
    asked, out = order(matches, answers, limit(answers, cap)[0]), []
    for ok in (True, False):
        if len(asked) > 1:
            said = [*answers, Answer(asked[0].distance, asked[0].name.casefold(), ok)]
            top = limit(said, cap)[0]
            out += order([m for m in asked[1:] if not (alone and alone(m, said, top))], said, top)[:1]
    return out


def selftest() -> None:
    A = lambda d, ok=True, p="léa": Answer(d, p, ok)
    yes = [A(.20 + i / 100) for i in range(20)]
    assert limit([]) == (None, 20) and limit(yes[:12]) == (None, 8)
    assert abs(limit(yes)[0] - .29) < 1e-9                    # 10 « oui » plus difficiles
    assert limit(yes + [A(.9)] * 40)[0] == AUTO_MAX
    twice = [A(.25, False), A(.25, False, "tom")]
    assert limit(yes + twice) == (None, 15)                   # confusions chez deux personnes
    assert abs(limit(yes + twice[:1])[0] - .29) < 1e-9        # une seule : elle est retenue...
    assert abs(person_limit(yes + twice[:1], "Léa", .29) - .22) < 1e-9
    many = [A(.2 + i / 1000) for i in range(100)]
    assert limit(many + [A(.27, False)])[0] > .28             # erreur isolée tolérée
    assert person_limit(yes, "Léa", .29) == .29 and person_limit(yes, "Tom", .29) is None
    assert abs(person_limit(yes + [A(.3, False)], "Léa", .29) - .27) < 1e-9
    assert paused(yes + twice) and not paused(yes) and not paused(yes[:5] + twice)
    assert standing(yes, "Léa", .29) == ("auto", .29, 0) and standing(yes[:1], "Léa", None) == ("few", None, 2)
    assert standing(yes[:5], "Léa", None)[0] == "waiting" and standing(yes, "Tom", .29) == ("few", None, 3)
    assert standing(yes + twice[:1], "Léa", .29)[0] == "held"
    old = [a._replace(forgiven=True) for a in yes + twice]          # remise à zéro : la personne repart de rien...
    assert person_limit(old, "Léa", .29) is None and standing(old, "Léa", .29) == ("few", None, 3)
    assert person_limit(old + yes[:2], "Léa", .29) is None and person_limit(old + yes[:3], "Léa", .29) == .29
    assert proven(old) == proven(yes + twice) and paused(old)       # ... mais l'arrêt général tient
    g = "00000001-0000-4000-8000-000000000000"
    m = Match(g, "p", "Léa", .25, .5, False)
    assert automatic(m, yes, .29) and not automatic(m, yes, None) and not automatic(m, [], .29)
    assert not automatic(m._replace(distance=.295), yes, .29)
    assert not automatic(m._replace(runner_up=.30), yes, .29)
    assert not automatic(m._replace(together=True), yes, .29)
    assert not automatic(m._replace(group="0000000f" + g[8:]), yes, .29)      # contrôle
    ms = [m._replace(group=str(i), distance=.2 + i / 1000) for i in range(400)]
    assert order(ms, [], None)[0].distance == ms[10].distance
    assert order(ms, [A(.3)], None)[0].distance > .305 and len(order(ms, [A(.3)], None)) == 400
    assert .3 < order(ms, [A(.3), A(.4, False), A(.41, False, "tom")], None)[0].distance < .41
    assert order(ms, [A(.3), A(.25, False)], None)[0].distance > .305     # un sosie : on continue
    assert order(ms, yes, .29)[0].distance == .2 and order([], yes, .29) == []
    for said in ([], [A(.3)], [A(.3), A(.4, False), A(.41, False, "tom")], yes[:-1], yes):
        rest = order(ms, said, limit(said)[0])               # la suite prévue est bien la suite
        head = rest.pop(0)
        after = [[*said, A(head.distance, ok)] for ok in (True, False)]
        assert coming(ms, said) == [order(rest, a, limit(a)[0])[0] for a in after]
    assert coming(ms[:1], []) == coming([], []) == []
    assert all(m.group not in ("0", "1", "2") for m in coming(ms, yes, alone=lambda m, *_: m.group in "012"))
    rng = np.random.default_rng(0)
    p = rng.normal(size=(5, 512))
    p /= np.linalg.norm(p, axis=1, keepdims=True)
    d = distances(np.vstack([p[:1], p[4:]]), p[:3], np.array([[0, -1], [1, -1]]))
    assert d[0] < .75 < d[1]
