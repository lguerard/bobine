"""Bobine : ranger dans Immich les visages sans nom, et corriger les mal rangés.

Dans Immich, nommer quelqu'un n'étiquette qu'un groupe de visages : les autres
groupes de la même personne restent sans nom, et il ne les compare jamais.
Cette page pose la question (« est-ce Léa ? »), fusionne sur « oui », et
apprend des réponses (learn.py) jusqu'à fusionner seule les cas aussi nets que
ceux déjà vérifiés. De la même façon, elle retrouve chez les personnes nommées
les visages de quelqu'un d'autre (strays.py) et les déplace. Tout se défait :
les visages déplacés sont notés avant.
"""

import base64
import hashlib
import hmac
import json
import os
import re
import secrets
import sys
import threading
import time
import urllib.parse
from collections import Counter
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Dict, List, Optional, Sequence

import numpy as np
import psycopg

from bobine import doubles, frigate, immich, learn, link, notify, strays
from bobine.immich import ImmichError
from bobine.learn import Answer, Match
from bobine.link import Link, UserError
from bobine.strays import Stray, spread

CONFIG_DIR = Path(os.environ.get("CONFIG_DIR", "/config"))
PORT = int(os.environ.get("BOBINE_PORT") or 8103)
VERSION = os.environ.get("BOBINE_VERSION") or "dev"
SESSION_DAYS = 180
COOKIE = "bobine={}; Path=/; HttpOnly; SameSite=Lax; Max-Age={}"
REFRESH = 3600             # nouvelles photos, noms donnés dans Immich
PAUSE = 10                 # entre deux analyses demandées à la main
RETRY = 300                # après une erreur (base pas encore démarrée...)
PER_GROUP = 12             # visages comparés par groupe sans nom
PER_PERSON = 300           # et par personne, étalés dans le temps, sans les suspects
LATER = 30 * 86400         # « je ne sais pas » : redemandé dans un mois
KEEP_ANSWERS = 5000
KEEP_UNDO = 1000
UUID = r"[0-9a-f]{8}(?:-[0-9a-f]{4}){3}-[0-9a-f]{12}"

PAGE = Path(__file__).with_name("page.html")
LOGO = Path(__file__).with_name("logo.png")
FAVICON = Path(__file__).with_name("favicon.png")
_accounts: Dict[str, "Account"] = {}
_login_lock = threading.Lock()
_wake = threading.Event()


def log(message: str) -> None:
    print(f"{time.strftime('%Y-%m-%d %H:%M:%S')} {message}", flush=True)


def write_private(path: Path, data: bytes) -> None:
    tmp = path.with_suffix(".tmp")
    fd = os.open(tmp, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
    with os.fdopen(fd, "wb") as out:
        out.write(data)
    tmp.replace(path)


class Account:
    """Un compte Immich : sa clé, ses réponses, et la comparaison du moment."""

    def __init__(self, user: str) -> None:
        self.user = user
        self.path = CONFIG_DIR / f"{user}.json"
        self.lock = threading.RLock()
        self.saved: Dict = {"key": "", "auto": True, "next": 1, "answers": [], "ignored": [], "later": {},
                            "sure": None,      # visage confirmé -> nom, en minuscules
                            "distinct": [],    # paires de personnes qui n'en sont pas une seule
                            "seen": 0,         # dernier rangement automatique vérifié
                            "names": None,     # personne -> son nom à la dernière lecture
                            "frigate": None}   # voir link.py
        if self.path.exists():
            self.saved.update(json.loads(self.path.read_text()))
        self.vectors: Dict[str, np.ndarray] = {}
        self.people: Dict[str, immich.Person] = {}
        self.groups: Dict[str, List[immich.Face]] = {}
        self.matches: List[Match] = []
        self.unmatched: List[str] = []         # sans suggestion, les plus gros d'abord
        self.strays: List[Stray] = []          # rangés chez quelqu'un, sans doute à tort
        self.fine: Dict[str, List[immich.Face]] = {}   # visages non suspects de chaque personne
        self.doubles: List[doubles.Double] = []    # personnes nommées qui n'en font peut-être qu'une
        self.close_noes: Dict[int, float] = {}
        self.ready = False
        self.dirty = True
        self.working = False
        self.checked = 0.0
        self.error = ""
        self.log = log
        self.frigate_only: Dict[str, str] = {}   # connus de Frigate et pas d'Immich
        self.link = Link(self)

    def save(self) -> None:
        answers = self.saved["answers"] = self.saved["answers"][-KEEP_ANSWERS:]
        for a in answers[:-KEEP_UNDO]:
            a["faces"] = []
        self.saved["later"] = {k: t for k, t in self.saved["later"].items() if t > time.time()}
        write_private(self.path, json.dumps(self.saved, ensure_ascii=False).encode())

    # --- ce qui a été appris ---------------------------------------------------------

    def lessons(self, moved: bool = False) -> List[Answer]:
        return [lesson for _, lesson in self.taught(moved)]

    def taught(self, moved: bool) -> List[tuple]:
        """(réponse, ce qu'elle apprend) : celles qui comptent, pour les groupes sans nom ou (``moved``) pour
        les visages mal rangés : les « oui » et « non » à une suggestion, et
        les fusions automatiques défaites. Une fusion automatique que personne
        n'a contestée n'est pas une preuve."""
        out = []
        for a in self.saved["answers"]:
            if a["distance"] is None or bool(a.get("from")) != moved:
                continue
            if a["undone"] and not a["auto"]:
                continue                       # réponse reprise : comme jamais donnée
            if a["auto"] and not a["undone"]:
                continue
            ok = a["ok"] and not a["undone"]
            distance = a["distance"] if ok else min(a["distance"], self.close_noes.get(a["id"], 9))
            out.append((a, Answer(distance, a["name"].casefold(), ok, a.get("forgiven", False))))
        return out

    def rejected(self) -> Dict[str, set]:
        out: Dict[str, set] = {}
        for a in self.saved["answers"]:
            twins = [self.people[p].name for p in a.get("twins", ()) if p in self.people]
            if a.get("from"):
                if a["done"] == "out" and not a["undone"]:       # sorti de chez cette personne
                    out.setdefault(a["person"], set()).update(n.casefold() for n in [a["from_name"], *twins] if n)
            elif a["undone"] == a["ok"] and a["name"] and (a["auto"] or not a["undone"]):
                out.setdefault(a["group"], set()).update(n.casefold() for n in [a["name"], *twins] if n)
        return out

    def follow(self, people: Dict[str, immich.Person], groups: Dict[str, List[immich.Face]]) -> None:
        """Personnes renommées ou réunies dans Immich, même pendant un arrêt :
        les réponses et les visages confirmés suivent l'identifiant, pas le nom."""
        answers, old = self.saved["answers"], self.saved["names"]
        if old is None:                        # réponses d'avant : le nom noté avec chacune
            old = {a[p]: a[n] for a in answers for p, n in (("person", "name"), ("from", "from_name")) if a.get(n)}
        home, into = {f.id: g for g, fs in groups.items() for f in fs}, {}
        for p in set(old) - set(people):       # réunie avec une autre : là où sont ses visages
            faces = [f.id for f in self.groups.get(p, ())] \
                or [f for a in answers if a["person"] == p and a["ok"] and not a["undone"] for f in a["faces"]] \
                or [f for f, name in (self.saved["sure"] or {}).items() if name == old[p].casefold()]
            votes = Counter(home[f] for f in faces if f in home and people[home[f]].name)
            if votes and 2 * max(votes.values()) > len(faces):
                into[p] = max(votes, key=votes.get)
        link = self.link.data
        same_name = lambda p: people[into[p]].name.casefold() == old[p].casefold()
        link["excluded"] = list(dict.fromkeys(into.get(p, p) for p in link["excluded"]
                                              if p not in into or same_name(p)))
        pairs = ({into.get(p, p) for p in pair} for pair in self.saved["distinct"])
        self.saved["distinct"] = [sorted(pair) for pair in pairs if len(pair) == 2]
        same: Dict[str, set] = {}
        for p, name in old.items():
            same.setdefault(name.casefold(), set()).add(into.get(p, p))
        for a in answers:
            for who, label in (("person", "name"), ("from", "from_name")):
                p = into.get(a.get(who), a.get(who))
                if not a.get(label) or p not in people:
                    continue
                a[who], name = p, people[p].name
                if not name:
                    continue
                # Deux personnes du même nom, puis plus : la réponse valait pour les deux.
                twins = {t for t in same.get(a[label].casefold(), ()) if t in people
                         and people[t].name.casefold() != name.casefold()}
                if twins:
                    a["twins"] = sorted(twins | set(a.get("twins", ())))
                a[label] = name
        for p, name in old.items():
            now = people.get(into.get(p, p))
            if now and now.name:
                self.follow_name(groups.get(now.id, []), name, now.name)
                self.link.follow_name(name, now.name, people, p in into)
        names = {**{p: n for p, n in old.items() if p in people}, **{p: x.name for p, x in people.items() if x.name}}
        if names != self.saved["names"]:
            self.saved["names"] = names
            self.save()

    # --- comparaison ---------------------------------------------------------------------

    def refresh(self) -> None:
        with immich.connect() as db:
            people = immich.people(db, self.user)
            groups: Dict[str, List[immich.Face]] = {}
            for face in immich.faces(db, self.user):
                if face.group in people:
                    groups.setdefault(face.group, []).append(face)
            sample = {g: f if people[g].name else spread(f, PER_GROUP) for g, f in groups.items()
                      if people[g].name or not people[g].hidden}
            wanted = {f.id for fs in sample.values() for f in fs}
            vectors = {i: v for i, v in self.vectors.items() if i in wanted}
            vectors.update(immich.embeddings(db, sorted(wanted - set(vectors))))
        named = [g for g in sample if people[g].name and any(f.id in vectors for f in sample[g])]
        nameless = [g for g in sample if not people[g].name and any(f.id in vectors for f in sample[g])]
        with self.lock:
            self.follow(people, groups)
            if self.saved["sure"] is None:     # réponses d'avant la 0.2
                self.saved["sure"] = {}
                for a in self.saved["answers"]:
                    if a["done"] == "merge" and not a["auto"] and not a["undone"]:
                        self.confirm(a["faces"], a["name"], vectors)
            sure = dict(self.saved["sure"])
        found, fine = self.search(people, groups, vectors, named, sure)
        table = self.compare({**sample, **{p: spread(fine[p], PER_PERSON) for p in named}}, vectors, named, nameless)
        shown = [p for p in named if not people[p].hidden]
        twice = doubles.pairs({p: people[p].name for p in shown},
                              {p: [vectors[f.id] for f in fine[p] if f.id in vectors] for p in shown},
                              {p: {f.asset for f in fine[p]} for p in shown})
        with self.lock:
            self.doubles = twice
            self.people, self.groups, self.vectors, self.fine = people, groups, vectors, fine
            # Répondu pendant la comparaison : ne pas le redemander.
            fresh = {f for f, name in self.saved["sure"].items() if sure.get(f) != name} | {
                f for a in self.saved["answers"] if a["done"] == "out" and not a["undone"] for f in a["faces"]}
            self.strays = [s for s in found if not fresh & set(s.faces)]
            self.conclude(table, named, nameless)
            self.ready, self.error, self.checked = True, "", time.time()

    @staticmethod
    def search(people, groups, vectors, named: List[str], sure: Dict[str, str]):
        """(visages mal rangés, visages non suspects de chaque personne)."""
        names = sorted({people[p].name.casefold() for p in named})
        parts: List[List[immich.Face]] = []
        owner: List[int] = []
        trusted: List[bool] = []
        biggest: Dict[int, str] = {}
        for k, name in enumerate(names):
            same = sorted((p for p in named if people[p].name.casefold() == name), key=lambda p: -len(groups[p]))
            biggest[k] = same[0]
            faces = [f for p in same for f in groups[p] if f.id in vectors]
            known = [f for f in faces if sure.get(f.id) == name]
            rest = [f for f in faces if sure.get(f.id) != name]
            cut = [[rest[i] for i in part] for part in strays.pieces(np.stack([vectors[f.id] for f in rest]))] \
                if rest else []
            if known:
                parts.append(known)
                owner.append(k)
                trusted.append(True)
            for i, part in enumerate(cut):
                parts.append(part)
                owner.append(k)
                trusted.append(i == 0 and len(part) > len(known))
        if not parts:
            return [], {}
        photos: Dict[tuple, set] = {}          # (personne, photo) -> morceaux
        for i, part in enumerate(parts):
            for f in part:
                photos.setdefault((owner[i], f.asset), set()).add(i)
        double = np.array([2 * sum(len(photos[owner[i], f.asset]) > 1 for f in part) > len(part)
                           for i, part in enumerate(parts)])
        table, good = strays.attach([np.stack([vectors[f.id] for f in part]) for part in parts],
                                    np.array(owner), np.array(trusted), double, len(names))
        fine: Dict[str, List[immich.Face]] = {p: [] for p in named}
        there = set()                          # (personne, photo) où elle est à sa place
        for i in np.flatnonzero(good):
            for f in parts[i]:
                fine[f.group].append(f)
                there.add((owner[i], f.asset))
        order = {f.id: n for p in named for n, f in enumerate(groups[p])}
        for p in named:                        # du plus ancien au plus récent ; jamais vide
            fine[p] = sorted(fine[p], key=lambda f: order[f.id]) or [f for f in groups[p] if f.id in vectors]
        found = []
        for i in np.flatnonzero(~good):
            own, best, others = float(table[i, owner[i]]), None, []
            ranks = [int(k) for k in np.argsort(table[i]) if k != owner[i]]
            for n, k in enumerate(ranks):
                shared = sum((k, f.asset) in there for f in parts[i])
                if table[i, k] > min(strays.FAR, (table[i, best[0]] if best else own) + learn.ALSO) \
                        or len(others) == 2:
                    break
                if 2 * shared > len(parts[i]):  # déjà sur ces photos, à sa place
                    continue
                if not best and not others and table[i, k] <= own - strays.GAIN:
                    best = (k, float(table[i, ranks[n + 1]]) if n + 1 < len(ranks) else 2.0, shared > 0,
                            people[biggest[ranks[n + 1]]].name if n + 1 < len(ranks) else "")
                else:
                    others.append(biggest[k])
            for p in {f.group for f in parts[i]}:   # deux personnes du même nom : une question chacune
                ids = tuple(sorted(f.id for f in parts[i] if f.group == p))
                target = biggest[best[0]] if best else ""
                found.append(Stray(ids, p, target, people[target].name if best else "", own,
                                   float(table[i, best[0]]) if best else 2.0, best[1] if best else 2.0,
                                   bool(best and best[2]), tuple(others), best[3] if best else ""))
        return found, fine

    @staticmethod
    def compare(sample, vectors, named: List[str], nameless: List[str]) -> np.ndarray:
        if not named or not nameless:
            return np.empty((len(nameless), len(named)))
        rows = np.full((len(nameless), PER_GROUP), -1)
        stack: List[np.ndarray] = []
        for i, group in enumerate(nameless):
            for j, face in enumerate(f for f in sample[group] if f.id in vectors):
                rows[i, j] = len(stack)
                stack.append(vectors[face.id])
        faces = np.stack(stack)
        return np.stack([learn.distances(
            faces, np.stack([vectors[f.id] for f in sample[p] if f.id in vectors]), rows)
            for p in named], axis=1)

    def conclude(self, table: np.ndarray, named: List[str], nameless: List[str]) -> None:
        # Fusionné pendant la lecture de la base : ne pas le redemander.
        gone = {a["group"] for a in self.saved["answers"] if a["done"] in ("merge", "rename") and not a["undone"]}
        skip, rejected = gone | set(self.saved["ignored"]), self.rejected()
        names = [self.people[p].name.casefold() for p in named]
        photos = {p: {f.asset for f in self.fine[p]} for p in named}
        column = {n: [k for k, x in enumerate(names) if x == n] for n in set(names)}
        row = {g: i for i, g in enumerate(nameless)}
        self.close_noes = {a["id"]: float(table[row[a["group"]], column[a["name"].casefold()]].min())
                           for a in self.saved["answers"]
                           if a["distance"] is not None and a["group"] in row and a["name"].casefold() in column}
        self.matches, self.unmatched = [], []
        for i, group in enumerate(nameless):
            if group in skip:
                continue
            assets = [f.asset for f in self.groups[group]]
            best, others = None, {}            # autres personnes possibles : nom -> identifiant
            for k in np.argsort(table[i]) if named else []:
                distance = float(table[i, k])
                if distance > min(learn.ASK_MAX, best.distance + learn.ALSO if best else 9) or len(others) == 2:
                    break
                if names[k] in rejected.get(group, ()) or names[k] in others \
                        or (best and names[k] == best.name.casefold()):
                    continue
                shared = sum(a in photos[named[k]] for a in assets)
                # Deux visages sur la même photo : deux personnes (sauf miroir, montage).
                if shared >= 2 and shared > len(assets) / 5:
                    continue
                if best:
                    others[names[k]] = named[k]
                    continue
                other, j = min(((float(table[i, j]), j) for j in range(len(named)) if names[j] != names[k]),
                               default=(2.0, None))
                best = Match(group, named[k], self.people[named[k]].name, distance, other, shared > 0,
                             rival="" if j is None else self.people[named[j]].name)
            if best:
                self.matches.append(best._replace(others=tuple(others.values())))
            else:
                self.unmatched.append(group)
        self.unmatched.sort(key=lambda g: -len(self.groups[g]))

    # --- actions ---------------------------------------------------------------------------

    def note(self, group: str, person: str, name: str, distance: Optional[float], ok: bool, auto=False,
             done="", faces=(), **more) -> Dict:
        entry = {"id": self.saved["next"], "at": time.time(), "group": group, "person": person, "name": name,
                 "distance": distance, "ok": ok, "auto": auto, "done": done, "faces": list(faces), "also": None,
                 "sample": [f.id for f in spread(self.groups.get(group, []), 3)], "undone": False, **more}
        self.saved["next"] += 1
        self.saved["answers"].append(entry)
        self.save()
        return entry

    def confirm(self, faces: List[str], name: str, vectors=None) -> None:
        """Ces visages sont bien ceux de ``name`` : ils servent d'exemples et ne
        seront plus mis en doute. Un groupe d'Immich peut être mélangé : seul
        son morceau principal est confirmé (``vectors``)."""
        if vectors is not None:
            faces = [f for f in faces if f in vectors]
            faces = [faces[i] for i in strays.pieces(np.stack([vectors[f] for f in faces]))[0]] if faces else []
        if self.saved["sure"] is not None:     # sinon : fait à la première comparaison
            self.saved["sure"].update(dict.fromkeys(faces, name.casefold()))

    def doubt(self, faces: List[str]) -> None:
        for f in faces:
            (self.saved["sure"] or {}).pop(f, None)

    def follow_name(self, faces: List[immich.Face], old: str, new: str) -> None:
        sure = self.saved["sure"] or {}
        if old and old.casefold() != new.casefold():
            sure.update({f.id: new.casefold() for f in faces if sure.get(f.id) == old.casefold()})

    def rename_known(self, person: immich.Person, name: str) -> None:
        """Nom changé par Bobine : sans attendre la prochaine lecture."""
        self.follow_name(self.groups.get(person.id, []), person.name, name)
        self.people[person.id] = person._replace(name=name)

    def forget(self, group: str) -> None:
        self.matches = [m for m in self.matches if m.group != group]
        self.unmatched = [g for g in self.unmatched if g != group]

    def merge(self, group: str, person: str, name: str, distance: Optional[float], auto=False) -> Dict:
        with immich.connect() as db:
            now = immich.people(db, self.user)
            faces = immich.group_faces(db, self.user, group)
            vectors = {} if auto else immich.embeddings(db, faces)
        if group not in now or now[group].name or person not in now or now[person].name != name:
            self.forget(group)
            self.wake()
            raise UserError("Ce groupe a changé dans Immich entre-temps. Voici la suite.")
        # Noté avant, confirmé après : une coupure au milieu reste réparable.
        write_private(self.path.with_suffix(".pending"), json.dumps(
            {"group": group, "person": person, "name": name, "faces": faces}).encode())
        immich.merge(self.saved["key"], person, group)
        self.confirm(faces, name, vectors)
        entry = self.note(group, person, name, distance, True, auto, "merge", faces)
        self.path.with_suffix(".pending").unlink(missing_ok=True)
        self.forget(group)
        log(f"{group} -> {person} ({len(faces)} visages, distance "
            f"{'-' if distance is None else format(distance, '.2f')}{', automatique' if auto else ''})")
        return entry

    def move(self, s: Stray, person: str, name: str, done="move", distance: Optional[float] = None,
             auto=False) -> Dict:
        """Déplacer des visages mal rangés ; ``person`` vide : nouveau groupe
        (avec ``name`` : nouvelle personne)."""
        with immich.connect() as db:
            now = immich.people(db, self.user)
            faces = immich.still_in(db, list(s.faces), s.owner)
        if s.owner not in now or len(faces) != len(s.faces) or (person and (
                person not in now or now[person].name != name)):
            self.strays = [x for x in self.strays if x is not s]
            self.wake()
            raise UserError("Ces visages ont changé dans Immich entre-temps. Voici la suite.")
        if not person:
            person = immich.new_group(self.saved["key"])
            if name:
                immich.rename(self.saved["key"], person, name)
        entry = {"group": s.faces[0], "person": person, "name": name, "distance": distance, "ok": True, "auto": auto,
                 "done": done, "faces": faces, "from": s.owner, "from_name": now[s.owner].name,
                 "sample": spread(faces, 3)}
        write_private(self.path.with_suffix(".pending"), json.dumps(entry).encode())
        immich.move(self.saved["key"], faces, person)
        if name and not auto:
            self.confirm(faces, name)
        entry = self.note(**entry)
        self.path.with_suffix(".pending").unlink(missing_ok=True)
        self.strays = [x for x in self.strays if x is not s]
        log(f"{len(faces)} visage(s) de {s.owner} -> {person}{', automatique' if auto else ''}")
        return entry

    def wake(self) -> None:
        self.dirty = True
        _wake.set()

    def set_seen(self, last) -> None:
        """Rangements automatiques vérifiés jusqu'à ``last``, le dernier montré par
        la page. Regarder n'est pas répondre : rien n'est appris."""
        with self.lock:
            if isinstance(last, int):
                self.saved["seen"] = max(self.saved["seen"], min(last, self.saved["next"] - 1))
                self.save()

    def forgive(self, name: str, moved: bool) -> Dict:
        """Oublier la retenue d'une personne, après avoir nommé son sosie. Ses
        réponses ne fixent plus SA limite : il en faut PERSON_YES nouvelles.
        Elles restent des refus, et comptent toujours pour l'arrêt général."""
        with self.lock:
            own = [a for a, lesson in self.taught(moved) if lesson.person == name.casefold() and not lesson.forgiven]
            if not any(a["undone"] or not a["ok"] for a in own):
                raise UserError(f"{name} n'est pas retenue.")
            for a in own:
                a["forgiven"] = True
            self.save()
            self.wake()
            log(f"retenue remise à zéro ({len(own)} réponses)")
            return {"said": f"C'est oublié : encore {learn.PERSON_YES} « Oui » avant l'automatique.", "undo": None}

    def paired(self) -> List[doubles.Double]:
        """Doublons à signaler : ni écartés par l'utilisateur, ni changés entre-temps."""
        return [d for d in self.doubles if sorted((d.a, d.b)) not in self.saved["distinct"]
                and all(p in self.people and self.people[p].name for p in (d.a, d.b))]

    def set_distinct(self, a: str, b: str) -> Dict:
        """Ce sont bien deux personnes : ne plus le signaler, même renommées."""
        with self.lock:
            pair = next((d for d in self.paired() if {d.a, d.b} == {a, b}), None)
            if not pair:
                raise UserError("Ces deux personnes ont changé dans Immich entre-temps.")
            self.saved["distinct"].append(sorted((a, b)))
            self.save()
            return {"said": f"Noté : {self.people[a].name} et {self.people[b].name} sont deux personnes.", "undo": None}

    def ignored(self) -> List[str]:
        """Groupes ignorés qui existent encore, sans nom, les derniers d'abord."""
        return [g for g in dict.fromkeys(reversed(self.saved["ignored"]))
                if self.groups.get(g) and not self.people[g].name and not self.people[g].hidden]

    def restore(self, group: str) -> Dict:
        with self.lock:
            if group not in self.ignored():
                raise UserError("Ce groupe n'existe plus, ou il a un nom maintenant.")
            self.saved["ignored"] = [g for g in self.saved["ignored"] if g != group]
            for a in self.saved["answers"]:    # un groupe retiré à quelqu'un (« out ») le reste
                if a["group"] == group and a["done"] == "ignore":
                    a["undone"] = True
            self.save()
            self.wake()
            return {"said": "Rétabli : je redemanderai.", "undo": None}

    def look_again(self) -> Dict:
        """« Analyser maintenant » : une seule à la fois."""
        with self.lock:
            if self.working or self.dirty:
                return {"said": "Une analyse est déjà en cours."}
            if time.time() - self.checked < PAUSE:
                return {"said": "Je viens de regarder, rien de plus pour l'instant."}
            self.wake()
            return {"said": "Je regarde les nouvelles photos…"}

    @staticmethod
    def nudge() -> None:
        _wake.set()

    def set_auto(self, on: bool) -> None:
        with self.lock:
            self.saved["auto"] = on
            self.save()
        self.wake()

    def answer(self, group: str, person: str, kind: str, raw_name="") -> Dict:
        with self.lock:
            stray = next((s for s in self.strays if s.faces[0] == group), None)
            if stray:
                if person != stray.person:
                    raise UserError("La suggestion vient de changer : regarde de nouveau.")
                entry, said = self.answer_stray(stray, kind, raw_name)
                self.wake()
                return {"said": said, "undo": entry and entry["id"]}
            match = next((m for m in self.matches if m.group == group), None)
            if not match and group not in self.unmatched:
                raise UserError("Cette question n'est plus d'actualité. Voici la suivante.")
            if match and person != match.person:
                raise UserError("La suggestion vient de changer : regarde de nouveau.")
            said = ""
            entry = None
            if kind == "yes" and match:
                entry = self.merge(group, match.person, match.name, match.distance)
                said = f"Rangé avec {match.name}."
            elif kind == "no" and match:
                entry = self.note(group, match.person, match.name, match.distance, False)
                said = f"Noté : ce n'est pas {match.name}."
                self.forget(group)             # reviendra avec la personne suivante
            elif kind == "other":
                entry, said = self.other(group, match, raw_name)
            elif kind == "unknown":
                self.saved["ignored"].append(group)
                entry = self.note(group, match.person if match else "", match.name if match else "",
                                  match.distance if match else None, False, done="ignore")
                said = "Noté : je ne redemanderai pas."
                self.forget(group)
            elif kind == "later":
                self.saved["later"][group] = time.time() + LATER
                self.save()
                return {"said": "Je redemanderai plus tard.", "undo": None}
            else:
                raise UserError("Réponse inconnue.")
            self.wake()
            return {"said": said, "undo": entry["id"]}

    def answer_stray(self, s: Stray, kind: str, raw_name) -> tuple:
        """Visages rangés chez ``s.owner``. yes : ils sont à la personne proposée ;
        stay : ils sont bien à leur place ; no : pas à leur place, sans plus."""
        owner = self.people[s.owner].name
        if kind == "later":
            self.saved["later"].update(dict.fromkeys(s.faces, time.time() + LATER))
            self.save()
            return None, "Je redemanderai plus tard."
        if kind == "other":
            name, same = self.called(raw_name)
            if name.casefold() == owner.casefold():
                kind = "stay"
            elif s.person and name.casefold() == s.name.casefold():
                kind = "yes"
        if kind == "yes" and s.person:
            return self.move(s, s.person, s.name, distance=s.distance), f"Déplacé chez {s.name}."
        if kind == "stay":
            entry = self.note(s.faces[0], s.person, s.name, s.distance if s.person else None, False, done="keep",
                              faces=s.faces, **{"from": s.owner, "from_name": owner, "sample": spread(s.faces, 3)})
            self.confirm(list(s.faces), owner)
            self.save()
            self.strays = [x for x in self.strays if x is not s]
            return entry, f"Noté : c'est bien {owner}."
        if kind == "other":
            entry = self.move(s, same.id if same else "", same.name if same else name)
            said = f"Déplacé chez {same.name}." if same else f"{name} : nouvelle personne."
        elif kind in ("no", "unknown"):
            entry, said = self.move(s, "", "", "out"), f"Retiré de {owner}."
            if kind == "unknown":
                self.saved["ignored"].append(entry["person"])
        else:
            raise UserError("Réponse inconnue.")
        if s.person:                           # la suggestion était fausse : ça compte
            entry["also"] = self.note(s.faces[0], s.person, s.name, s.distance, False,
                                      **{"from": s.owner, "from_name": owner, "sample": entry["sample"]})["id"]
        self.save()
        return entry, said

    def called(self, raw_name) -> tuple:
        """(prénom écrit, personne qui le porte déjà ou None)."""
        name = " ".join(str(raw_name or "").split())
        if not 1 <= len(name) <= 80 or not name.isprintable():
            raise UserError("Écris un prénom.")
        same = [p for p in self.people.values() if p.name.casefold() == name.casefold() and p.id in self.groups]
        return name, max(same, key=lambda p: len(self.groups[p.id])) if same else None

    def other(self, group: str, match: Optional[Match], raw_name) -> tuple:
        name, target = self.called(raw_name)
        if match and name.casefold() == match.name.casefold():
            return self.merge(group, match.person, match.name, match.distance), f"Rangé avec {match.name}."
        if target:
            # Distance non notée : ce n'était pas une suggestion à confirmer.
            entry, said = self.merge(group, target.id, target.name, None), f"Rangé avec {target.name}."
        else:
            with immich.connect() as db:
                now = immich.people(db, self.user).get(group)
            if not now or now.name:
                self.forget(group)
                self.wake()
                raise UserError("Ce groupe a changé dans Immich entre-temps. Voici la suite.")
            immich.rename(self.saved["key"], group, name)
            entry, said = self.note(group, group, name, None, True, done="rename"), f"{name} : nouvelle personne."
            self.forget(group)
        if match:                              # la suggestion était fausse : ça compte
            entry["also"] = self.note(group, match.person, match.name, match.distance, False)["id"]
            self.save()
        return entry, said

    def undo(self, number: int) -> Dict:
        with self.lock:
            entry = next((a for a in self.saved["answers"] if a["id"] == number and not a["undone"]), None)
            if not entry or (entry["done"] == "merge" and not entry["faces"]):
                raise UserError("Trop ancien pour être annulé ici.")
            if entry["done"] in ("move", "out"):
                self.move_back(entry)
            elif entry["done"] == "keep":
                self.doubt(entry["faces"])
            elif entry["done"] == "merge":
                with immich.connect() as db:
                    faces = immich.still_in(db, entry["faces"], entry["person"])
                if not faces:
                    raise UserError("Ces visages ont déjà été déplacés dans Immich.")
                old = entry["group"]
                new = immich.split(self.saved["key"], faces)
                self.doubt(faces)
                for a in self.saved["answers"]:   # les « non » déjà donnés suivent le groupe
                    if a["group"] == old:
                        a["group"] = new
            elif entry["done"] == "rename":
                with immich.connect() as db:
                    now = immich.people(db, self.user).get(entry["group"])
                if not now or now.name != entry["name"]:
                    raise UserError("Cette personne a changé dans Immich entre-temps.")
                immich.rename(self.saved["key"], entry["group"], "")
            elif entry["done"] == "ignore":
                self.saved["ignored"] = [g for g in self.saved["ignored"] if g != entry["group"]]
            entry["undone"] = True
            for a in self.saved["answers"]:
                if a["id"] == entry["also"]:
                    a["undone"] = True
            self.save()
            self.wake()
            log(f"réponse {number} annulée")
            return {"said": "Compris, je serai plus prudent." if entry["auto"] else "Annulé.", "undo": None}

    def move_back(self, entry: Dict) -> None:
        """Rendre des visages à la personne chez qui ils étaient."""
        key, new = self.saved["key"], entry["person"]
        with immich.connect() as db:
            faces = immich.still_in(db, entry["faces"], new)
            now = immich.people(db, self.user)
            left = set(immich.group_faces(db, self.user, new)) - set(faces)
        if not faces:
            raise UserError("Ces visages ont déjà été déplacés dans Immich.")
        if entry["from"] not in now:
            raise UserError(f"{entry['from_name']} n'existe plus dans Immich.")
        immich.move(key, faces, entry["from"])
        if not left and new in now and now[new].name:
            immich.rename(key, new, "")        # personne créée ici, vide : Immich l'effacera
        self.saved["ignored"] = [g for g in self.saved["ignored"] if g != new]
        self.doubt(faces)
        if entry["auto"]:                      # erreur : ces visages étaient à leur place
            self.confirm(faces, entry["from_name"])

    def run_automatic(self) -> int:
        """Déplacer et fusionner ce qui est plus net que ce qui a été vérifié."""
        count = 0
        while True:
            with self.lock:
                lessons = self.lessons(moved=True)
                top, _ = learn.limit(lessons, 1 - strays.AUTO_GAIN)
                stray = next((s for s in sorted(self.strays, key=lambda s: s.distance)
                              if self.saved["auto"] and strays.automatic(s, lessons, top)), None)
                if not stray:
                    break
                try:
                    self.move(stray, stray.person, stray.name, distance=stray.distance, auto=True)
                    count += 1
                except UserError:
                    pass                       # changé dans Immich : écarté par move()
        while True:
            with self.lock:                    # une à la fois : une réponse peut tout changer
                lessons = self.lessons()
                top, _ = learn.limit(lessons)
                match = next((m for m in sorted(self.matches, key=lambda m: m.distance)
                              if self.saved["auto"] and learn.automatic(m, lessons, top)), None)
                if not match:
                    return count
                try:
                    self.merge(match.group, match.person, match.name, match.distance, auto=True)
                    count += 1
                except UserError:
                    pass                       # changé dans Immich : écarté par merge()

    # --- page ---------------------------------------------------------------------------------

    def near(self, match: Match) -> List[str]:
        """Photos de la personne les plus proches du groupe : de quoi comparer."""
        return self.closest([f.id for f in self.groups[match.group]], match.person)

    def closest(self, ids: Sequence[str], person: str) -> List[str]:
        mine = [self.vectors[f] for f in ids if f in self.vectors]
        faces = [f for f in self.fine.get(person, []) if f.id in self.vectors]
        if not mine or not faces:
            return []
        sims = np.stack([self.vectors[f.id] for f in faces]) @ np.mean(mine, axis=0)
        return [faces[i].id for i in np.argsort(-sims)[:4]]

    def choices(self, ids: Sequence[str], persons: Sequence[str]) -> List[Dict]:
        """Autres personnes possibles, avec leur visage le plus proche."""
        return [{"name": self.people[p].name, "face": next(iter(self.closest(ids, p)), "")} for p in persons]

    def known(self) -> List[Dict]:
        """Noms déjà donnés, les plus présents d'abord, avec un visage récent."""
        sizes: Dict[str, int] = {}
        faces: Dict[str, str] = {}
        for p in sorted(self.people.values(), key=lambda p: -len(self.groups.get(p.id, ()))):
            if p.name and p.id in self.groups:
                sizes[p.name] = sizes.get(p.name, 0) + len(self.groups[p.id])
                if self.fine.get(p.id):
                    faces.setdefault(p.name, self.fine[p.id][-1].id)
        return [{"name": n, "face": faces.get(n, ""), "frigate": False} for n in sorted(sizes, key=lambda n: -sizes[n])] \
            + [{"name": n, "face": "", "frigate": True} for n in sorted(self.frigate_only.values())]

    def learning(self) -> Dict:
        """Ce qui est appris de chaque personne, pour les groupes sans nom et
        pour les visages mal rangés : deux apprentissages séparés."""
        with self.lock:
            later, out = {g for g, t in self.saved["later"].items() if t > time.time()}, {}
            for kind, moved, cap, todo in (
                    ("groups", False, learn.AUTO_MAX, [m for m in self.matches if m.group not in later]),
                    ("strays", True, 1 - strays.AUTO_GAIN, [s for s in self.strays
                                                            if s.person and not later & set(s.faces)])):
                lessons = self.lessons(moved)
                top, need = learn.limit(lessons, cap)
                out[kind] = {"need": need, "paused": learn.paused(lessons), "people": {}}
                for name in {n["name"].casefold() for n in self.known() if not n["frigate"]}:
                    state, own, few = learn.standing(lessons, name, top)
                    near = [m.near if moved else m.distance for m in todo if m.name.casefold() == name]
                    rivals = Counter(m.rival for m, d in zip([m for m in todo if m.name.casefold() == name], near)
                                     if m.runner_up - d < learn.RUNNER_UP)
                    out[kind]["people"][name] = {"state": state, "need": few,
                                                 "alike": None if own is None else round(100 * (1 - own)),
                                                 "rivals": rivals.most_common(3)}
            return {"people": [{"name": n["name"], "face": n["face"],
                                **{kind: out[kind]["people"][n["name"].casefold()] for kind in out}}
                               for n in self.known() if not n["frigate"]],
                    **{kind: {k: out[kind][k] for k in ("need", "paused")} for kind in out}}

    def about(self, who: str, *names: str) -> bool:
        return not who or who in {n.casefold() for n in names}

    def stray_question(self, later: set, who: str) -> Dict:
        """D'abord ceux qui ressemblent à quelqu'un d'autre, puis les isolés."""
        lessons = self.lessons(moved=True)
        top, need = learn.limit(lessons, 1 - strays.AUTO_GAIN)
        every = [s for s in self.strays if not later & set(s.faces)]
        todo = [s for s in every if self.about(who, s.name, self.people[s.owner].name)]
        lost = sorted((s for s in todo if not s.person), key=lambda s: -len(s.faces))
        asked = learn.order([s for s in todo if s.person], lessons, top) + lost
        show = lambda s: {"group": s.faces[0], "count": len(s.faces), "faces": spread(s.faces, 8),
                          "person": s.person, "name": s.name, "from": s.owner, "owner": self.people[s.owner].name,
                          "near": self.closest(s.faces, s.person) if s.person else [],
                          "own": self.closest(s.faces, s.owner), "others": self.choices(s.faces, s.others)}
        named = asked[:len(asked) - len(lost)]
        after = learn.coming(named, lessons, 1 - strays.AUTO_GAIN, self.saved["auto"] and strays.automatic)
        return {"left": len(every), "asked": len(asked), "paused": learn.paused(lessons), "faces": sum(len(s.faces) for s in todo), "need": need,
                "question": show(asked[0]) if asked else None,
                "prefetch": self.images(map(show, after or lost[not named:][:1]))}

    def group_question(self, group: str, match: Optional[Match]) -> Dict:
        ids = [f.id for f in self.groups[group]]
        return {"group": group, "photos": len({f.asset for f in self.groups[group]}), "faces": spread(ids, 4),
                "person": match.person if match else "", "name": match.name if match else "",
                "near": self.near(match) if match else [], "others": self.choices(ids, match.others) if match else []}

    @staticmethod
    def images(questions) -> List[str]:
        """Images des questions suivantes, à charger d'avance."""
        return list(dict.fromkeys(f if f[0] == "/" else f"/face/{f}" for q in questions
                                  for f in q["faces"] + q["near"] + q.get("own", [])))

    def state(self, who="") -> Dict:
        """``who`` : seulement les questions sur cette personne ; ignoré si elle n'existe pas."""
        with self.lock:
            names = self.known()
            person = next((n["name"] for n in names if n["name"].casefold() == who.casefold()
                           and not n["frigate"]), "")
            who = person.casefold()
            now = time.time()
            later = {g for g, t in self.saved["later"].items() if t > now}
            lessons = self.lessons()
            top, need = learn.limit(lessons)
            left = [m for m in self.matches if m.group not in later]
            nameless = [g for g in self.unmatched if g not in later]
            asked = learn.order([m for m in left if self.about(who, m.name)], lessons, top)
            unmatched = [] if who else nameless
            question = self.group_question(asked[0].group, asked[0]) if asked \
                else self.group_question(unmatched[0], None) if unmatched else None
            after = [(m.group, m) for m in learn.coming(asked, lessons, alone=self.saved["auto"] and learn.automatic)] \
                or [(g, None) for g in unmatched[not asked:][:1]]
            answers = self.saved["answers"]
            auto, seen, ignored = [a for a in answers if a["auto"]], self.saved["seen"], self.ignored()
            kept = [a for a in reversed(auto) if not a["undone"] and a["faces"]]
            linked = {a["also"] for a in answers}      # le « non » d'une même réponse s'annule avec elle
            show = lambda a: {"from_name": "", **{k: v for k, v in a.items() if k in (
                "id", "at", "name", "ok", "done", "sample", "undone", "from_name")}}
            group_autos = [a for a in auto if not a.get("from")]
            stray_autos = [a for a in auto if a.get("from")]
            return {"ready": self.ready, "working": self.working or self.dirty, "error": self.error,
                    "immich": immich.PUBLIC_URL,
                    "auto": self.saved["auto"], "paused": learn.paused(lessons), "need": need, "of": learn.NEED,
                    "person": person, "left": len(left), "nameless": len(nameless), "asked": len(asked),
                    "question": question,
                    "prefetch": self.images(self.group_question(*x) for x in after),
                    "names": names,
                    "frigate": self.link.state() if link_allowed(self) else None,
                    "strays": {**self.stray_question(later, who),
                               "auto": sum(not a["undone"] for a in stray_autos),
                               "wrong": sum(a["undone"] for a in stray_autos),
                               "you": sum(a["done"] in ("move", "out") and not a["auto"] and not a["undone"]
                                          for a in answers)},
                    "stats": {"auto": sum(not a["undone"] for a in group_autos),
                              "wrong": sum(a["undone"] for a in group_autos),
                              "you": sum(a["done"] == "merge" and not a["auto"] and not a["undone"] for a in answers)},
                    "autos": [{**show(a), "new": a["id"] > seen} for a in kept[:40]],
                    "unseen": sum(a["id"] > seen for a in kept),
                    "doubles": [{"name": d.name, "people": [
                        {"id": p, "name": self.people[p].name, "count": len(self.groups.get(p, ())),
                         "sample": [f.id for f in spread(self.fine.get(p, []), 2)]} for p in (d.a, d.b)]}
                        for d in self.paired()[:5]],
                    "ignored": {"count": len(ignored), "groups": [
                        {"group": g, "count": len(self.groups[g]), "sample": [f.id for f in spread(self.groups[g], 4)]}
                        for g in ignored[:40]]},
                    "recent": [show(a) for a in reversed(answers) if not a["auto"] and not a["undone"]
                               and a["id"] not in linked][:6]}

    def due(self) -> bool:
        return bool(self.saved["key"]) and (
            self.dirty or time.time() - self.checked > (RETRY if self.error else REFRESH))

    def work(self) -> None:
        self.working, self.dirty = True, False
        try:
            self.recover()
            for _ in range(20):                # chaque vague de fusions en rend d'autres évidentes
                self.refresh()
                count = self.run_automatic()
                if not count:
                    break
                log(f"{count} rangement(s) automatique(s)")
        except ImmichError as exc:
            self.error = str(exc)
            log(str(exc))
        except (psycopg.errors.UndefinedColumn, psycopg.errors.UndefinedTable) as exc:
            self.error = "La base d'Immich a changé de forme : cette page doit être mise à jour."
            log(str(exc))
        except Exception as exc:
            self.error = "Comparaison impossible, voir docker logs bobine."
            log(f"comparaison impossible : {exc!r}")
        finally:
            self.checked = time.time()
            self.working = False

    def recover(self) -> None:
        """Changement fait par Immich mais pas encore noté (arrêt entre les deux)."""
        path = self.path.with_suffix(".pending")
        with self.lock:
            if not path.exists():
                return
            p = json.loads(path.read_text())
            if p.get("from"):
                with immich.connect() as db:
                    p["faces"] = immich.still_in(db, p["faces"], p["person"])
                if p["faces"]:
                    self.note(**p)
                    if p["name"] and not p["auto"]:
                        self.confirm(p["faces"], p["name"])
                        self.save()
                path.unlink()
                return
            with immich.connect() as db:
                merged = p["group"] not in immich.people(db, self.user) and \
                    immich.still_in(db, p["faces"], p["person"])
            if merged:
                self.note(p["group"], p["person"], p["name"], None, True, False, "merge", p["faces"])
            path.unlink()


def link_allowed(account: Account) -> bool:
    """Frigate n'a qu'une bibliothèque : un seul compte peut y être relié."""
    return bool(frigate.URL) and not any(a.link.on for a in _accounts.values() if a is not account)


def photo_details(key: str, face: str, asset: str) -> Dict:
    with immich.connect() as db:
        at = immich.photo_time(db, asset)
    return {"asset": asset, "at": at, "frame": immich.face_frame(key, face, asset)}


def image_type(data: bytes) -> str:
    """Immich fait ses aperçus en JPEG ou en WebP, selon ses réglages."""
    return "image/webp" if data[8:12] == b"WEBP" else "image/jpeg"


def linked(action, claim=None):
    """Demande réservée au compte relié à Frigate."""
    def run(account: Account, body: Dict):
        with _login_lock:                      # deux comptes à la fois : un seul gagne
            if not link_allowed(account):
                raise UserError("Frigate est déjà relié à un autre compte.")
            if claim:
                claim(account, body)
        return action(account, body)
    return run


# Ce que la page peut demander, une fois connectée : (compte, demande) -> réponse.
GET = {"/api/state": lambda a, q: a.state(q.get("person", "")), "/api/learning": lambda a, q: a.learning(),
       "/api/frigate/people": linked(lambda a, q: a.link.choice())}
GET_FACE = {                                   # suivi d'un visage du compte : (clé, visage, photo) -> réponse
    "/face/": immich.face_image,
    "/photo/": lambda key, face, asset: immich.preview(key, asset),
    "/api/photo/": photo_details,
}
POST = {
    "/api/answer": lambda a, b: a.answer(str(b.get("group")), str(b.get("person") or ""), str(b.get("kind")),
                                         b.get("name")),
    "/api/undo": lambda a, b: a.undo(int(b.get("id") or 0)),
    "/api/seen": lambda a, b: a.set_seen(b.get("last")),
    "/api/restore": lambda a, b: a.restore(str(b.get("group"))),
    "/api/distinct": lambda a, b: a.set_distinct(str(b.get("a")), str(b.get("b"))),
    "/api/forgive": lambda a, b: a.forgive(str(b.get("name") or ""), b.get("moved") is True),
    "/api/refresh": lambda a, b: a.look_again(),
    "/api/auto": lambda a, b: a.set_auto(b.get("on") is True),
    "/api/frigate/link": linked(lambda a, b: a.nudge(), lambda a, b: a.link.switch(b.get("on") is True)),
    "/api/frigate/answer": linked(lambda a, b: a.link.answer(
        str(b.get("id")), str(b.get("guess") or ""), str(b.get("kind")), b.get("name"))),
    "/api/frigate/undo": linked(lambda a, b: a.link.undo(int(b.get("id") or 0))),
    "/api/frigate/include": linked(lambda a, b: a.link.include(str(b.get("key")), b.get("on") is True)),
    "/api/frigate/sync": linked(lambda a, b: a.link.sync()),
    "/api/frigate/back": linked(lambda a, b: a.link.put_back(str(b.get("key")))),
}


def tell(watch: notify.Watch) -> None:
    """Ce qui mérite une notification, tous comptes réunis."""
    accounts = [a for a in list(_accounts.values()) if a.saved["key"]]
    linked = [a for a in accounts if a.link.on]
    # Pas encore vérifié (démarrage, reprise demandée) : on ne sait pas, donc pas « rétabli ».
    stuck = any(a.error for a in accounts) or (False if all(a.checked and not a.dirty for a in accounts) else None)
    lost = any(a.link.error for a in linked) or (
        False if linked and all(a.link.looked and not a.link.again for a in linked) else None)
    watch.look({"immich": stuck, "frigate": None if stuck else lost},
               [t for a in linked for t in a.link.waiting()])


def worker() -> None:
    watch = notify.Watch(CONFIG_DIR / "notify.json", write_private, log)
    while True:
        _wake.wait(60)
        _wake.clear()
        time.sleep(1)                          # plusieurs réponses à la suite : une comparaison
        for account in list(_accounts.values()):
            if account.due():
                account.work()
                account.link.again = True
            if account.link.error and time.time() - account.link.looked > RETRY:
                account.link.again = True
            if account.link.on and account.link.again and account.ready and not account.error:
                try:
                    account.link.work()
                except Exception as exc:       # ne doit pas arrêter le rangement d'Immich
                    account.link.error = "Lien avec Frigate interrompu, voir docker logs bobine."
                    log(f"lien avec Frigate : {exc!r}")
        if notify.TARGET:
            try:
                tell(watch)
            except Exception as exc:           # une notification n'arrête rien
                log(f"notification impossible ({type(exc).__name__})")


# --- connexion -----------------------------------------------------------------------------------

def secret() -> bytes:
    path = CONFIG_DIR / "secret"
    if not path.exists():
        write_private(path, secrets.token_bytes(32))
    return path.read_bytes()


def make_token(user: str, now: float) -> str:
    text = base64.urlsafe_b64encode(f"{int(now + SESSION_DAYS * 86400)} {user}".encode()).decode()
    return f"{text}.{hmac.new(secret(), text.encode(), hashlib.sha256).hexdigest()}"


def token_user(token: str, now: float) -> Optional[str]:
    text, _, mac = token.partition(".")
    if not hmac.compare_digest(mac.encode(), hmac.new(secret(), text.encode(), hashlib.sha256).hexdigest().encode()):
        return None
    until, user = base64.urlsafe_b64decode(text).decode().split(" ")
    return user if int(until) > now else None


def login(email: str, password: str) -> str:
    with _login_lock:
        who = immich.login(email, password)
        if not who:
            time.sleep(1)                      # ralentit qui essaierait des mots de passe
            raise UserError("Adresse ou mot de passe Immich incorrect.")
        user = str(who["userId"])
        if not re.fullmatch(UUID, user):
            raise ImmichError("Réponse inattendue d'Immich.")
        try:
            account = _accounts.setdefault(user, Account(user))
            with account.lock:
                if not account.saved["key"] or not immich.key_works(account.saved["key"]):
                    account.saved["key"] = immich.new_key(who["accessToken"])
                    account.save()
        finally:
            immich.logout(who["accessToken"])
        account.wake()
        return make_token(user, time.time())


# --- serveur ---------------------------------------------------------------------------------------

class Handler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"
    timeout = 60

    def log_message(self, *args) -> None:
        pass

    def reply(self, status: int, body, ctype: str = "application/json", **headers) -> None:
        data = body if isinstance(body, bytes) else json.dumps(body, ensure_ascii=False).encode()
        self.send_response(status)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(data)))
        self.send_header("X-Content-Type-Options", "nosniff")
        self.send_header("Referrer-Policy", "no-referrer")
        self.send_header("Content-Security-Policy",
                         "default-src 'none'; img-src 'self'; connect-src 'self'; "
                         "style-src 'unsafe-inline'; script-src 'unsafe-inline'; "
                         "base-uri 'none'; form-action 'none'; frame-ancestors 'none'")
        headers.setdefault("Cache_Control", "no-store")
        for key, value in headers.items():
            self.send_header(key.replace("_", "-"), value)
        self.end_headers()
        self.wfile.write(data)

    def account(self) -> Optional[Account]:
        match = re.search(r"(?:^|;\s*)bobine=([^;]+)", self.headers.get("Cookie") or "")
        try:
            return _accounts.get(token_user(match[1], time.time()) or "") if match else None
        except ValueError:
            return None

    def guarded(self, action) -> None:
        try:
            action()
        except UserError as exc:
            self.reply(400, {"error": str(exc)})
        except (ImmichError, frigate.FrigateError) as exc:
            log(str(exc))
            self.reply(502, {"error": str(exc)})
        except (BrokenPipeError, ConnectionResetError):
            pass
        except Exception as exc:
            log(f"erreur {self.path}: {exc!r}")
            self.reply(500, {"error": "Erreur interne, voir docker logs bobine."})

    def do_GET(self) -> None:
        self.guarded(self.get)

    def get(self) -> None:
        path = self.path.split("?")[0]
        if path == "/":
            return self.reply(200, PAGE.read_bytes().replace(b"{{version}}", VERSION.encode()), "text/html; charset=utf-8")
        if path == "/health":
            return self.reply(200, {"version": VERSION})
        if path == "/logo.png":
            return self.reply(200, LOGO.read_bytes(), "image/png",
                              Cache_Control="public, max-age=86400")
        if path in ("/favicon.png", "/favicon.ico"):
            return self.reply(200, FAVICON.read_bytes(), "image/png",
                              Cache_Control="public, max-age=86400")
        account = self.account()
        if not account:
            return self.reply(401, {"error": "Connexion nécessaire."})
        if path in GET:
            query = dict(urllib.parse.parse_qsl(urllib.parse.urlsplit(self.path).query))
            return self.reply(200, GET[path](account, query))
        face = re.fullmatch(rf"(/.+/)({UUID})", path)
        if face and face[1] in GET_FACE:
            with immich.connect() as db:
                asset = immich.own_face(db, account.user, face[2])
            data = GET_FACE[face[1]](account.saved["key"], face[2], asset) if asset else None
            if isinstance(data, dict):
                return self.reply(200, data)
            if data:
                return self.reply(200, data, image_type(data), Cache_Control="private, max-age=86400")
        shot = re.fullmatch(r"/camera/([^/]+)/([^/]+)", path)
        if shot and account.link.has(*map(urllib.parse.unquote, shot.groups())):
            return self.reply(200, frigate.image(*map(urllib.parse.unquote, shot.groups())), "image/webp",
                              Cache_Control="private, max-age=86400")
        self.reply(404, {"error": "Introuvable."})

    def do_POST(self) -> None:
        self.guarded(self.post)

    def post(self) -> None:
        length = int(self.headers.get("Content-Length") or 0)
        if not 0 <= length <= 65536:
            self.close_connection = True
            return self.reply(413, {"error": "Requête trop longue."})
        raw = self.rfile.read(length)
        # Un autre site ouvert dans le navigateur ne peut pas répondre à notre place.
        origin = self.headers.get("Origin")
        if not (self.headers.get("Content-Type") or "").startswith("application/json") \
                or self.headers.get("Sec-Fetch-Site") not in (None, "same-origin") \
                or (origin and urllib.parse.urlsplit(origin).netloc != self.headers.get("Host")):
            return self.reply(403, {"error": "Requête refusée."})
        try:
            body = json.loads(raw)
        except ValueError:
            body = None
        if not isinstance(body, dict):
            return self.reply(400, {"error": "Requête illisible."})
        if self.path == "/api/login":
            token = login(str(body.get("email") or ""), str(body.get("password") or ""))
            return self.reply(200, {}, Set_Cookie=COOKIE.format(token, SESSION_DAYS * 86400))
        if self.path == "/api/logout":         # même si la session n'est plus valable
            return self.reply(200, {}, Set_Cookie=COOKIE.format("", 0))
        account = self.account()
        if not account:
            return self.reply(401, {"error": "Connexion nécessaire."})
        action = POST.get(self.path)
        if not action:
            return self.reply(404, {"error": "Introuvable."})
        self.reply(200, action(account, body) or {})


def selftest() -> None:
    """Le reste, avec un Immich en mémoire : selftest.py."""
    global CONFIG_DIR
    import contextlib
    import tempfile
    from unittest import mock
    from bobine import selftest as more
    learn.selftest()
    strays.selftest()
    frigate.selftest()
    link.selftest()
    doubles.selftest()
    notify.selftest()
    assert spread(list(range(10)), 4) == [0, 3, 6, 9] and spread([1], 4) == [1]
    with tempfile.TemporaryDirectory() as tmp:
        CONFIG_DIR = Path(tmp)
        user, now = "00000000-0000-4000-8000-000000000001", time.time()
        token = make_token(user, now)
        assert token_user(token, now) == user and token_user(token, now + SESSION_DAYS * 86400 + 1) is None
        assert token_user("x" + token, now) is None and token_user("", now) is None
        account = Account(user)
        yes = account.note("g1", "p", "Léa", .3, True, done="merge", faces=["f"])
        auto = account.note("g2", "p", "Léa", .25, True, auto=True, done="merge", faces=["f"])
        account.note("g3", "p", "Léa", .5, False)
        account.note("g4", "p", "Léa", None, True, done="merge")
        assert account.lessons() == [Answer(.3, "léa", True), Answer(.5, "léa", False)]
        assert account.rejected() == {"g3": {"léa"}}
        account.note("f1", "m", "Marie", .4, True, done="move", faces=["f1"], **{"from": "p", "from_name": "Léa"})
        account.note("f2", "g9", "", None, True, done="out", faces=["f2"], **{"from": "p", "from_name": "Léa"})
        assert account.lessons(moved=True) == [Answer(.4, "marie", True)] and len(account.lessons()) == 2
        assert account.rejected() == {"g3": {"léa"}, "g9": {"léa"}}
        del account.saved["answers"][4:]
        auto["undone"] = True                  # erreur de l'automatique : un « non » de plus
        yes["undone"] = True                   # réponse reprise : ne compte plus
        assert account.lessons() == [Answer(.25, "léa", False), Answer(.5, "léa", False)]
        assert account.rejected() == {"g2": {"léa"}, "g3": {"léa"}}
        assert Account(user).saved["next"] == 7
        yes["also"] = account.note("g9", "p", "Léa", .5, False)["id"]    # annulé avec l'autre, pas seul
        assert yes["also"] not in {a["id"] for a in account.state()["recent"]}
        account.saved["key"], account.dirty, account.checked = "k", False, now - RETRY - 60
        assert not account.due()
        account.error = "La base ne répond pas"
        assert account.due()
        # Renommée pendant un arrêt : les « non » restent, y compris pour son homonyme d'alors.
        P, F = immich.Person, immich.Face
        account = Account(user)
        account.saved.update(answers=[], sure={"f": "léa", "z": "léa"}, names=None)
        account.link.data.update(off=["léa"], no={"e": ["léa"]})
        account.note("g", "p", "Léa", .4, False)
        account.note("h", "q", "Léa", .4, True, done="merge", faces=["z"])
        account.note("o", "o", "", None, True, done="out", faces=["o"], **{"from": "p", "from_name": "Léa"})
        account.people = {"p": P("p", "Léa M", False), "q": P("q", "Léa", False), "g": P("g", "", False)}
        account.follow(account.people, {"p": [F("f", "p", "a")], "q": [F("z", "q", "b")]})
        assert account.rejected() == {"g": {"léa m", "léa"}, "o": {"léa m", "léa"}}
        assert account.lessons() == [Answer(.4, "léa m", False), Answer(.4, "léa", True)]
        assert account.saved["sure"] == {"f": "léa m", "z": "léa"} == Account(user).saved["sure"]
        assert account.link.data["off"] == ["léa", "léa m"] and account.link.data["no"] == {"e": ["léa", "léa m"]}
        # Réunie avec une autre : ses réponses passent à celle qui a reçu ses visages.
        account.people = {"p": P("p", "Léa M", False)}
        account.follow(account.people, {"p": [F("f", "p", "a"), F("z", "p", "b")]})
        assert [(a["person"], a["name"]) for a in account.saved["answers"][:2]] == [("p", "Léa M")] * 2
        assert account.saved["sure"] == {"f": "léa m", "z": "léa m"} and account.saved["names"] == {"p": "Léa M"}
        assert account.link.data["off"] == ["léa m"]
        # Un groupe nommé dans Immich entre-temps n'est pas renommé.
        account.groups, account.unmatched = {"g": [F("g1", "g", "c")]}, ["g"]
        with mock.patch.multiple(immich, connect=contextlib.nullcontext, rename=mock.Mock(),
                                 people=lambda db, user: {"g": P("g", "Zoé", False)}):
            try:
                account.answer("g", "", "other", "Tom")
                raise AssertionError
            except UserError:
                assert not immich.rename.called and account.unmatched == []
        assert all(p.stat().st_mode & 0o77 == 0 for p in CONFIG_DIR.iterdir())
    more.run()
    print("selftest OK")


def main() -> None:
    if "--selftest" in sys.argv:
        selftest()
        sys.exit()
    try:
        secret()
    except PermissionError:
        log(f"{CONFIG_DIR} n'est pas inscriptible : donne ce dossier à l'utilisateur "
            f"du conteneur (sudo chown -R {os.getuid()}:{os.getgid()} <dossier>)")
        sys.exit(1)
    for file in CONFIG_DIR.glob("*.json"):
        if re.fullmatch(UUID, file.stem):
            _accounts[file.stem] = Account(file.stem)
    threading.Thread(target=worker, daemon=True).start()
    _wake.set()
    if os.environ.get("IMMICH_PUBLIC_URL") and not immich.PUBLIC_URL:
        log("IMMICH_PUBLIC_URL ignorée : elle doit commencer par http:// ou https://")
    if any(notify.GIVEN) and not notify.TARGET:
        log("Notifications coupées : vérifie NTFY_URL (http:// ou https://), NTFY_TOPIC et NTFY_TOKEN")
    log(f"Bobine {VERSION}, page sur le port {PORT}, Immich : {immich.URL}")
    ThreadingHTTPServer(("", PORT), Handler).serve_forever()
