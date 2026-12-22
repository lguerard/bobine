"""Bobine : ranger dans Immich les visages restés sans nom.

Dans Immich, nommer quelqu'un n'étiquette qu'un groupe de visages : les autres
groupes de la même personne restent sans nom, et il ne les compare jamais.
Cette page pose la question (« est-ce Léa ? »), fusionne sur « oui », et
apprend des réponses (learn.py) jusqu'à fusionner seule les cas aussi nets que
ceux déjà vérifiés. Tout se défait : les visages déplacés sont notés avant.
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
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np
import psycopg

from bobine import immich, learn
from bobine.immich import ImmichError
from bobine.learn import Answer, Match

CONFIG_DIR = Path(os.environ.get("CONFIG_DIR", "/config"))
PORT = int(os.environ.get("BOBINE_PORT") or 8103)
VERSION = os.environ.get("BOBINE_VERSION") or "dev"
SESSION_DAYS = 180
REFRESH = 3600             # nouvelles photos, noms donnés dans Immich
PER_GROUP = 12             # visages comparés par groupe sans nom
PER_PERSON = 300           # et par personne, étalés dans le temps
LATER = 30 * 86400         # « je ne sais pas » : redemandé dans un mois
KEEP_ANSWERS = 5000
KEEP_UNDO = 1000
UUID = r"[0-9a-f]{8}(?:-[0-9a-f]{4}){3}-[0-9a-f]{12}"

PAGE = Path(__file__).with_name("page.html")
_accounts: Dict[str, "Account"] = {}
_login_lock = threading.Lock()
_wake = threading.Event()


def log(message: str) -> None:
    print(f"{time.strftime('%Y-%m-%d %H:%M:%S')} {message}", flush=True)


class UserError(Exception):
    """Message montré tel quel dans la page."""


def spread(items: List, n: int) -> List:
    """Pure : ``n`` éléments étalés sur toute la liste."""
    if len(items) <= n:
        return items
    return [items[i * (len(items) - 1) // (n - 1)] for i in range(n)] if n > 1 else items[:1]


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
        self.saved: Dict = {"key": "", "auto": True, "next": 1, "answers": [], "ignored": [], "later": {}}
        if self.path.exists():
            self.saved.update(json.loads(self.path.read_text()))
        self.vectors: Dict[str, np.ndarray] = {}
        self.people: Dict[str, immich.Person] = {}
        self.groups: Dict[str, List[immich.Face]] = {}
        self.matches: List[Match] = []
        self.unmatched: List[str] = []         # sans suggestion, les plus gros d'abord
        self.close_noes: Dict[int, float] = {}
        self.ready = False
        self.dirty = True
        self.working = False
        self.checked = 0.0
        self.error = ""

    def save(self) -> None:
        answers = self.saved["answers"] = self.saved["answers"][-KEEP_ANSWERS:]
        for a in answers[:-KEEP_UNDO]:
            a["faces"] = []
        write_private(self.path, json.dumps(self.saved, ensure_ascii=False).encode())

    # --- ce qui a été appris ---------------------------------------------------------

    def lessons(self) -> List[Answer]:
        """Réponses qui comptent : les « oui » et « non » à une suggestion, et
        les fusions automatiques défaites. Une fusion automatique que personne
        n'a contestée n'est pas une preuve."""
        out = []
        for a in self.saved["answers"]:
            if a["distance"] is None:
                continue
            if a["undone"] and not a["auto"]:
                continue                       # réponse reprise : comme jamais donnée
            if a["auto"] and not a["undone"]:
                continue
            ok = a["ok"] and not a["undone"]
            distance = a["distance"] if ok else min(a["distance"], self.close_noes.get(a["id"], 9))
            out.append(Answer(distance, a["name"].casefold(), ok))
        return out

    def rejected(self) -> Dict[str, set]:
        out: Dict[str, set] = {}
        for a in self.saved["answers"]:
            if a["undone"] == a["ok"] and a["name"] and (a["auto"] or not a["undone"]):
                out.setdefault(a["group"], set()).add(a["name"].casefold())
        return out

    # --- comparaison ---------------------------------------------------------------------

    def refresh(self) -> None:
        with immich.connect() as db:
            people = immich.people(db, self.user)
            groups: Dict[str, List[immich.Face]] = {}
            for face in immich.faces(db, self.user):
                if face.group in people:
                    groups.setdefault(face.group, []).append(face)
            sample = {g: spread(f, PER_PERSON if people[g].name else PER_GROUP) for g, f in groups.items()
                      if people[g].name or not people[g].hidden}
            wanted = {f.id for fs in sample.values() for f in fs}
            vectors = {i: v for i, v in self.vectors.items() if i in wanted}
            vectors.update(immich.embeddings(db, sorted(wanted - set(vectors))))
        named = [g for g in sample if people[g].name and any(f.id in vectors for f in sample[g])]
        nameless = [g for g in sample if not people[g].name and any(f.id in vectors for f in sample[g])]
        table = self.compare(sample, vectors, named, nameless)
        with self.lock:
            self.people, self.groups, self.vectors = people, groups, vectors
            self.conclude(table, named, nameless)
            self.ready, self.error, self.checked = True, "", time.time()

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
        photos = {p: {f.asset for f in self.groups[p]} for p in named}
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
            best: Optional[Match] = None
            for k in np.argsort(table[i]) if named else []:
                distance = float(table[i, k])
                if distance > learn.ASK_MAX:
                    break
                if names[k] in rejected.get(group, ()):
                    continue
                shared = sum(a in photos[named[k]] for a in assets)
                # Deux visages sur la même photo : deux personnes (sauf miroir, montage).
                if shared >= 2 and shared > len(assets) / 5:
                    continue
                other = min((float(table[i, j]) for j in range(len(named)) if names[j] != names[k]), default=2.0)
                best = Match(group, named[k], self.people[named[k]].name, distance, other, shared > 0)
                break
            if best:
                self.matches.append(best)
            else:
                self.unmatched.append(group)
        self.unmatched.sort(key=lambda g: -len(self.groups[g]))

    # --- actions ---------------------------------------------------------------------------

    def note(self, group: str, person: str, name: str, distance: Optional[float], ok: bool, auto=False,
             done="", faces=()) -> Dict:
        entry = {"id": self.saved["next"], "at": time.time(), "group": group, "person": person, "name": name,
                 "distance": distance, "ok": ok, "auto": auto, "done": done, "faces": list(faces), "also": None,
                 "sample": [f.id for f in spread(self.groups.get(group, []), 3)], "undone": False}
        self.saved["next"] += 1
        self.saved["answers"].append(entry)
        self.save()
        return entry

    def forget(self, group: str) -> None:
        self.matches = [m for m in self.matches if m.group != group]
        self.unmatched = [g for g in self.unmatched if g != group]

    def merge(self, group: str, person: str, name: str, distance: Optional[float], auto=False) -> Dict:
        with immich.connect() as db:
            now = immich.people(db, self.user)
            faces = immich.group_faces(db, self.user, group)
        if group not in now or now[group].name or person not in now or now[person].name != name:
            self.forget(group)
            self.wake()
            raise UserError("Ce groupe a changé dans Immich entre-temps. Voici la suite.")
        # Noté avant, confirmé après : une coupure au milieu reste réparable.
        write_private(self.path.with_suffix(".pending"), json.dumps(
            {"group": group, "person": person, "name": name, "faces": faces}).encode())
        immich.merge(self.saved["key"], person, group)
        entry = self.note(group, person, name, distance, True, auto, "merge", faces)
        self.path.with_suffix(".pending").unlink(missing_ok=True)
        self.forget(group)
        log(f"{group} -> {person} ({len(faces)} visages, distance "
            f"{'-' if distance is None else format(distance, '.2f')}{', automatique' if auto else ''})")
        return entry

    def wake(self) -> None:
        self.dirty = True
        _wake.set()

    def answer(self, group: str, person: str, kind: str, raw_name="") -> Dict:
        with self.lock:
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

    def other(self, group: str, match: Optional[Match], raw_name) -> tuple:
        name = " ".join(str(raw_name or "").split())
        if not 1 <= len(name) <= 80 or not name.isprintable():
            raise UserError("Écris un prénom.")
        same = [p for p in self.people.values() if p.name.casefold() == name.casefold() and p.id in self.groups]
        if match and name.casefold() == match.name.casefold():
            return self.merge(group, match.person, match.name, match.distance), f"Rangé avec {match.name}."
        if same:
            target = max(same, key=lambda p: len(self.groups[p.id]))
            # Distance non notée : ce n'était pas une suggestion à confirmer.
            entry, said = self.merge(group, target.id, target.name, None), f"Rangé avec {target.name}."
        else:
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
            if entry["done"] == "merge":
                with immich.connect() as db:
                    faces = immich.still_in(db, entry["faces"], entry["person"])
                if not faces:
                    raise UserError("Ces visages ont déjà été déplacés dans Immich.")
                old = entry["group"]
                new = immich.split(self.saved["key"], faces)
                for a in self.saved["answers"]:   # les « non » déjà donnés suivent le groupe
                    if a["group"] == old:
                        a["group"] = new
            elif entry["done"] == "rename":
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

    def run_automatic(self) -> int:
        """Fusionner ce qui est plus net que ce qui a été vérifié."""
        count = 0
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
        mine = [self.vectors[f.id] for f in self.groups[match.group] if f.id in self.vectors]
        faces = [f for f in self.groups[match.person] if f.id in self.vectors]
        if not mine or not faces:
            return []
        sims = np.stack([self.vectors[f.id] for f in faces]) @ np.mean(mine, axis=0)
        return [faces[i].id for i in np.argsort(-sims)[:4]]

    def state(self) -> Dict:
        with self.lock:
            now = time.time()
            later = {g for g, t in self.saved["later"].items() if t > now}
            lessons = self.lessons()
            top, need = learn.limit(lessons)
            asked = learn.order([m for m in self.matches if m.group not in later], lessons, top)
            unmatched = [g for g in self.unmatched if g not in later]
            question = None
            if asked or unmatched:
                match = asked[0] if asked else None
                group = match.group if match else unmatched[0]
                question = {"group": group, "photos": len({f.asset for f in self.groups[group]}),
                            "faces": [f.id for f in spread(self.groups[group], 4)],
                            "person": match.person if match else "", "name": match.name if match else "",
                            "near": self.near(match) if match else []}
            answers = self.saved["answers"]
            auto = [a for a in answers if a["auto"]]
            show = lambda a: {k: a[k] for k in ("id", "at", "name", "ok", "done", "sample", "undone")}
            sizes: Dict[str, int] = {}
            for p in self.people.values():
                if p.name:
                    sizes[p.name] = sizes.get(p.name, 0) + len(self.groups.get(p.id, []))
            return {"ready": self.ready, "working": self.working or self.dirty, "error": self.error,
                    "auto": self.saved["auto"], "need": need, "of": learn.NEED,
                    "left": len(asked), "nameless": len(unmatched), "question": question,
                    "names": sorted(sizes, key=lambda n: -sizes[n]),
                    "stats": {"auto": sum(not a["undone"] for a in auto), "wrong": sum(a["undone"] for a in auto),
                              "you": sum(a["done"] == "merge" and not a["auto"] and not a["undone"] for a in answers)},
                    "autos": [show(a) for a in reversed(auto) if not a["undone"] and a["faces"]][:40],
                    "recent": [show(a) for a in reversed(answers) if not a["auto"] and not a["undone"]][:6]}

    def work(self) -> None:
        self.working, self.dirty = True, False
        try:
            self.recover()
            for _ in range(20):                # chaque vague de fusions en rend d'autres évidentes
                self.refresh()
                count = self.run_automatic()
                if not count:
                    break
                log(f"{count} groupe(s) rangé(s) automatiquement")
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
        """Fusion faite par Immich mais pas encore notée (arrêt entre les deux)."""
        path = self.path.with_suffix(".pending")
        with self.lock:
            if not path.exists():
                return
            p = json.loads(path.read_text())
            with immich.connect() as db:
                merged = p["group"] not in immich.people(db, self.user) and \
                    immich.still_in(db, p["faces"], p["person"])
            if merged:
                self.note(p["group"], p["person"], p["name"], None, True, False, "merge", p["faces"])
            path.unlink()


def worker() -> None:
    while True:
        _wake.wait(60)
        _wake.clear()
        time.sleep(1)                          # plusieurs réponses à la suite : une comparaison
        for account in list(_accounts.values()):
            if account.saved["key"] and (account.dirty or time.time() - account.checked > REFRESH):
                account.work()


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
        except ImmichError as exc:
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
        account = self.account()
        if not account:
            return self.reply(401, {"error": "Connexion nécessaire."})
        if path == "/api/state":
            return self.reply(200, account.state())
        face = re.fullmatch(rf"/face/({UUID})", path)
        if face:
            with immich.connect() as db:
                asset = immich.own_face(db, account.user, face[1])
            data = immich.face_image(account.saved["key"], face[1], asset) if asset else None
            if data:
                return self.reply(200, data, "image/jpeg", Cache_Control="private, max-age=86400")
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
            return self.reply(200, {}, Set_Cookie=f"bobine={token}; Path=/; HttpOnly; "
                                                  f"SameSite=Lax; Max-Age={SESSION_DAYS * 86400}")
        account = self.account()
        if not account:
            return self.reply(401, {"error": "Connexion nécessaire."})
        if self.path == "/api/answer":
            return self.reply(200, account.answer(str(body.get("group")), str(body.get("person") or ""),
                                                  str(body.get("kind")), body.get("name")))
        if self.path == "/api/undo":
            return self.reply(200, account.undo(int(body.get("id") or 0)))
        if self.path == "/api/auto":
            with account.lock:
                account.saved["auto"] = body.get("on") is True
                account.save()
            account.wake()
            return self.reply(200, {})
        self.reply(404, {"error": "Introuvable."})


def selftest() -> None:
    global CONFIG_DIR
    import tempfile
    learn.selftest()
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
        auto["undone"] = True                  # erreur de l'automatique : un « non » de plus
        yes["undone"] = True                   # réponse reprise : ne compte plus
        assert account.lessons() == [Answer(.25, "léa", False), Answer(.5, "léa", False)]
        assert account.rejected() == {"g2": {"léa"}, "g3": {"léa"}}
        assert Account(user).saved["next"] == 5
        assert all(p.stat().st_mode & 0o77 == 0 for p in CONFIG_DIR.iterdir())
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
    log(f"Bobine {VERSION}, page sur le port {PORT}, Immich : {immich.URL}")
    ThreadingHTTPServer(("", PORT), Handler).serve_forever()
