"""Le lien entre Immich et Frigate, dans les deux sens.

Immich -> Frigate : quelques photos de chaque personne nommée. Bobine note
quelle photo est devenue quel fichier : un visage corrigé dans Immich est
déplacé ou retiré dans Frigate. Peu de photos, exprès : Frigate reconnaît moins
bien avec beaucoup d'images semblables, et apprend surtout de ses caméras.

Frigate -> Immich : une photo que Bobine avait envoyée, déplacée dans Frigate,
l'est aussi dans Immich ; un nom changé là-bas change ici. Les visages vus par
les caméras sont devinés d'après les photos d'Immich, et la réponse entraîne
Frigate. Ils n'entrent pas dans la photothèque.

Un seul compte est relié : Frigate n'a qu'une bibliothèque.
"""

import base64
import hashlib
import re
import threading
import time
from typing import Dict, List, NamedTuple, Optional, Tuple

import numpy as np

from bobine import frigate, immich
from bobine.frigate import TRAIN, Failed, FrigateError, Look, NoFace, key
from bobine.learn import ALSO, NEAREST
from bobine.strays import Stray, spread

PHOTOS = 4                 # photos d'Immich par personne
PREVIEW = 1440             # côté de l'aperçu d'Immich, et
MIN_SIDE = 90              # côté minimal du visage dessus
RECENT = 3 * 365 * 86400   # un enfant change : ses photos récentes d'abord
APART = 45 * 86400         # entre deux photos d'une même personne
WRONG = 0.60               # la photo enregistrée ne ressemble pas au visage envoyé
GUESS = 0.70               # au-delà, pas de prénom proposé pour un visage de caméra
STRANGER = 0.45            # même inconnu qu'une fois précédente
SURE = 0.90                # déjà bien reconnu par Frigate : rien à apprendre
SAME = 0.85                # ressemblance d'une photo d'Immich et de sa copie dans Frigate
LIBRARY_FAR, LIBRARY_GAIN = 0.50, 0.15   # photo de Frigate chez la mauvaise personne
CAMERA_MAX = 30            # images de caméra par personne, conseil de Frigate
EACH = 2                   # images apprises par passage devant la caméra
FRESH = 300                # page ouverte : regarder les caméras au plus toutes les 5 min
UPLOAD = re.compile(r"_\d+(\.\d+)?\.webp$")   # envoyée ; « - » : venue d'une caméra ou déplacée
NEW = {"on": False, "sent": {}, "names": {}, "refused": [], "off": [], "fine": [], "done": {}, "no": {},
       "strangers": [], "taught": [], "next": 1, "log": [],
       "excluded": []}         # personnes d'Immich que Frigate ne doit pas connaître


class UserError(Exception):
    """Message montré tel quel dans la page."""


class Question(NamedTuple):
    id: str
    folder: str                         # TRAIN : vu par une caméra ; sinon rangé chez elle
    files: Tuple[str, ...]              # la meilleure image d'abord
    vector: np.ndarray
    guess: str                          # clé de la personne ; "" : aucune
    seen: str = ""                      # ce que Frigate a cru, et à quel point
    score: float = 0.0
    others: Tuple[str, ...] = ()        # autres personnes possibles, au plus deux


def choose(faces: List[immich.Face], info: Dict[str, tuple], vectors: Dict[str, np.ndarray],
           used: List[str], n: int) -> List[immich.Face]:
    """Visages à envoyer, le meilleur d'abord : grands, typiques de la
    personne, plutôt récents, et étalés dans le temps."""
    pool = [f for f in faces if f.id in vectors and info.get(f.id, (0, 0))[0] * PREVIEW >= MIN_SIDE]
    if not pool:
        return []
    when = lambda f: info[f.id][1]
    recent = [f for f in pool if when(f) >= max(map(when, pool)) - RECENT]
    if len(recent) >= 3 * n:
        pool = recent
    center = np.mean([vectors[f.id] for f in pool], axis=0)
    typical = sorted(pool, key=lambda f: -float(vectors[f.id] @ center))[:max(4 * n, len(pool) // 2)]
    typical.sort(key=lambda f: -min(info[f.id][0], .3))
    dates, first, rest = [info[u][1] for u in used if u in info], [], []
    for f in typical:
        if all(abs(when(f) - d) >= APART for d in dates):
            dates.append(when(f))
            first.append(f)
        else:
            rest.append(f)
    return first + rest


def ranks(v: np.ndarray, examples: Dict[str, np.ndarray]) -> List[Tuple[float, str]]:
    """(distance, clé) de chaque personne, la plus ressemblante d'abord."""
    out = []
    for k, m in examples.items():
        sims = np.sort(m @ v)[-NEAREST:]
        out.append((1 - float(sims.mean()), k))
    return sorted(out)


def pack(v: np.ndarray) -> str:
    return base64.b64encode(v.astype(np.float16).tobytes()).decode()


def unpack(text: str) -> np.ndarray:
    return np.frombuffer(base64.b64decode(text), np.float16).astype(np.float32)


class Link:
    def __init__(self, account) -> None:
        self.account = account
        if not isinstance(account.saved.get("frigate"), dict):
            account.saved["frigate"] = {}
        self.data: Dict = account.saved["frigate"]
        for k, v in NEW.items():
            self.data.setdefault(k, v.copy() if isinstance(v, (dict, list)) else v)
        self.lock: threading.RLock = account.lock
        self.library: Dict[str, List[str]] = {}
        self.looks: Dict[str, Look] = {}
        self.shas: Dict[str, str] = {}
        self.failed: List[Tuple[str, str]] = []        # (personne, visage) sans envoi réussi depuis
        self.cameras: Dict[str, str] = {}              # passage -> caméra
        self.examples: Dict[str, np.ndarray] = {}      # clé -> empreintes d'Immich
        self.questions: List[Question] = []
        self.again = True
        self.working = False
        self.looked = 0.0
        self.error = ""

    @property
    def on(self) -> bool:
        return bool(frigate.URL and self.data["on"])

    def say(self, text: str) -> None:
        self.data["log"] = (self.data["log"] + [{"at": time.time(), "text": text}])[-40:]
        self.account.log(f"Frigate : {text}")

    # --- noms ------------------------------------------------------------------------

    def persons(self) -> Dict[str, List[immich.Person]]:
        """Personnes d'Immich à faire connaître à Frigate, la mieux fournie d'abord."""
        out: Dict[str, List[immich.Person]] = {}
        groups = self.account.groups
        for p in sorted(self.account.people.values(), key=lambda p: -len(groups.get(p.id, ()))):
            if p.name and not p.hidden and p.id in groups and key(p.name):
                out.setdefault(key(p.name), []).append(p)
        return out

    def follow_name(self, old: str, new: str, people: Dict[str, immich.Person], merged=False) -> None:
        """Personne renommée dans Immich, ou réunie avec ``new`` (``merged``)."""
        a, b, data = key(old), key(new), self.data
        if a == b or not b:
            return
        kept = a in {key(p.name) for p in people.values()}       # une autre porte encore ce nom
        for names in [data["off"], *data["no"].values()]:
            if a in names:
                if b not in names and not (merged and names is data["off"]):
                    names.append(b)
                if not kept:
                    names.remove(a)
        for e in data["taught"]:
            if e.get("person") == a and not kept:
                e["person"] = b

    def barred(self) -> set:
        """Clés des personnes écartées de Frigate : connues de Bobine, mais ni
        envoyées ni demandées. Deux homonymes sont une seule personne."""
        gone = set(self.data["excluded"])
        return {key(p.name) for p in self.account.people.values() if p.id in gone and key(p.name)}

    def folder(self, k: str) -> str:
        """Dossier de Frigate pour cette clé ; "" : pas encore."""
        same = [f for f in self.library if f != TRAIN and key(f) == k]
        return max(same, key=lambda f: len(self.library[f])) if same else ""

    def shown(self, k: str) -> str:
        """Prénom à afficher."""
        same = self.persons().get(k)
        return same[0].name if same else self.folder(k).replace("_", " ") or k

    def own(self, folder: str) -> List[str]:
        """Images d'un dossier que Bobine n'y a pas envoyées."""
        sent = {e["file"] for e in self.data["sent"].values()}
        return [f for f in self.library.get(folder, []) if f not in sent]

    def reload(self) -> None:
        self.library = frigate.library()

    # --- travail de fond ----------------------------------------------------------------

    def work(self) -> None:
        self.working, self.again = True, False
        try:
            with self.lock:
                self.reload()
                if not self.interrupted():
                    self.from_frigate()
            if not self.interrupted():
                self.withdraw()
            with self.lock:
                if not self.interrupted():     # sinon, ce qu'on sait d'Immich est périmé
                    self.correct()
                self.account.save()
            self.look()                        # d'abord : reconnaît les photos déjà envoyées
            self.place()
            self.send()
            self.error = ""
        except FrigateError as exc:
            self.error = f"Frigate : {exc}."
            self.account.log(self.error)
        except immich.ImmichError as exc:
            self.error = str(exc)
            self.account.log(self.error)
        finally:
            with self.lock:
                self.account.save()
            self.looked = time.time()
            self.working = False

    def interrupted(self) -> bool:
        """Une réponse attend sa suite : la comparaison d'Immich passe avant."""
        if self.account.dirty or not self.on:
            self.again = True
        return self.again

    def from_frigate(self) -> None:
        """Ce qui a été changé dans Frigate aux photos envoyées par Bobine."""
        sent, people = self.data["sent"], self.account.people
        where = {file: folder for folder, files in self.library.items() if folder != TRAIN for file in files}
        if sent and not where:                 # bibliothèque remise à zéro : tout renvoyer
            sent.clear()
            self.data["names"].clear()
            return
        before = {e["folder"] for e in sent.values()}
        for face, e in list(sent.items()):     # dossier renommé : les fichiers gardent leur nom
            new = where.get(e["file"])
            if new and new != e["folder"]:
                self.renamed(e["folder"], new)
                for other in sent.values():
                    if other["folder"] == e["folder"] and where.get(other["file"]) == new and other is not e:
                        other["folder"] = new
                e["folder"] = new
        for face in self.unwanted():           # retirée par Bobine, arrêtée avant de le noter
            if sent[face]["file"] not in where:
                del sent[face]
        missing = [face for face, e in sent.items() if e["file"] not in where]
        if not missing:
            return
        known = {e["file"] for e in sent.values()}
        found = {}                             # image déplacée : même contenu, autre nom
        for file, folder in where.items():
            if file not in known and not UPLOAD.search(file):
                found[hashlib.sha256(frigate.image(folder, file)).hexdigest()] = (folder, file)
        group = {f.id: g for g, fs in self.account.groups.items() for f in fs}
        for face in missing:
            e = sent.pop(face)
            if e["sha"] not in found:
                k = key(e["folder"])
                if e["folder"] in before and not self.folder(k):
                    if k not in self.data["off"]:
                        self.data["off"].append(k)
                        self.say(f"{e['folder']} a été supprimé dans Frigate, je ne l'y remets pas")
                else:
                    self.data["refused"].append(face)
                continue
            folder, file = found[e["sha"]]
            owner, target = people.get(group.get(face, "")), self.persons().get(key(folder))
            if not owner or not target:        # personne connue de Frigate seul
                self.data["refused"].append(face)
                continue
            sent[face] = {**e, "folder": folder, "file": file}
            if key(owner.name) == key(folder):
                continue
            try:                               # visible et annulable dans « Tes dernières réponses »
                self.account.move(Stray((face,), owner.id, target[0].id, target[0].name, 2., 2., 2.),
                                  target[0].id, target[0].name)
                self.say(f"photo déplacée de {owner.name} à {target[0].name} dans Frigate : fait aussi dans Immich")
                self.account.wake()
            except UserError:
                pass                           # changé entre-temps : corrigé au prochain passage

    def renamed(self, old: str, new: str) -> None:
        """Personne renommée dans Frigate, sauf si ce nom est déjà pris ici."""
        persons, name = self.persons(), new.replace("_", " ")
        if key(old) == key(new) or key(new) in persons:
            return
        for p in persons.get(key(old), []):
            immich.rename(self.account.saved["key"], p.id, name)
            self.account.rename_known(p, name)
            self.data["names"][p.id] = new
            self.say(f"{p.name} renommé en {name} dans Frigate : fait aussi dans Immich")
            self.account.wake()

    def unwanted(self) -> List[str]:
        """Photos suivies dans Frigate, de personnes écartées."""
        gone, people = self.barred(), self.account.people
        if not gone:
            return []
        group = {f.id: g for g, fs in self.account.groups.items() for f in fs}
        return [face for face, e in self.data["sent"].items()
                if key(people[group[face]].name if group.get(face) in people else e["folder"]) in gone]

    def withdraw(self) -> None:
        """Retirer de Frigate les photos envoyées par Bobine d'une personne
        écartée. Rien d'autre : ni image de caméra, ni photo ajoutée à la main,
        ni photo retrouvée là sans preuve de son origine (pas de « ours »)."""
        sent, todo = self.data["sent"], {}
        with self.lock:
            for face in self.unwanted():
                e = sent[face]
                if e.get("ours") and e["file"] in self.library.get(e["folder"], ()):
                    todo.setdefault(e["folder"], {})[face] = e["file"]
        for folder, files in todo.items():
            frigate.delete(folder, list(files.values()))
            with self.lock:
                for face, file in files.items():
                    if sent.get(face, {}).get("file") == file:
                        del sent[face]
                self.library[folder] = [f for f in self.library.get(folder, []) if f not in files.values()]
                if not self.library[folder]:
                    del self.library[folder]
                s = "s" if len(files) > 1 else ""
                self.say(f"{len(files)} photo{s} de {folder} retirée{s} : personne écartée")
                self.account.save()

    def correct(self) -> None:
        """Ce qui a changé dans Immich, pour les photos déjà envoyées."""
        sent, persons, people = self.data["sent"], self.persons(), self.account.people
        for p, old in list(self.data["names"].items()):
            now = people.get(p)
            k = key(now.name) if now else ""
            if k not in persons or k == key(old) or key(old) in persons or old not in self.library:
                continue
            new = self.folder(k)
            if new:                            # les deux noms existaient : tout réunir
                for file in list(self.library[old]):
                    self.replace(old, file, new)
            else:
                new = frigate.folder_name(now.name)
                frigate.rename(old, new)
                for e in sent.values():
                    if e["folder"] == old:
                        e["folder"] = new
            self.data["names"][p] = new
            self.reload()
            self.say(f"{old} s'appelle maintenant {new}")
        group = {f.id: g for g, fs in self.account.groups.items() for f in fs}
        doubted = {f for s in self.account.strays for f in s.faces}
        fine = {f.id for fs in self.account.fine.values() for f in fs}
        unwanted = set(self.unwanted())
        for face, e in list(sent.items()):
            k, now = key(e["folder"]), people.get(group.get(face, ""))
            if not now:                        # photo supprimée, ou visages d'Immich refaits
                if sum(f.id in fine and f.id not in sent for p in persons.get(k, ())
                       for f in self.account.groups[p.id]) < PHOTOS:
                    continue                   # rien pour la remplacer : la garder
            elif key(now.name) == k and face not in doubted:
                continue
            elif key(now.name) != k and key(now.name) in persons and face not in doubted \
                    and key(now.name) not in self.data["off"]:
                new = self.folder(key(now.name)) or frigate.folder_name(now.name)
                try:
                    self.replace(e["folder"], e["file"], new)
                    self.say(f"photo déplacée de {e['folder']} à {new}")
                    continue
                except FrigateError as exc:    # avant la 0.18 : retirée, puis renvoyée
                    self.account.log(f"Frigate : déplacement impossible ({exc})")
            if face in unwanted:               # ce qui reste d'une personne écartée n'est pas à Bobine
                continue
            frigate.delete(e["folder"], [e["file"]])
            del sent[face]
            self.say(f"photo retirée de {e['folder']}")
        self.reload()
        self.data["names"] = {p.id: self.folder(k) for k, same in persons.items() if self.folder(k) for p in same}

    def replace(self, folder: str, file: str, new: str) -> str:
        """Déplacer une image, en gardant ce qu'on en sait."""
        name = frigate.move(folder, file, new)
        for e in self.data["sent"].values():
            if e["file"] == file:
                e.update(folder=new, file=name)
        if file in self.looks:
            self.looks[name] = self.looks.pop(file)
        if file in self.data["fine"]:
            self.data["fine"].append(name)
        return name

    # --- Immich -> Frigate --------------------------------------------------------------

    def send(self) -> None:
        with self.lock:
            persons, vectors = self.persons(), self.account.vectors
            fine, sent = self.account.fine, self.data["sent"]
            doubted = {f for s in self.account.strays for f in s.faces}
            skip = doubted | set(sent) | set(self.data["refused"])
            todo, gone = [], self.barred()
            for k, same in persons.items():
                there = self.folder(k)
                files = self.library.get(there, [])
                ours = {f: e["file"] for f, e in sent.items() if e["folder"] == there}
                need = PHOTOS - len({f for f in files if UPLOAD.search(f)} | set(ours.values()))
                faces = [f for p in same for f in fine.get(p.id, []) if f.id not in skip]
                if need > 0 and faces and k not in self.data["off"] and k not in gone:
                    todo.append((k, need, faces, list(ours)))
        if not todo:
            return
        with immich.connect() as db:
            model = immich.face_model(db)
            info = immich.photo_info(db, [f.id for t in todo for f in t[2]] + [u for t in todo for u in t[3]])
        self.failed = []
        for k, need, faces, used in todo:
            count = 0
            for face in choose(faces, info, vectors, used, need)[:4 * need]:
                if self.interrupted():
                    return
                if count == need:
                    break
                count += self.send_one(k, face, vectors[face.id], model)
            if count:
                with self.lock:
                    s = "s" if count > 1 else ""
                    self.say(f"{count} photo{s} de {self.shown(k)} envoyée{s}")
            if len({who for who, _ in self.failed}) >= 3:
                break                          # chez trois personnes de suite : ce n'est plus la photo
        if len(self.failed) >= 3:
            raise FrigateError("il n'arrive plus à lire les visages. Redémarre-le (docker restart frigate), "
                               "je reprendrai ensuite")

    def send_one(self, k: str, face: immich.Face, vector: np.ndarray, model: str) -> bool:
        try:
            raw = immich.face_image(self.account.saved["key"], face.id, face.asset, 2.2, 640, alone=True)
        except immich.ImmichError as exc:      # cette photo seulement : essayer la suivante
            self.account.log(f"photo non envoyée à Frigate : {exc}")
            return False
        if raw and frigate.saturation(frigate.opened(raw)) < frigate.GRAY:
            raw = None
        with self.lock:
            persons = self.persons()
            if k not in persons or k in self.barred():
                return False
            folder = self.folder(k) or frigate.folder_name(persons[k][0].name)
            try:
                file = frigate.register(folder, raw) if raw else ""
            except NoFace:
                file = ""
            except Failed as exc:
                self.failed.append((k, face.id))
                self.account.log(f"Frigate n'a pas pu lire une photo de {folder} ({exc})")
                return False
            if file:                           # Frigate va bien : c'étaient les photos d'avant
                self.data["refused"] += [f for _, f in self.failed]
                self.failed = []
            if not file:
                self.data["refused"].append(face.id)
                return False
            self.library.setdefault(folder, []).append(file)
            stored = frigate.image(folder, file)
            self.data["sent"][face.id] = {"folder": folder, "file": file, "sha": hashlib.sha256(stored).hexdigest(),
                                          "ours": True}        # envoyée par Bobine : elle peut la retirer
            for p in persons[k]:
                self.data["names"][p.id] = folder
            self.account.save()
        seen = frigate.look(stored, model).vector      # Frigate a-t-il gardé le bon visage ?
        if seen is None or 1 - float(seen @ vector) <= WRONG:
            return True
        with self.lock:
            frigate.delete(folder, [file])
            self.data["sent"].pop(face.id, None)
            self.data["refused"].append(face.id)
        return False

    # --- visages des caméras ----------------------------------------------------------------

    def look(self) -> None:
        """Empreinte des nouvelles images de Frigate, puis les questions."""
        with self.lock:
            self.reload()
            files = [(folder, f) for folder in self.library for f in self.own(folder)]
            self.looks = {f: self.looks[f] for _, f in files if f in self.looks}
            here = {s.event for s in map(frigate.sighting, self.library.get(TRAIN, [])) if s}
            for name in ("done", "no"):
                self.data[name] = {e: v for e, v in self.data[name].items() if e in here}
            present = {f for _, f in files}
            self.data["fine"] = [f for f in self.data["fine"] if f in present]
            self.examples = {}
            for k, same in self.persons().items():
                mine = [f.id for p in same for f in self.account.fine.get(p.id, []) if f.id in self.account.vectors]
                if mine:
                    self.examples[k] = np.stack([self.account.vectors[f] for f in spread(mine, 300)])
            self.ask()
        todo = [(folder, f) for folder, f in files if f not in self.looks]
        if not todo:
            with self.lock:
                self.adopt()
            return
        with immich.connect() as db:
            model = immich.face_model(db)
        failed = 0
        for folder, file in reversed(todo):
            if self.interrupted():
                break
            try:
                raw = frigate.image(folder, file)
            except FrigateError:               # effacée par Frigate entre-temps
                continue
            self.shas[file] = hashlib.sha256(raw).hexdigest()
            try:
                self.looks[file] = frigate.look(raw, model)
            except FrigateError:               # une image illisible n'arrête pas les autres
                failed += 1
                if failed == 3:
                    with self.lock:
                        self.ask()
                    raise
        with self.lock:
            self.adopt()
            self.ask()

    def waiting(self) -> List[float]:
        """Heure de chaque passage à nommer."""
        with self.lock:
            return [float(q.id.split("/")[1].split("-")[0]) for q in self.questions if q.folder == TRAIN]

    def place(self) -> None:
        """Caméra des passages à montrer. Un confort : un échec ne dérange rien."""
        with self.lock:
            events = [q.id.split("/", 1)[1] for q in self.questions if q.folder == TRAIN]
            self.cameras = {e: c for e, c in self.cameras.items() if e in events}
            todo = [e for e in events if e not in self.cameras]
        try:
            found = frigate.cameras(todo) if todo else {}
        except (FrigateError, ValueError, TypeError, KeyError):
            return
        with self.lock:
            self.cameras.update(found)

    def adopt(self) -> None:
        """Photos envoyées sans que Bobine l'ait noté (ancien script, arrêt au
        milieu) : retrouver leur visage dans Immich, pour qu'elles suivent les
        corrections, et retirer les copies exactes."""
        sent, vectors, persons, gone = self.data["sent"], self.account.vectors, self.persons(), self.barred()
        for folder in [f for f in self.library if f != TRAIN and key(f) not in gone]:
            noted = {e["sha"] for e in sent.values() if e["folder"] == folder}
            copies = []
            for file in [f for f in self.own(folder) if UPLOAD.search(f) and f in self.shas]:
                sha, v = self.shas[file], self.seen(file)
                if sha in noted:
                    copies.append(file)
                    continue
                noted.add(sha)
                faces = [f.id for p in persons.get(key(folder), []) for f in self.account.fine.get(p.id, [])
                         if f.id in vectors and f.id not in sent]
                if v is None or not faces:
                    continue
                sims = np.stack([vectors[f] for f in faces]) @ v
                if float(sims.max()) >= SAME:
                    sent[faces[int(sims.argmax())]] = {"folder": folder, "file": file, "sha": sha}
            if copies:
                frigate.delete(folder, copies)
                self.reload()
                self.say(f"photos en double retirées de {folder} : {len(copies)}")
        self.account.save()

    def seen(self, file: str) -> Optional[np.ndarray]:
        return self.looks[file].vector if file in self.looks else None

    def known(self) -> Dict[str, np.ndarray]:
        """Exemples de chaque personne : photos d'Immich et images déjà apprises."""
        out = dict(self.examples)
        for folder in self.library:
            mine = [v for v in (self.seen(f) for f in self.own(folder)) if v is not None]
            if folder != TRAIN and mine:
                k = key(folder)
                out[k] = np.vstack([out[k], *mine]) if k in out else np.stack(mine)
        return out

    def ask(self) -> None:
        examples, data = self.known(), self.data
        self.questions = self.ask_library(examples) + self.ask_cameras(examples)
        self.account.frigate_only = {k: self.shown(k) for k in examples if k not in self.examples
                                     and k not in data["off"]}

    def others(self, near: List[Tuple[float, str]]) -> Tuple[str, ...]:
        """Personnes presque aussi ressemblantes que la première."""
        gone = self.barred().union(self.data["off"])
        return tuple(k for d, k in near[1:] if d <= min(GUESS, near[0][0] + ALSO) and k not in gone)[:2]

    def ask_library(self, examples: Dict[str, np.ndarray]) -> List[Question]:
        """Images que Frigate range chez quelqu'un, et qui ressemblent à un autre."""
        out, gone = [], self.barred()
        for folder in self.library:
            for file in self.own(folder) if folder != TRAIN else ():
                v = self.seen(file)
                if v is None or file in self.data["fine"]:
                    continue
                k = key(folder)
                rest = examples[k][~np.all(examples[k] == v, axis=1)] if k in examples else np.empty((0, 1))
                own = ranks(v, {k: rest})[0][0] if len(rest) else 2.0
                near = ranks(v, {o: m for o, m in examples.items() if o != k})
                if near and near[0][0] <= min(LIBRARY_FAR, own - LIBRARY_GAIN) and near[0][1] not in gone:
                    out.append(Question(f"photo/{file}", folder, (file,), v, near[0][1], others=self.others(near)))
        return out

    def ask_cameras(self, examples: Dict[str, np.ndarray]) -> List[Question]:
        events: Dict[str, List[frigate.Sighting]] = {}
        for s in map(frigate.sighting, self.library.get(TRAIN, [])):
            if s and s.event not in self.data["done"] and self.seen(s.file) is not None:
                events.setdefault(s.event, []).append(s)
        strangers = np.stack([unpack(t) for t in self.data["strangers"]]) if self.data["strangers"] else None
        clear, vague, gone = [], [], self.barred()
        for event in sorted(events, reverse=True):
            shots = sorted(events[event], key=lambda s: -self.looks[s.file].side)
            v = np.mean([self.seen(s.file) for s in shots], axis=0)
            v = v / max(float(np.linalg.norm(v)), 1e-9)
            top = max(shots, key=lambda s: (bool(s.name), s.score))
            near = [r for r in ranks(v, examples) if r[1] not in self.data["no"].get(event, ())]
            guess = near[0][1] if near and near[0][0] <= GUESS else ""
            if guess:
                folder = self.folder(guess)
                # Écartée n'est pas inconnue : ne pas proposer à sa place quelqu'un qui lui ressemble.
                if guess in self.data["off"] or guess in gone or (top.score >= SURE and key(top.name) == guess) \
                        or sum(not UPLOAD.search(f) for f in self.own(folder)) >= CAMERA_MAX:
                    continue
            elif strangers is not None and float((strangers @ v).max()) >= 1 - STRANGER:
                continue
            q = Question(f"vu/{event}", TRAIN, tuple(s.file for s in shots), v, guess, top.name, top.score,
                         self.others(near) if guess else ())
            (clear if guess else vague).append(q)
        # Là où Frigate se trompe d'abord, puis ce qu'il ne sait pas dire.
        clear.sort(key=lambda q: not (q.seen and key(q.seen) != q.guess))
        return clear + vague

    # --- réponses ------------------------------------------------------------------------------

    def note(self, kind: str, label: str, **more) -> int:
        entry = {"id": self.data["next"], "at": time.time(), "kind": kind, "label": label, "files": [], **more}
        self.data["next"] += 1
        self.data["taught"] = (self.data["taught"] + [entry])[-200:]
        return entry["id"]

    def answer(self, number: str, guess: str, kind: str, raw_name) -> Dict:
        with self.lock:
            q = next((q for q in self.questions if q.id == number), None)
            if not q or not self.on:
                raise UserError("Cette question n'est plus d'actualité. Voici la suivante.")
            if q.guess != guess:
                raise UserError("La suggestion vient de changer : regarde de nouveau.")
            if kind in ("yes", "other"):
                k, name = q.guess, self.shown(q.guess) if q.guess else ""
                if kind == "other" or not k:
                    name = self.account.called(raw_name)[0]
                    k = key(name)
                if not k:
                    raise UserError("Frigate n'accepte que des lettres et des chiffres.")
                if q.folder != TRAIN and k == key(q.folder):
                    kind = "stay"
            try:
                said, undo = self.apply(q, kind, *((k, name) if kind in ("yes", "other") else ("", "")))
                self.reload()
            except FrigateError as exc:
                self.again = True
                raise UserError(f"Frigate : {exc}. Rien n'est perdu, réessaie.") from exc
            finally:
                self.account.save()
            self.ask()
            return {"said": said, "undo": undo}

    def apply(self, q: Question, kind: str, k: str, name: str) -> tuple:
        event, data = q.id.split("/", 1)[1], self.data
        if kind == "later":
            (data["fine"].append(event) if q.folder != TRAIN else data["done"].update({event: time.time()}))
            return "D'accord, je passe.", None
        if kind in ("yes", "other"):
            if k in self.barred():             # répondre ne la remet pas dans Frigate
                if q.folder != TRAIN:
                    raise UserError(f"{name} est écartée de Frigate. Remets-la, ou retire cette image.")
                data["done"][event] = time.time()
                return f"Noté : {name}, écartée de Frigate.", self.note("known", name, event=event)
            folder = self.folder(k) or frigate.folder_name(name)
            data["off"] = [o for o in data["off"] if o != k]
            if q.folder != TRAIN:
                file = self.replace(q.folder, q.files[0], folder)
                data["fine"].append(file)
                return f"Déplacé chez {name} dans Frigate.", self.note(
                    "move", f"{q.folder} → {name}", files=[file], back=q.folder)
            data["done"][event] = time.time()
            score = {f: frigate.sighting(f) for f in q.files}
            useful = [f for f in q.files if not (key(score[f].name) == k and score[f].score >= SURE)][:EACH]
            number = self.note("learn", name, event=event)
            for f in useful:
                file = frigate.train(folder, f)
                data["taught"][-1]["files"].append(file)
                data["fine"].append(file)
                self.looks[file] = self.looks[f]
            return f"Frigate apprend {name}." if useful else f"Noté : {name}, déjà bien connu de Frigate.", number
        if q.folder != TRAIN:
            if kind == "stay":
                data["fine"].append(event)
                return "Noté : elle est à sa place.", self.note("stay", f"Bien {q.folder}", files=[event])
            if kind in ("no", "unknown"):
                frigate.delete(q.folder, [q.files[0]])
                return "Retirée de Frigate.", None
        elif kind == "no" and q.guess:
            data["no"].setdefault(event, []).append(q.guess)
            return f"Noté : ce n'est pas {self.shown(q.guess)}.", self.note(
                "no", f"Pas {self.shown(q.guess)}", event=event, person=q.guess)
        elif kind == "unknown":
            data["done"][event] = time.time()
            data["strangers"] = (data["strangers"] + [pack(q.vector)])[-200:]
            return "Noté : je ne redemanderai pas.", self.note("unknown", "Inconnu", event=event,
                                                               vector=data["strangers"][-1])
        raise UserError("Réponse inconnue.")

    def undo(self, number: int) -> Dict:
        with self.lock:
            data = self.data
            e = next((e for e in data["taught"] if e["id"] == number), None)
            if not e:
                raise UserError("Trop ancien pour être annulé ici.")
            data["fine"] = [f for f in data["fine"] if f not in e["files"]]
            try:
                self.reload()
                where = {f: d for d, files in self.library.items() for f in files}
                for file in [f for f in e["files"] if f in where]:
                    if e["kind"] == "learn":
                        frigate.delete(where[file], [file])
                    elif e["kind"] == "move":
                        self.replace(where[file], file, e["back"])
                self.reload()
            except FrigateError as exc:
                raise UserError(f"Frigate : {exc}.") from exc
            if e["kind"] in ("learn", "unknown", "known"):
                data["done"].pop(e["event"], None)
            if e["kind"] == "unknown":
                data["strangers"] = [s for s in data["strangers"] if s != e["vector"]]
            if e["kind"] == "no":
                data["no"][e["event"]] = [k for k in data["no"].get(e["event"], []) if k != e["person"]]
            data["taught"].remove(e)
            self.account.save()
            self.ask()
            return {"said": "Annulé, les images sont retirées de Frigate." if e["kind"] == "learn" else "Annulé.",
                    "undo": None}

    def switch(self, on: bool) -> None:
        with self.lock:
            self.data["on"] = on
            self.again, self.error = True, ""
            self.account.save()

    def include(self, k: str, on: bool) -> Dict:
        """Synchroniser cette personne avec Frigate, ou l'en écarter."""
        with self.lock:
            same = [p.id for p in self.persons().get(k, ())]
            if not same:
                raise UserError("Cette personne n'est plus dans Immich.")
            rest = [p for p in self.data["excluded"] if p not in same]
            self.data["excluded"] = rest if on else rest + same
            if on:
                self.data["off"] = [o for o in self.data["off"] if o != k]
            self.again = True
            self.ask()
            self.account.save()
            self.account.nudge()
            name = self.shown(k)
            return {"said": f"{name} ira dans Frigate." if on else f"{name} n'ira plus dans Frigate.", "undo": None}

    def sync(self) -> Dict:
        with self.lock:
            if self.working:
                return {"said": "Une synchronisation est déjà en cours.", "undo": None}
            self.again, self.error = True, ""
            self.account.nudge()
            return {"said": "Je resynchronise Frigate…", "undo": None}

    def put_back(self, k: str) -> None:
        with self.lock:
            self.data["off"] = [o for o in self.data["off"] if o != k]
            self.again = True
            self.account.save()
        self.account.nudge()

    # --- page -----------------------------------------------------------------------------------

    def has(self, folder: str, file: str) -> bool:
        return self.on and file in self.library.get(folder, ())

    def view(self, q: Question) -> Dict:
        source = lambda folder, files: [f"/camera/{frigate.quote(folder, safe='')}/{f}" for f in files]

        def like(k: str) -> List[str]:
            """Photos de cette personne les plus proches de l'image."""
            ids = [f.id for p in self.persons().get(k, []) for f in self.account.fine.get(p.id, [])
                   if f.id in self.account.vectors]
            order = np.argsort([-float(self.account.vectors[f] @ q.vector) for f in ids])[:4] if ids else []
            folder = self.folder(k)
            return [f"/face/{ids[i]}" for i in order] or source(folder, self.library.get(folder, [])[:4])

        near = like(q.guess) if q.guess else []
        same = self.persons().get(q.guess)
        return {"id": q.id, "faces": source(q.folder, q.files[:4]), "guess": q.guess,
                "name": self.shown(q.guess) if q.guess else "", "near": near, "person": same[0].id if same else "",
                "others": [{"name": self.shown(k), "face": next(iter(like(k)), "")} for k in q.others],
                "owner": "" if q.folder == TRAIN else q.folder,
                "own": [] if q.folder == TRAIN else source(q.folder, [
                    f for f in self.library.get(q.folder, []) if f != q.files[0]][:4]),
                "at": 0 if q.folder != TRAIN else float(q.id.split("/")[1].split("-")[0]),
                "camera": self.cameras.get(q.id.split("/", 1)[1], "").replace("_", " "),
                "seen": self.shown(key(q.seen)) if key(q.seen) else "", "score": round(q.score * 100)}

    def choice(self) -> Dict:
        """Personnes d'Immich, envoyées à Frigate ou écartées. ``ours`` : ses
        images que Bobine y a envoyées, retirées si on l'écarte ; ``rest`` : les autres."""
        with self.lock:
            gone, ours, count = self.barred(), {e["file"] for e in self.data["sent"].values() if e.get("ours")}, {}
            for folder, files in self.library.items() if self.on else ():
                if folder != TRAIN:
                    mine, rest = count.get(key(folder), (0, 0))
                    n = sum(f in ours for f in files)
                    count[key(folder)] = mine + n, rest + len(files) - n
            return {"people": [
                {"key": k, "name": same[0].name, "on": k not in gone,
                 "face": next((fs[-1].id for p in same if (fs := self.account.fine.get(p.id))), ""),
                 "ours": count.get(k, (0, 0))[0], "rest": count.get(k, (0, 0))[1]}
                for k, same in (self.persons() if self.on else {}).items()]}

    def state(self) -> Dict:
        if self.on and time.time() - self.looked > FRESH and not self.working:
            self.again = True
            self.account.nudge()
        gone = self.barred()
        folders = {f: files for f, files in self.library.items() if f != TRAIN}
        return {"on": self.on, "working": self.on and (self.working or self.again), "error": self.error if self.on else "",
                "people": len(folders), "photos": sum(map(len, folders.values())),
                "left": len(self.questions) if self.on else 0,
                "question": self.view(self.questions[0]) if self.on and self.questions else None,
                "prefetch": self.account.images(map(self.view, self.questions[1:2])) if self.on else [],
                "off": [{"key": k, "name": self.shown(k)} for k in self.data["off"] if k not in gone],
                "excluded": len(gone),
                "log": self.data["log"][:-7:-1],
                "recent": [{k: e[k] for k in ("id", "at", "label")} | {
                    "sample": [f"/camera/{frigate.quote(d, safe='')}/{f}" for f in e["files"][:2]
                               for d in folders if f in folders[d]]} for e in self.data["taught"][:-7:-1]]}


def selftest() -> None:
    e = lambda i: np.eye(8, dtype=np.float32)[i]
    near = ranks(e(0), {"a": np.stack([e(0), e(1)]), "b": np.stack([e(0)] * 5), "c": np.stack([e(2)])})
    assert [k for _, k in near] == ["b", "a", "c"]
    assert np.allclose(unpack(pack(e(3))), e(3))
    day = 86400
    faces = [immich.Face(str(i), "g", f"p{i}") for i in range(12)]
    info = {str(i): (.05 if i == 0 else .2 + i / 1000, i * 30 * day) for i in range(12)}
    vectors = {str(i): e(1 if i == 11 else 0) for i in range(12)}
    got = [f.id for f in choose(faces, info, vectors, [], 1)]
    assert "0" not in got and "11" not in got[:3] and abs(int(got[0]) - int(got[1])) >= 2
    old = {str(i): (.2, (i if i < 6 else i + 200) * 30 * day) for i in range(12)}
    assert set(int(f.id) for f in choose(faces, old, vectors, [], 2)) <= set(range(6, 12))
    assert UPLOAD.search("Zoé Lou_1766400000.12.webp") and not UPLOAD.search("Zoé_Lou-1766400000.12.webp")
