"""Un petit Immich et un petit Frigate en mémoire, pour --selftest : leurs réponses d'API (``call``)
et ce que Bobine lit dans sa base. Le reste d'immich.py et de frigate.py est
le vrai code."""

import contextlib
import io
import json
import urllib.parse
from typing import Dict, List, Optional
from unittest import mock

import numpy as np
from PIL import Image

from bobine import frigate, immich


def uuid(n: int) -> str:
    return f"{n:08x}-0000-4000-8000-000000000000"


class FakeImmich:
    def __init__(self) -> None:
        self.next = 1
        self.users: Dict[str, str] = {}                 # adresse -> compte
        self.people: Dict[str, Dict[str, immich.Person]] = {}
        self.faces: Dict[str, List[str]] = {}           # visage -> [groupe, photo], du plus ancien au plus récent
        self.assets: Dict[str, str] = {}                # photo -> compte
        self.vectors: Dict[str, np.ndarray] = {}
        self.random = np.random.default_rng(3)
        self.down = False

    def id(self) -> str:
        self.next += 1
        return uuid(self.next)

    # --- décor ----------------------------------------------------------------------

    def user(self, email: str) -> str:
        self.users[email] = user = self.id()
        self.people[user] = {}
        return user

    def look(self) -> np.ndarray:
        """Le visage de quelqu'un."""
        v = self.random.normal(size=256)
        return v / np.linalg.norm(v)

    def group(self, user: str, name: str, look: np.ndarray, n: int, blur=.6) -> str:
        group = self.id()
        self.people[user][group] = immich.Person(group, name, False)
        self.add(user, group, look, n, blur)
        return group

    def add(self, user: str, group: str, look: np.ndarray, n: int, blur=.6) -> List[str]:
        out = []
        for _ in range(n):
            face, asset = self.id(), self.id()
            v = look + blur * self.look()
            self.vectors[face] = (v / np.linalg.norm(v)).astype(np.float32)
            self.faces[face], self.assets[asset] = [group, asset], user
            out.append(face)
        return out

    def inside(self, group: str) -> List[str]:
        return [f for f, (g, _) in self.faces.items() if g == group]

    # --- API --------------------------------------------------------------------------

    def call(self, method: str, path: str, body=None, headers: Optional[Dict] = None):
        if self.down:
            raise immich.ImmichError("Immich ne répond pas")
        status, out = self.answer(method, path, body or {}, headers or {})
        return status, out if isinstance(out, bytes) else json.dumps(out).encode()

    def answer(self, method: str, path: str, body: Dict, headers: Dict) -> tuple:
        if path == "/auth/login":
            user = self.users.get(body["email"])
            return (200, {"userId": user, "accessToken": user}) if user and body["password"] == "ok" else (401, {})
        user = headers.get("x-api-key") or headers.get("Authorization", "").removeprefix("Bearer ")
        if user not in self.people:
            return 401, {}
        mine, rest = self.people[user], path[1:].partition("/")[2]
        if path == "/api-keys":
            return 201, {"secret": user}
        if path in ("/auth/logout", "/people?size=1"):
            return 200, {}
        if path == "/people/merge":
            into, group = body["ids"]
            for f in self.inside(group):
                self.faces[f][0] = into
            return 200, [{"id": group, "success": bool(into in mine and mine.pop(group, None))}]
        if path == "/people":
            group = self.id()
            mine[group] = immich.Person(group, "", False)
            return 201, {"id": group}
        if method == "PUT" and rest in mine:
            if path.startswith("/people/"):
                mine[rest] = mine[rest]._replace(name=body["name"])
            else:
                self.faces[body["id"]][0] = rest
            return 200, {}
        if path.startswith("/faces?id="):
            return 200, [{"id": f, "imageWidth": 800, "imageHeight": 600, **self.box(f)}
                         for f, (_, a) in self.faces.items() if a == path[10:] and self.assets[a] == user]
        asset = path.split("/")[2]
        if path.startswith("/assets/") and self.assets.get(asset) == user:
            return 200, self.picture(asset)
        return 404, {}

    def box(self, face: str) -> Dict[str, int]:
        return {"boundingBoxX1": 200, "boundingBoxY1": 150, "boundingBoxX2": 400, "boundingBoxY2": 450}

    def picture(self, asset: str) -> bytes:
        out = io.BytesIO()
        Image.new("RGB", (400, 300), (200, 180, 160)).save(out, "WEBP")
        return out.getvalue()

    # --- base ---------------------------------------------------------------------------

    @contextlib.contextmanager
    def connect(self):
        if self.down:
            raise immich.ImmichError("La base d'Immich ne répond pas")
        yield self

    def owner(self, face: str) -> str:
        return self.assets[self.faces[face][1]]

    def patched(self):
        """À la place d'immich.py : la base et le réseau."""
        return mock.patch.multiple(
            immich, call=self.call, connect=self.connect,
            people=lambda db, user: dict(self.people[user]),
            faces=lambda db, user: [immich.Face(f, *x) for f, x in self.faces.items() if self.assets[x[1]] == user],
            embeddings=lambda db, ids: {f: self.vectors[f] for f in ids},
            group_faces=lambda db, user, group: self.inside(group),
            still_in=lambda db, ids, group: [f for f in ids if self.faces[f][0] == group],
            own_face=lambda db, user, face: self.faces[face][1]
            if face in self.faces and self.owner(face) == user else None,
            photo_info=lambda db, ids: {f: (.3, 1.7e9 + 86400 * 60 * int(f[:8], 16)) for f in ids},
            photo_time=lambda db, asset: 1.7e9 + 86400 * 60 * int(asset[:8], 16) % 1e8,
            face_model=lambda db: "buffalo_l")


class FakeFrigate:
    def __init__(self) -> None:
        self.library: Dict[str, Dict[str, bytes]] = {frigate.TRAIN: {}}
        self.vectors: Dict[bytes, np.ndarray] = {}      # image -> empreinte
        self.cameras: Dict[str, str] = {}               # passage -> caméra
        self.asked: List[str] = []                      # demandes reçues
        self.clock, self.down = 1.8e9, False

    def add(self, folder: str, vector: np.ndarray, file="") -> str:
        """Image arrivée là sans Bobine ; ``file`` vide : photo ajoutée à la main."""
        self.clock += 1
        raw, file = f"image {self.clock}".encode(), file or f"{folder}_{self.clock}.webp"
        self.library.setdefault(folder, {})[file], self.vectors[raw] = raw, vector
        return file

    def seen(self, event: str, vector: np.ndarray, name="unknown", score=0.0, camera="") -> str:
        """Visage vu par une caméra."""
        self.clock += 1
        event = f"{self.clock}-{event}"
        if camera:
            self.cameras[event] = camera
        self.add(frigate.TRAIN, vector, f"{event}-{self.clock}-{name}-{score}.webp")
        return event

    def request(self, method: str, url: str, data: Optional[bytes] = None, ctype="application/json",
                timeout=60) -> bytes:
        self.asked.append(f"{method} {url}")
        if self.down:
            raise frigate.FrigateError("ne répond pas")
        parts = urllib.parse.urlsplit(url)
        _, *path = [urllib.parse.unquote(p) for p in parts.path.split("/")]
        body = json.loads(data) if data and ctype == "application/json" else {}
        lib = self.library
        if path == ["api", "faces"]:
            return json.dumps({k: list(v) for k, v in lib.items()}).encode()
        if path == ["api", "event_ids"]:
            ids = urllib.parse.parse_qs(parts.query)["ids"][0].split(",")
            return json.dumps([{"id": i, "camera": self.cameras[i]} for i in ids if i in self.cameras]).encode()
        if path[0] == "clips":
            if path[3] not in lib.get(path[2], {}):
                raise frigate.FrigateError("refus 404")
            return lib[path[2]][path[3]]
        self.clock += 1
        name, act = path[-2], path[-1]
        if act == "register":
            lib.setdefault(name, {})[f"{name}_{self.clock}.webp"] = data.split(b"\r\n\r\n", 1)[1].rsplit(b"\r\n--", 1)[0]
        elif act in ("classify", "reclassify"):
            old, file, new = (frigate.TRAIN, body["training_file"], name) if act == "classify" \
                else (name, body["id"], body["new_name"])
            lib.setdefault(new, {})[f"{new}-{self.clock}.webp"] = lib[old].pop(file)
        elif act == "rename":
            lib[body["new_name"]] = lib.pop(name)
        elif act == "delete":
            for file in body["ids"]:
                lib.get(name, {}).pop(file, None)
        for empty in [k for k, v in lib.items() if not v and k != frigate.TRAIN]:
            del lib[empty]                              # comme Frigate
        return b"{}"

    def look(self, raw: bytes, model: str) -> frigate.Look:
        return frigate.Look(self.vectors.get(raw), 120)

    def patched(self):
        return mock.patch.multiple(frigate, URL="http://frigate:5000", request=self.request, look=self.look,
                                   saturation=lambda img: 1.0)
