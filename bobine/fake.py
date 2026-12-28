"""Un petit Immich en mémoire, pour --selftest : ses réponses d'API (``call``)
et ce que Bobine lit dans sa base. Le reste d'immich.py est le vrai code."""

import contextlib
import io
import json
from typing import Dict, List, Optional
from unittest import mock

import numpy as np
from PIL import Image

from bobine import immich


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
