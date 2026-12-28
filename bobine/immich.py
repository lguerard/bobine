"""Immich : lecture dans sa base (empreintes des visages, que l'API ne donne
pas), et toute modification par son API, avec la clé du compte connecté."""

import io
import json
import os
import urllib.error
import urllib.parse
import urllib.request
from typing import Dict, List, NamedTuple, Optional

import numpy as np
import psycopg
from PIL import Image

URL = os.environ.get("IMMICH_URL", "http://immich-server:2283").rstrip("/")


def public_url(text: str) -> str:
    """Adresse d'Immich vue du navigateur, pour les liens ; "" si elle n'en est pas une."""
    text = text.strip().rstrip("/")
    try:
        parts = urllib.parse.urlsplit(text)
        return text if parts.scheme in ("http", "https") and parts.hostname and not parts.query + parts.fragment else ""
    except ValueError:
        return ""


PUBLIC_URL = public_url(os.environ.get("IMMICH_PUBLIC_URL", ""))
KEY_NAME = "Bobine (visages)"
# Rien d'autre : ni téléchargement, ni suppression de photos.
PERMISSIONS = ["person.read", "person.create", "person.update", "person.merge", "person.reassign",
               "face.read", "face.update", "asset.read", "asset.view"]


class ImmichError(Exception):
    pass


# --- API ----------------------------------------------------------------------------

def call(method: str, path: str, body=None, headers: Optional[Dict] = None):
    data = None if body is None else json.dumps(body).encode()
    req = urllib.request.Request(f"{URL}/api{path}", data=data, method=method,
                                 headers={**({"Content-Type": "application/json"} if data else {}),
                                          **(headers or {})})
    try:
        with urllib.request.urlopen(req, timeout=120) as resp:
            return resp.status, resp.read()
    except urllib.error.HTTPError as exc:
        return exc.code, exc.read()
    except OSError as exc:
        raise ImmichError(f"Immich ne répond pas ({exc})") from exc


def api(key: str, method: str, path: str, body=None):
    status, raw = call(method, path, body, {"x-api-key": key})
    if status == 401:
        raise ImmichError("La clé d'Immich n'est plus valable : reconnecte-toi.")
    if status >= 300:
        raise ImmichError(f"Immich a refusé ({status}) : {raw[:200].decode(errors='replace')}")
    return json.loads(raw) if raw else None


def login(email: str, password: str) -> Optional[Dict]:
    status, raw = call("POST", "/auth/login", {"email": email, "password": password})
    if status in (400, 401):
        return None
    if status >= 300:
        raise ImmichError(f"Connexion à Immich refusée ({status}).")
    return json.loads(raw)


def new_key(token: str) -> str:
    auth = {"Authorization": f"Bearer {token}"}
    status, raw = call("POST", "/api-keys", {"name": KEY_NAME, "permissions": PERMISSIONS}, auth)
    if status >= 300:
        raise ImmichError(f"Immich a refusé de créer la clé ({status}) : {raw[:200].decode(errors='replace')}")
    return json.loads(raw)["secret"]


def logout(token: str) -> None:
    call("POST", "/auth/logout", {}, {"Authorization": f"Bearer {token}"})


def key_works(key: str) -> bool:
    return call("GET", "/people?size=1", None, {"x-api-key": key})[0] == 200


def merge(key: str, person: str, group: str) -> None:
    status, raw = call("POST", "/people/merge", {"ids": [person, group]}, {"x-api-key": key})
    if status == 404:                          # avant la 3.2.1
        result = api(key, "POST", f"/people/{person}/merge", {"ids": [group]})
    elif status >= 300:
        raise ImmichError(f"Immich a refusé la fusion ({status}) : {raw[:200].decode(errors='replace')}")
    else:
        result = json.loads(raw)
    if not any(r.get("id") == group and r.get("success") for r in result):
        raise ImmichError("Immich n'a pas fusionné ce groupe.")


def rename(key: str, person: str, name: str) -> None:
    api(key, "PUT", f"/people/{person}", {"name": name})


def move(key: str, faces: List[str], person: str) -> None:
    for face in faces:
        api(key, "PUT", f"/faces/{person}", {"id": face})


def new_group(key: str) -> str:
    """Nouveau groupe sans nom, encore vide."""
    return api(key, "POST", "/people", {})["id"]


def split(key: str, faces: List[str]) -> str:
    """Remettre des visages dans un nouveau groupe sans nom."""
    group = new_group(key)
    move(key, faces, group)
    return group


def face_boxes(key: str, asset: str) -> List[Dict]:
    """Visages d'une photo, à leur place dans l'aperçu (retouches comprises)."""
    return [f for f in api(key, "GET", f"/faces?id={asset}") if f["imageWidth"] and f["imageHeight"]]


def preview(key: str, asset: str) -> Optional[bytes]:
    status, raw = call("GET", f"/assets/{asset}/thumbnail?size=preview&edited=true", None, {"x-api-key": key})
    return raw if status == 200 else None


def face_frame(key: str, face: str, asset: str) -> Optional[List[float]]:
    """Cadre du visage : gauche, haut, largeur, hauteur, en part de la photo."""
    f = next((f for f in face_boxes(key, asset) if f["id"] == face), None)
    if not f:
        return None
    w, h = f["imageWidth"], f["imageHeight"]
    return [round(v, 4) for v in (f["boundingBoxX1"] / w, f["boundingBoxY1"] / h,
                                  (f["boundingBoxX2"] - f["boundingBoxX1"]) / w,
                                  (f["boundingBoxY2"] - f["boundingBoxY1"]) / h)]


def face_image(key: str, face: str, asset: str, room=1.6, size=320, alone=False) -> Optional[bytes]:
    """Le visage, recadré avec de la marge dans l'aperçu de la photo.
    ``alone`` : rien si un autre visage entre dans le cadre."""
    boxes = face_boxes(key, asset)
    box = next((f for f in boxes if f["id"] == face), None)
    raw = preview(key, asset) if box else None
    if not raw or not box:
        return None
    img = Image.open(io.BytesIO(raw)).convert("RGB")
    sx, sy = img.width / box["imageWidth"], img.height / box["imageHeight"]
    x1, x2 = box["boundingBoxX1"] * sx, box["boundingBoxX2"] * sx
    y1, y2 = box["boundingBoxY1"] * sy, box["boundingBoxY2"] * sy
    side = max(x2 - x1, y2 - y1, 8) * room
    cx, cy = (x1 + x2) / 2, (y1 + y2) / 2
    left, top, right, bottom = (max(0, int(cx - side / 2)), max(0, int(cy - side / 2)),
                                min(img.width, int(cx + side / 2)), min(img.height, int(cy + side / 2)))
    if alone and any(f["id"] != face and f["boundingBoxX1"] * sx < right and f["boundingBoxX2"] * sx > left
                     and f["boundingBoxY1"] * sy < bottom and f["boundingBoxY2"] * sy > top for f in boxes):
        return None
    crop = img.crop((left, top, right, bottom))
    if alone:      # visage au bord de la photo : Frigate échoue s'il touche le bord de l'image
        room_left, room_top = max(0, int(side / 2 - cx)), max(0, int(side / 2 - cy))
        canvas = Image.new("RGB", (max(int(side), crop.width), max(int(side), crop.height)), (128, 128, 128))
        canvas.paste(crop, (room_left, room_top))
        crop = canvas
    crop.thumbnail((size, size))
    out = io.BytesIO()
    crop.save(out, "JPEG", quality=92 if alone else 85)
    return out.getvalue()


# --- base, en lecture seule ------------------------------------------------------------

class Face(NamedTuple):
    id: str
    group: str
    asset: str


class Person(NamedTuple):
    id: str
    name: str
    hidden: bool


def connect():
    try:
        return psycopg.connect(host=os.environ.get("DB_HOST", "database"), port=os.environ.get("DB_PORT", "5432"),
                               user=os.environ["DB_USERNAME"], password=os.environ["DB_PASSWORD"],
                               dbname=os.environ["DB_DATABASE_NAME"], connect_timeout=10, autocommit=True,
                               options="-c default_transaction_read_only=on")
    except psycopg.Error as exc:
        raise ImmichError(f"La base d'Immich ne répond pas ({exc})") from exc


def people(db, user: str) -> Dict[str, Person]:
    rows = db.execute('SELECT "personGroupId"::text, name, "isHidden" FROM person WHERE "ownerId" = %s', (user,))
    return {r[0]: Person(r[0], r[1].strip(), r[2]) for r in rows}


def faces(db, user: str) -> List[Face]:
    """Visages rangés dans un groupe, du plus ancien au plus récent."""
    return [Face(*r) for r in db.execute(
        'SELECT f.id::text, f."personGroupId"::text, f."assetId"::text FROM asset_face f '
        'JOIN asset a ON a.id = f."assetId" '
        'WHERE a."ownerId" = %s AND f."personGroupId" IS NOT NULL AND f."deletedAt" IS NULL '
        'AND f."isVisible" AND a."deletedAt" IS NULL AND a.visibility <> \'locked\' '
        'ORDER BY a."fileCreatedAt", f.id', (user,))]


def embeddings(db, ids: List[str]) -> Dict[str, np.ndarray]:
    out: Dict[str, np.ndarray] = {}
    with db.cursor(binary=True) as cur:
        for i in range(0, len(ids), 2000):
            cur.execute('SELECT "faceId"::text, embedding FROM face_search WHERE "faceId" = ANY(%s::uuid[])',
                        (ids[i:i + 2000],))
            for face, raw in cur:
                # Format binaire de pgvector : dimension, réservé, puis des float4.
                v = np.frombuffer(raw, ">f4", offset=4).astype(np.float32)
                norm = float(np.linalg.norm(v))
                if norm:
                    out[face] = v / norm
    return out


def photo_info(db, ids: List[str]) -> Dict[str, tuple]:
    """Visage -> (côté rapporté à celui de la photo, date de la photo)."""
    return {r[0]: (float(r[1]), float(r[2])) for r in db.execute(
        'SELECT f.id::text, GREATEST(f."boundingBoxX2" - f."boundingBoxX1", f."boundingBoxY2" - f."boundingBoxY1")'
        '::float / GREATEST(f."imageWidth", f."imageHeight", 1), EXTRACT(EPOCH FROM a."fileCreatedAt") '
        'FROM asset_face f JOIN asset a ON a.id = f."assetId" WHERE f.id = ANY(%s::uuid[])', (ids,))}


def photo_time(db, asset: str) -> float:
    """Heure de la prise de vue, celle de l'endroit : à afficher sans fuseau (UTC)."""
    row = db.execute('SELECT EXTRACT(EPOCH FROM "localDateTime") FROM asset WHERE id = %s', (asset,)).fetchone()
    return float(row[0]) if row and row[0] is not None else 0.0


def face_model(db) -> str:
    """Modèle de visages choisi dans les réglages d'Immich."""
    row = db.execute("SELECT value #>> '{machineLearning,facialRecognition,modelName}' FROM system_metadata "
                     "WHERE key = 'system-config'").fetchone()
    return row[0] if row and row[0] else "buffalo_l"


def group_faces(db, user: str, group: str) -> List[str]:
    """TOUS les visages du groupe, même masqués : de quoi le recréer."""
    return [r[0] for r in db.execute(
        'SELECT f.id::text FROM asset_face f JOIN asset a ON a.id = f."assetId" '
        'WHERE a."ownerId" = %s AND f."personGroupId" = %s AND f."deletedAt" IS NULL', (user, group))]


def still_in(db, ids: List[str], group: str) -> List[str]:
    return [r[0] for r in db.execute(
        'SELECT id::text FROM asset_face WHERE id = ANY(%s::uuid[]) AND "personGroupId" = %s', (ids, group))]


def own_face(db, user: str, face: str) -> Optional[str]:
    """Photo d'un visage, si elle appartient bien à ce compte."""
    row = db.execute('SELECT a.id::text FROM asset_face f JOIN asset a ON a.id = f."assetId" '
                     'WHERE f.id = %s AND a."ownerId" = %s AND a.visibility <> \'locked\'', (face, user)).fetchone()
    return row[0] if row else None
