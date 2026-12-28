"""Frigate : sa bibliothèque de visages, par son API interne (port 5000, sans
mot de passe, joignable seulement du réseau Docker), et l'empreinte de ses
images, calculée par le service d'Immich pour être comparable à ses photos."""

import io
import json
import os
import re
import time
import unicodedata
import urllib.error
import urllib.request
from typing import Dict, List, NamedTuple, Optional
from urllib.parse import quote

import numpy as np
from PIL import Image

URL = os.environ.get("FRIGATE_URL", "").rstrip("/")       # vide : pas de Frigate
ML_URL = os.environ.get("IMMICH_ML_URL", "http://immich-machine-learning:3003").rstrip("/")
TRAIN = "train"            # visages vus récemment par les caméras
SMALL = 48                 # côté minimal d'un visage de caméra, en pixels
GRAY = 0.06                # saturation d'une image infrarouge


class FrigateError(Exception):
    pass


class NoFace(FrigateError):
    """Frigate n'a pas trouvé de visage sur cette photo : en envoyer une autre."""


class Failed(FrigateError):
    """Frigate a échoué : à cause de cette photo, ou parce qu'il est bloqué."""


class Look(NamedTuple):
    vector: Optional[np.ndarray]   # None : trop petit, flou ou infrarouge
    side: int


def request(method: str, url: str, data: Optional[bytes] = None, ctype: str = "application/json",
            timeout: int = 60) -> bytes:
    # Frigate garde ses réponses 5 s : sans cet en-tête (celui de sa propre page),
    # la liste relue juste après un envoi serait encore l'ancienne.
    req = urllib.request.Request(url, data=data, method=method, headers={
        "X-Cache-Bypass": "1", **({"Content-Type": ctype} if data else {})})
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            return resp.read()
    except urllib.error.HTTPError as exc:
        raw = exc.read()
        try:
            why = str(json.loads(raw).get("message"))
        except (ValueError, AttributeError):
            why = raw[:120].decode(errors="replace")
        kind = NoFace if why.startswith("No face") else Failed if why.startswith("Could not process") else FrigateError
        raise kind(f"refus {exc.code} : {why.rstrip('.')}") from exc
    except OSError as exc:
        raise FrigateError(f"ne répond pas ({exc})") from exc


def multipart(parts: Dict[str, tuple]) -> tuple:
    """(corps, type) ; ``parts`` : nom -> (nom de fichier ou "", contenu)."""
    mark = os.urandom(16).hex()
    body = b"".join(
        f'--{mark}\r\nContent-Disposition: form-data; name="{name}"'.encode()
        + (f'; filename="{file}"\r\nContent-Type: application/octet-stream'.encode() if file else b"")
        + b"\r\n\r\n" + content + b"\r\n" for name, (file, content) in parts.items())
    return body + f"--{mark}--\r\n".encode(), f"multipart/form-data; boundary={mark}"


# --- noms --------------------------------------------------------------------------

def folder_name(name: str) -> str:
    """Nom accepté par Frigate ; vide s'il n'en reste rien."""
    clean = " ".join(re.sub(r"[^\w\s'-]", " ", unicodedata.normalize("NFC", name)).split())[:50].strip()
    return "" if clean.casefold() in (TRAIN, "unknown") else clean


def key(name: str) -> str:
    """Pour comparer un nom d'Immich et un nom de Frigate (qui écrit « _ » pour « - »)."""
    return " ".join(re.sub("[_-]", " ", folder_name(name)).casefold().split())


class Sighting(NamedTuple):
    event: str             # un passage devant la caméra
    file: str
    name: str              # ce que Frigate a cru reconnaître
    score: float


def sighting(file: str) -> Optional[Sighting]:
    m = re.fullmatch(r"(\d+\.\d+-\w+)-\d+\.\d+-(.+)-([\d.e-]+)\.webp", file)
    try:
        return Sighting(m[1], file, "" if m[2] == "unknown" else m[2], float(m[3])) if m else None
    except ValueError:
        return None


# --- API ----------------------------------------------------------------------------

def library() -> Dict[str, List[str]]:
    data = json.loads(request("GET", f"{URL}/api/faces"))
    if not isinstance(data, dict):
        raise FrigateError("réponse inattendue")
    return {name: sorted(files) for name, files in data.items() if files}


def image(folder: str, file: str) -> bytes:
    return request("GET", f"{URL}/clips/faces/{quote(folder, safe='')}/{quote(file, safe='')}")


def cameras(events: List[str]) -> Dict[str, str]:
    """Nom de la caméra de chaque passage que Frigate connaît encore."""
    out: Dict[str, str] = {}
    for i in range(0, len(events), 50):
        found = json.loads(request("GET", f"{URL}/api/event_ids?ids={quote(','.join(events[i:i + 50]))}", timeout=10))
        out.update({str(e["id"]): str(e["camera"]) for e in found if isinstance(e, dict) and e.get("camera")})
    return out


def _post(path: str, body: Dict, method: str = "POST") -> None:
    request(method, f"{URL}/api/faces/{path}", json.dumps(body).encode())


def _arrived(name: str, action) -> str:
    """Nom du fichier que ``action`` a ajouté chez ``name``."""
    before = set(library().get(name, []))
    action()
    new = [f for f in library().get(name, []) if f not in before]
    if not new:
        raise FrigateError("l'image n'a pas été enregistrée")
    return max(new)


def register(name: str, jpeg: bytes) -> str:
    body, ctype = multipart({"file": ("face.jpg", jpeg)})
    return _arrived(name, lambda: request("POST", f"{URL}/api/faces/{quote(name, safe='')}/register",
                                          body, ctype, 120))


def train(name: str, file: str) -> str:
    return _arrived(name, lambda: _post(f"train/{quote(name, safe='')}/classify", {"training_file": file}))


def move(name: str, file: str, new: str) -> str:
    return _arrived(new, lambda: _post(f"{quote(name, safe='')}/reclassify", {"id": file, "new_name": new}))


def delete(name: str, files: List[str]) -> None:
    _post(f"{quote(name, safe='')}/delete", {"ids": files})


def rename(old: str, new: str) -> None:
    _post(f"{quote(old, safe='')}/rename", {"new_name": new}, "PUT")


# --- empreinte --------------------------------------------------------------------------

def opened(raw: bytes) -> Image.Image:
    return Image.open(io.BytesIO(raw)).convert("RGB")


def saturation(img: Image.Image) -> float:
    return float(np.asarray(img.convert("HSV"))[..., 1].mean()) / 255


def look(raw: bytes, model: str) -> Look:
    """Frigate garde le visage seul ; le détecteur d'Immich a besoin de marge."""
    try:
        img = opened(raw)
    except (OSError, ValueError):
        return Look(None, 0)
    side = min(img.size)
    if side < SMALL or saturation(img) < GRAY:
        return Look(None, side)
    pad = max(img.size) * 6 // 10
    canvas = Image.new("RGB", (img.width + 2 * pad, img.height + 2 * pad), (128, 128, 128))
    canvas.paste(img, (pad, pad))
    out = io.BytesIO()
    canvas.save(out, "PNG")
    entries = {"facial-recognition": {"detection": {"modelName": model, "options": {"minScore": 0.6}},
                                      "recognition": {"modelName": model}}}
    body, ctype = multipart({"entries": ("", json.dumps(entries).encode()), "image": ("face.png", out.getvalue())})
    for last in (False, True):                 # le service redémarre après une pause
        try:
            found = json.loads(request("POST", f"{ML_URL}/predict", body, ctype, 180)).get("facial-recognition") or []
            break
        except FrigateError as exc:
            if last:
                raise FrigateError(f"le service de visages d'Immich : {exc}") from exc
            time.sleep(5)
    if not found:
        return Look(None, side)
    area = lambda f: (f["boundingBox"]["x2"] - f["boundingBox"]["x1"]) * (f["boundingBox"]["y2"] - f["boundingBox"]["y1"])
    v = np.array(json.loads(max(found, key=area)["embedding"]), np.float32)
    return Look(v / max(float(np.linalg.norm(v)), 1e-9), side)


def selftest() -> None:
    assert folder_name(" Jean/Pierre: O'Neil ") == "Jean Pierre O'Neil" and folder_name("Train") == ""
    assert folder_name("Zoé-Lou") == "Zoé-Lou" and folder_name("???") == ""
    assert key("Mamie_Jo") == key("mamie jo") and key("Zoé-Lou") == key("Zoe\u0301_lou")
    s = sighting("1766400000.123456-ab12cd-1766400003.5-Zoé_Lou-0.83.webp")
    assert s == Sighting("1766400000.123456-ab12cd", s.file, "Zoé_Lou", .83)
    assert sighting("1766400000.1-ab12cd-1766400003.5-unknown-0.0.webp").name == "" and sighting("x.webp") is None
    body, ctype = multipart({"a": ("", b"1"), "file": ("f.jpg", b"2")})
    assert body.count(ctype.split("=")[1].encode()) == 3 and b'filename="f.jpg"' in body
    assert look(b"pas une image", "m") == Look(None, 0)
    gray = io.BytesIO()
    Image.new("RGB", (90, 90), (99, 99, 99)).save(gray, "PNG")
    assert look(gray.getvalue(), "m") == Look(None, 90)
