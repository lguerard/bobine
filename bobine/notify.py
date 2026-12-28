"""Notifications facultatives, par ntfy : jamais un prénom, une photo ni le
détail d'une erreur, qui restent dans la page. Un échec d'envoi ne gêne rien."""

import json
import os
import re
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Callable, Dict, Optional

from bobine.immich import public_url

FACES = 5                  # nouveaux visages de caméra avant d'en parler
EVERY = 86400              # et au plus une fois par jour
LASTING = 900              # une erreur plus courte ne vaut pas une notification
PAUSE = 900                # après un envoi raté
TIMEOUT = 5

BLOCKED = {"immich": "Bobine n'arrive plus à travailler avec Immich.",
           "frigate": "Bobine n'arrive plus à synchroniser Frigate."}
BACK = {"immich": "Bobine travaille de nouveau avec Immich.",
        "frigate": "Bobine synchronise de nouveau Frigate."}


def settings(url: str, topic: str, token: str) -> Optional[tuple]:
    """(adresse, sujet, jeton), ou None si c'est vide ou invalide."""
    url, topic, token = public_url(url), topic.strip(), token.strip()
    good = url and re.fullmatch(r"[\w-]{1,64}", topic, re.ASCII) and re.fullmatch(r"[!-~]*", token)
    return (url, topic, token) if good else None


GIVEN = [os.environ.get(k, "") for k in ("NTFY_URL", "NTFY_TOPIC", "NTFY_TOKEN")]
TARGET = settings(*GIVEN)


class NoRedirect(urllib.request.HTTPRedirectHandler):
    """Ne pas donner le jeton à une autre adresse."""
    def redirect_request(self, *args) -> None:
        return None


def send(message: str) -> str:
    """"" si c'est parti, sinon la raison, sans adresse ni jeton."""
    url, topic, token = TARGET
    req = urllib.request.Request(url, json.dumps({"topic": topic, "title": "Bobine", "message": message}).encode(),
                                 {"Content-Type": "application/json",
                                  **({"Authorization": f"Bearer {token}"} if token else {})}, method="POST")
    try:
        with urllib.request.build_opener(NoRedirect).open(req, timeout=TIMEOUT):
            return ""
    except urllib.error.HTTPError as exc:
        exc.close()
        return f"refus {exc.code}"
    except Exception as exc:                   # y compris une réponse qui n'est pas du HTTP
        return type(exc).__name__


class Watch:
    """Ce qui a déjà été dit, gardé après un redémarrage."""

    def __init__(self, path: Path, write: Callable, log: Callable) -> None:
        self.path, self.write, self.log = path, write, log
        self.since: Dict[str, float] = {}      # erreur -> depuis quand
        self.told: Dict[str, float] = {}       # faces, immich, frigate -> quand c'était dit
        self.wait = 0.0
        try:
            self.told.update({k: float(v) for k, v in json.loads(path.read_text()).items()})
        except (OSError, ValueError, TypeError, AttributeError):
            pass

    def say(self, message: str, now: float) -> bool:
        why = send(message)
        if why:
            self.wait = now + PAUSE
            self.log(f"notification non envoyée ({why})")
        return not why

    def look(self, errors: Dict[str, Optional[bool]], seen: list, now: float = 0) -> None:
        """``errors`` : en panne, ou None si on ne sait pas ; ``seen`` : heure de
        chaque visage de caméra en attente."""
        now = now or time.time()
        before = dict(self.told)
        for kind, bad in errors.items():
            if bad:
                self.since.setdefault(kind, now)
            elif bad is not None:
                self.since.pop(kind, None)
            if now < self.wait or bad is None:
                continue
            if bad and kind not in self.told and now - self.since[kind] >= LASTING:
                if self.say(BLOCKED[kind], now):
                    self.told[kind] = now
            elif not bad and kind in self.told and self.say(BACK[kind], now):
                del self.told[kind]
        last = self.told.get("faces", 0)
        if now >= self.wait and now - last >= EVERY and sum(t > last for t in seen) >= FACES \
                and self.say(f"{len(seen)} visages vus par tes caméras attendent un nom.", now):
            self.told["faces"] = now
        if self.told != before:
            self.write(self.path, json.dumps(self.told).encode())


def selftest() -> None:
    assert settings("https://ntfy.sh/", " mon-sujet ", "") == ("https://ntfy.sh", "mon-sujet", "")
    for bad in (("", "t", ""), ("ntfy.sh", "t", ""), ("https://ntfy.sh", "", ""), ("https://ntfy.sh", "a/b", ""),
                ("https://ntfy.sh", "é", ""), ("https://ntfy.sh", "t", "a\nX: b")):
        assert settings(*bad) is None, bad
