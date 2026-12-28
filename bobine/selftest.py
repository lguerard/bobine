"""Auto-test de la page et des réponses, avec un Immich en mémoire (fake.py)."""

import http.client
import json
import re
import tempfile
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Dict
from unittest import mock

import numpy as np

from bobine import app, immich, learn, notify
from bobine.app import Account
from bobine.fake import FakeFrigate, FakeImmich
from bobine.link import UserError
from bobine.strays import spread


def run() -> None:
    test_page()
    test_public_url()
    test_others()
    test_account()
    test_excluded()
    test_doubles()
    test_notify()


def test_page() -> None:
    """La page n'appelle que des routes qui existent, et ne cherche que des éléments qu'elle a."""
    page = app.PAGE.read_text()
    html, script = page.split("<script>")
    called = set(re.findall(r'"(/api/[a-z/]+)"', script))
    assert "/api/answer" in called and called - {"/api/login", "/api/logout"} <= {*app.GET, *app.GET_FACE, *app.POST}
    wanted, ids = set(re.findall(r'\$\("(\w+)"\)', script)), re.findall(r'\sid="(\w+)"', html)
    assert "question" in wanted and wanted <= set(ids) and len(ids) == len(set(ids))
    assert "{{version}}" in html


def test_public_url() -> None:
    assert immich.public_url(" https://photos.exemple.fr/ ") == "https://photos.exemple.fr"
    assert immich.public_url("http://10.0.0.2:2283/immich") == "http://10.0.0.2:2283/immich"
    for text in ("", "photos.exemple.fr", "javascript:alert(1)", "https://", "ftp://x", "http://x/?a", "http://[x"):
        assert immich.public_url(text) == "", text


def test_others() -> None:
    """Autres personnes proposées : proches, d'un autre nom, jamais refusées ni déjà sur la photo."""
    P, F = immich.Person, immich.Face
    with tempfile.TemporaryDirectory() as tmp, mock.patch.object(app, "CONFIG_DIR", Path(tmp)):
        account = Account("x")
        names = {"a": "Léa", "b": "léa", "c": "Tom", "d": "Zoé", "e": "Paul", "g": ""}
        account.people = {p: P(p, n, False) for p, n in names.items()}
        account.groups = {p: [F(p + "1", p, "photo-" + p)] for p in names}
        account.fine = {p: fs for p, fs in account.groups.items() if p != "g"}

        def others(*distances) -> tuple:
            account.conclude(np.array([distances]), list("abcde"), ["g"])
            return account.matches[0].name, account.matches[0].others

        assert others(.30, .31, .35, .36, .37) == ("Léa", ("c", "d"))      # deux au plus, homonyme écarté
        assert others(.30, .31, .35, .50, .60) == ("Léa", ("c",))          # trop loin
        account.note("g", "c", "Tom", .4, False)
        assert others(.30, .31, .32, .36, .60) == ("Léa", ("d",))          # déjà refusé
        account.fine["d"] = [F("d1", "d", "p1"), F("d2", "d", "p2")]
        account.groups["g"] = [F("g1", "g", "p1"), F("g2", "g", "p2")]
        assert others(.30, .31, .32, .36, .60) == ("Léa", ())              # sur les mêmes photos
        assert [n["name"] for n in account.known()] == ["Léa", "léa", "Tom", "Zoé", "Paul"]
        account.link.data["off"] = ["tom"]
        assert account.link.others([(.3, "léa"), (.32, "tom"), (.4, "zoé"), (.5, "paul")]) == ("zoé",)


def test_account() -> None:
    """Répondre, annuler, déplacer, avec un Immich en mémoire ; puis par HTTP."""
    box = FakeImmich()
    user, stranger = box.user("lea@exemple.fr"), box.user("tom@exemple.fr")
    lea, tom, zoe = box.look(), box.look(), box.look()
    p_lea, p_tom = box.group(user, "Léa", lea, 12), box.group(user, "Tom", tom, 12)
    g_lea, g_tom, g_zoe = box.group(user, "", lea, 3), box.group(user, "", tom, 2), box.group(user, "", zoe, 4)
    lost = box.add(user, p_tom, lea, 3)                         # Léa, rangée chez Tom
    foreign = box.inside(box.group(stranger, "Autre", box.look(), 2))[0]
    before, config = dict(app._accounts), app.CONFIG_DIR
    with tempfile.TemporaryDirectory() as tmp, box.patched(), mock.patch.object(app, "log"):
        app.CONFIG_DIR = Path(tmp)
        account = Account(user)
        account.saved["key"] = user

        def look() -> Dict:
            account.work()
            assert not account.error, account.error
            return account.state()

        def refused(action) -> str:
            try:
                action()
            except UserError as exc:
                return str(exc)
            raise AssertionError("aurait dû être refusé")

        state = look()
        assert {(m.group, m.name) for m in account.matches} == {(g_lea, "Léa"), (g_tom, "Tom")}
        assert account.unmatched == [g_zoe] and state["left"] == 2 and state["strays"]["left"] == 1
        # La suite est chargée d'avance : ici, l'autre groupe, puis celui qui ne ressemble à personne.
        first = state["question"]["group"]
        after = {g_lea: g_tom, g_tom: g_lea}[first]
        assert {f"/face/{f}" for f in box.inside(after)} <= set(state["prefetch"])
        assert not {f"/face/{f}" for f in box.inside(first)} & set(state["prefetch"])
        account.saved["later"][after] = time.time() + 60
        assert account.state()["prefetch"] == [f"/face/{f}" for f in spread(box.inside(g_zoe), 4)]
        account.saved["later"].clear()
        # Une seule personne : ses questions et leur suite, sans toucher aux totaux.
        for who, group in (("léa", g_lea), ("Tom", g_tom)):
            seen = account.state(who)
            assert seen["person"].casefold() == who.casefold() and seen["question"]["group"] == group
            assert (seen["asked"], seen["left"], seen["nameless"], seen["prefetch"]) == (1, 2, 1, [])
            assert seen["strays"]["asked"] == seen["strays"]["left"] == 1       # rangés chez Tom, ressemblent à Léa
        assert account.state("Personne")["person"] == "" and account.state("Personne")["asked"] == 2
        account.saved["later"][g_lea] = time.time() + 60
        assert (account.state("Léa")["question"], account.state("Léa")["left"]) == (None, 1)
        account.saved["later"].clear()
        # Où en est chaque personne.
        said = {p["name"]: p for p in account.learning()["people"]}
        assert said["Léa"]["groups"] == {"state": "few", "need": 3, "alike": None, "rivals": []}
        twin, spare = next(m for m in account.matches if m.group == g_lea), account.matches
        assert twin.rival == "Tom"
        account.matches = [twin._replace(runner_up=twin.distance + .05), twin._replace(runner_up=twin.distance + .1)]
        account.saved["answers"] = [{"id": -i, "distance": .5, "ok": i > 1, "undone": False, "auto": False, "name": "Léa",
                                     "person": p_lea, "group": "x", "faces": [], "done": "", "also": None}
                                    for i in range(1, 26)]
        account.saved["answers"][0]["distance"] = .4
        said = account.learning()
        mine = next(p for p in said["people"] if p["name"] == "Léa")
        assert mine["groups"] == {"state": "held", "need": 0, "alike": 63, "rivals": [("Tom", 1)]}
        assert mine["strays"]["state"] == "few" and not said["groups"]["paused"]
        # Retenue remise à zéro : trois nouveaux « Oui », et aucun refus oublié.
        account.saved["answers"][0]["group"] = g_lea
        auto = {**account.saved["answers"][5], "id": -99, "auto": True}            # pas encore contestée
        account.saved["answers"].append(auto)
        easy = twin._replace(group=twin.group[:7] + "1" + twin.group[8:], distance=.1, runner_up=.9, together=False)
        count = lambda: learn.limit(account.lessons())
        whole, denied = count(), account.rejected()
        assert learn.automatic(easy, account.lessons(), whole[0]) and denied == {g_lea: {"léa"}}
        assert refused(lambda: account.forgive("Léa", True)) and refused(lambda: account.forgive("Tom", False))
        account.forgive("léa", False)
        assert account.rejected() == denied and count() == whole and "forgiven" not in auto
        for new in range(4):
            assert learn.automatic(easy, account.lessons(), whole[0]) == (new >= 3)
            account.note("y", p_lea, "Léa", .5, True, done="merge")
        assert refused(lambda: account.forgive("Léa", False))                       # plus rien à oublier
        auto["undone"] = True                                # contestée après coup : retient de nouveau
        assert learn.person_limit(account.lessons(), "Léa", .5) == .47
        account.conclude(np.full((3, 2), .3), [p_lea, p_tom], [g_lea, g_tom, g_zoe])
        assert next(m.name for m in account.matches if m.group == g_lea) == "Tom"   # toujours refusé pour Léa
        account.matches, account.saved["answers"] = spare, []
        # Oui, puis annulé : le groupe revient, sous un autre identifiant.
        done = account.answer(g_lea, p_lea, "yes")
        assert len(box.inside(p_lea)) == 15 and g_lea not in box.people[user]
        assert refused(lambda: account.answer(g_lea, p_lea, "yes"))
        account.undo(done["undo"])
        look()
        g_lea = next(m.group for m in account.matches if m.name == "Léa")
        assert len(box.inside(p_lea)) == 12 and len(box.inside(g_lea)) == 3 and account.lessons() == []
        # Non : plus proposé, même après une nouvelle lecture.
        assert refused(lambda: account.answer(g_tom, p_lea, "no"))        # la suggestion a changé
        account.answer(g_tom, p_tom, "no")
        look()
        assert g_tom in account.unmatched and [m.name for m in account.matches] == ["Léa"]
        # Quelqu'un d'autre : rangé chez Tom, et « non » pour Léa ; les deux s'annulent ensemble.
        done = account.answer(g_lea, p_lea, "other", "tom")
        assert len(box.inside(p_tom)) == 18 and [a.ok for a in account.lessons()] == [False, False]
        assert [a["distance"] for a in account.saved["answers"] if a["id"] == done["undo"]] == [None]
        account.undo(done["undo"])
        assert len(box.inside(p_tom)) == 15 and [a.person for a in account.lessons()] == ["tom"]
        # Mal rangés : déplacés, puis rendus.
        look()
        stray = account.strays[0]
        assert set(stray.faces) == set(lost) and (stray.owner, stray.person) == (p_tom, p_lea)
        done = account.answer(stray.faces[0], p_lea, "yes")
        assert set(lost) <= set(box.inside(p_lea)) and account.strays == []
        account.undo(done["undo"])
        assert set(lost) <= set(box.inside(p_tom))
        # Changé dans Immich entre-temps : refusé, rien de déplacé.
        look()
        box.faces[lost[0]][0] = p_lea
        assert refused(lambda: account.answer(stray.faces[0], p_lea, "yes")) and lost[1] in box.inside(p_tom)
        # Renommée pendant un arrêt : le « non » tient toujours.
        box.people[user][p_tom] = box.people[user][p_tom]._replace(name="Thomas")
        account = Account(user)
        look()
        assert g_tom in account.unmatched and account.saved["answers"][-1]["done"] == "move"
        # Ignoré par erreur : rétabli, le « non » avec. Retiré de quelqu'un : il en reste retiré.
        done = account.answer(g_zoe, "", "unknown")
        g_auto = box.group(user, "", lea, 3)
        account.saved["ignored"].append(g_auto)
        account.note(g_auto, p_lea, "Léa", .3, False, done="ignore")
        g_out, g_gone = box.group(user, "", tom, 3), "disparu"
        account.saved["ignored"] += [g_out, g_gone, p_tom]
        account.note(lost[1], g_out, "", None, True, done="out", faces=[lost[1]],
                     **{"from": p_tom, "from_name": "Thomas"})
        state = look()
        assert [g["group"] for g in state["ignored"]["groups"]] == [g_out, g_auto, g_zoe]
        assert not {g_out, g_auto, g_zoe} & {*account.unmatched, *(m.group for m in account.matches)}
        for g in (g_gone, p_tom, p_lea):                     # disparu, nommé, jamais ignoré
            assert refused(lambda: account.restore(g))
        lessons = len(account.lessons())
        account.restore(g_auto)
        account.restore(g_out)
        assert len(account.lessons()) == lessons - 1
        assert account.rejected()[g_out] == {"thomas"} and g_auto not in account.rejected()
        look()
        assert g_auto in {m.group for m in account.matches} and g_out in account.unmatched
        account.undo(done["undo"])
        assert account.ignored() == []
        # Vérifiés : comptés au-delà des 40 montrés, sans rien apprendre.
        for _ in range(45):
            account.note("g", p_lea, "Léa", .2, True, auto=True, done="merge", faces=["f"])
        state, before_seen = account.state(), json.dumps([account.saved["answers"], account.saved["sure"]])
        last = state["autos"][0]["id"]
        account.dirty = False
        assert state["unseen"] == 45 and len(state["autos"]) == 40 and all(a["new"] for a in state["autos"])
        account.note("g", p_lea, "Léa", .2, True, auto=True, done="merge", faces=["f"])     # rangé entre-temps
        account.set_seen(last)
        account.set_seen(last - 3)
        account.set_seen("9")
        assert account.state()["unseen"] == 1 and account.saved["seen"] == last
        assert json.dumps([account.saved["answers"][:-1], account.saved["sure"]]) == before_seen and not account.dirty
        account.set_seen(10 ** 9)
        assert account.saved["seen"] == account.saved["next"] - 1
        del account.saved["answers"][-46:]
        # Immich en panne : dit dans la page, réessayé bientôt, rien de perdu.
        box.down = True
        account.work()
        assert account.error and account.state()["error"] and len(Account(user).saved["answers"]) > 3
        box.down = False
        look()
        app._accounts.clear()
        try:
            test_http(user, box.inside(p_lea)[0], foreign, g_zoe)
        finally:
            app._accounts.clear()
            app._accounts.update(before)
            app.CONFIG_DIR = config


def test_http(user: str, face: str, foreign: str, group: str) -> None:
    server = ThreadingHTTPServer(("127.0.0.1", 0), app.Handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    cookie = ""

    def ask(path: str, body=None, **headers) -> tuple:
        conn = http.client.HTTPConnection("127.0.0.1", server.server_port, timeout=10)
        conn.request("GET" if body is None else "POST", path, None if body is None else json.dumps(body),
                     {"Content-Type": "application/json", "Cookie": cookie, **headers})
        reply = conn.getresponse()
        data = reply.read()
        conn.close()
        return reply.status, json.loads(data) if reply.getheader("Content-Type") == "application/json" else data, reply

    try:
        assert ask("/")[0] == 200 and ask("/health")[1] == {"version": app.VERSION}
        assert ask("/api/state")[0] == 401 and ask(f"/face/{face}")[0] == 401 and ask("/api/undo", {"id": 1})[0] == 401
        login_as = {"email": "lea@exemple.fr", "password": "ok"}
        assert ask("/api/login", {**login_as, "password": "non"})[0] == 400
        assert ask("/api/login", login_as, Origin="http://ailleurs")[0] == 403
        assert ask("/api/login", login_as, **{"Content-Type": "text/plain"})[0] == 403
        cookie = ask("/api/login", login_as)[2].getheader("Set-Cookie").split(";")[0]
        app._accounts[user].work()
        assert ask("/api/state?person=l%C3%A9a")[1]["person"] == "Léa"
        assert {p["name"] for p in ask("/api/learning")[1]["people"]} == {"Léa", "Thomas"}
        assert ask("/api/state?person=%3Cb%3E&x")[1]["person"] == ""
        assert ask("/api/state")[1]["ready"] and ask("/api/rien", {})[0] == 404
        status, data, _ = ask(f"/face/{face}")
        assert status == 200 and data[:2] == b"\xff\xd8"
        status, data, reply = ask(f"/photo/{face}")
        assert status == 200 and data[8:12] == b"WEBP" and reply.getheader("Content-Type") == "image/webp"
        status, data, _ = ask(f"/api/photo/{face}")
        assert status == 200 and data["frame"] == [.25, .25, .25, .5] and data["at"] > 0
        for route in app.GET_FACE:                           # ni le visage d'un autre compte, ni sans connexion
            assert ask(route + foreign)[0] == ask(route + "x")[0] == 404
            assert ask(route + face, Cookie="")[0] == 401
        assert ask("/api/answer", {"group": group, "kind": "later"})[1]["undo"] is None
        assert ask("/api/refresh")[0] == 404                 # jamais par un simple lien
        account = app._accounts[user]                        # une seule analyse à la fois, puis une pause
        for dirty, checked, wakes in ((True, 0, False), (False, time.time(), False), (False, 0, True)):
            account.dirty, account.checked = dirty, checked
            with mock.patch.object(account, "wake") as wake:
                assert ask("/api/refresh", {})[1]["said"] and wake.called == wakes
        assert "Max-Age=0" in ask("/api/logout", {})[2].getheader("Set-Cookie")
        assert ask("/api/auto", {"on": False})[0] == 200 and not ask("/api/state")[1]["auto"]
    finally:
        server.shutdown()
        server.server_close()


def test_excluded() -> None:
    """Écarter quelqu'un de Frigate : seules les photos envoyées par Bobine en partent."""
    fake, cams = FakeImmich(), FakeFrigate()
    user = fake.user("a@b.c")
    lea, tom = fake.look(), fake.look()
    p_lea, p_tom = fake.group(user, "Léa", lea, 12, .3), fake.group(user, "Tom", tom, 12, .3)
    with tempfile.TemporaryDirectory() as tmp, fake.patched(), cams.patched(), \
            mock.patch.object(app, "CONFIG_DIR", Path(tmp)), mock.patch.object(app, "log"), \
            mock.patch.dict(app._accounts, clear=True):
        account = Account(user)
        account.saved["key"] = user
        app._accounts[user] = account
        link = account.link
        link.switch(True)
        account.refresh()
        account.dirty = False
        mine = [cams.add("Léa", lea), cams.add("Léa", lea, "Léa-1800000000.5.webp")]    # par l'utilisateur, par une caméra
        link.work()
        files = lambda name: set(cams.library.get(name, ()))
        ours = files("Léa") - set(mine)
        assert not link.error and len(files("Tom")) == 4 and ours and len(ours) == 3    # la photo ajoutée compte
        # Celle de l'utilisateur est retrouvée dans Immich et suivie, sans devenir « envoyée par Bobine ».
        assert {e["file"] for e in link.data["sent"].values() if e.get("ours")} == ours | files("Tom")
        assert mine[0] in {e["file"] for e in link.data["sent"].values()}
        said = {p["name"]: p for p in link.choice()["people"]}
        assert (said["Léa"]["ours"], said["Léa"]["rest"], said["Léa"]["on"]) == (3, 2, True)
        assert _refused(lambda: link.include("personne", False))
        event = cams.seen("lea", lea, camera="entree_nord")
        link.work()
        assert [q.guess for q in link.questions] == ["léa"]
        # La caméra, demandée une fois ; sans elle, la question reste.
        assert link.state()["question"]["camera"] == "entree nord" and link.cameras == {event: "entree_nord"}
        asked = lambda: sum("event_ids" in a for a in cams.asked)
        count = asked()
        link.place()
        assert asked() == count == 1
        link.cameras, cams.down = {}, True
        link.place()
        with mock.patch.object(cams, "request", lambda *a, **k: b'[{"id": 1}, 2]'), cams.patched():
            cams.down = False
            link.place()
        assert link.state()["question"]["camera"] == "" and not link.error
        # Écartée, avec un arrêt de Frigate au milieu : repris au passage suivant.
        link.include("léa", False)
        assert link.questions == []                      # et pas « Est-ce Tom ? »
        cams.down = True
        link.work()
        assert link.error and files("Léa") == set(mine) | ours and len(link.data["excluded"]) == 1
        cams.down, before = False, files("Tom")
        for _ in range(3):
            link.work()
        assert not link.error and files("Léa") == set(mine) and files("Tom") == before
        assert "léa" not in link.data["off"] and link.data["refused"] == [] and link.questions == []
        assert not link.choice()["people"][0]["on"] or not link.choice()["people"][1]["on"]
        assert not any("Léa" in a or "L%C3%A9a" in a for a in cams.asked[-3:] if a.startswith("POST"))
        # Retirées de Frigate par Bobine, arrêtée avant de le noter : ce n'est pas l'utilisateur qui les refuse.
        link.include("tom", False)
        spare = dict(link.data["sent"])
        link.work()
        assert not files("Tom")
        link.data["sent"].update(spare)
        link.work()
        assert link.data["off"] == link.data["refused"] == []
        link.include("tom", True)
        link.work()
        assert files("Tom")
        # Son sosie n'est pas proposé ; la nommer ailleurs ne la remet pas dans Frigate.
        twin = lea + .8 * fake.look()
        p_zoe = fake.group(user, "Zoé", twin / np.linalg.norm(twin), 12, .3)
        cams.seen("vague", fake.look())
        account.refresh()
        account.dirty = False
        link.work()
        assert len(files("Zoé")) == 4 and [q.guess for q in link.questions] == [""]     # nouvelle : envoyée d'office
        done = link.answer(link.questions[0].id, "", "other", "Léa")
        assert files("Léa") == set(mine) and len(link.data["excluded"]) == 1 and link.questions == []
        link.undo(done["undo"])
        assert len(link.questions) == 1
        # Renommée : toujours écartée. Réunie à une autre : celle-ci reste dans Frigate.
        fake.people[user][p_lea] = fake.people[user][p_lea]._replace(name="Léa M")
        account.refresh()
        assert link.barred() == {"léa m"}
        fake.people[user][p_lea] = fake.people[user][p_lea]._replace(name="Léa")
        account.refresh()
        account.dirty = False
        assert _refused(lambda: link.include("léa m", True))
        link.include("léa", True)
        link.work()
        assert set(mine) < files("Léa") and link.data["excluded"] == []
        link.include("tom", False)
        for f in fake.inside(p_tom):
            fake.faces[f][0] = p_zoe
        del fake.people[user][p_tom]
        account.refresh()
        assert link.data["excluded"] == [] and link.barred() == set()
        # Dossier fait d'images de l'utilisateur, dont l'origine n'est pas notée : intact.
        for e in link.data["sent"].values():
            e.pop("ours", None)
        first = next(f for f in files("Zoé") if "_" in f)                           # et même en double
        cams.library["Zoé"]["Zoé_1800000000.7.webp"] = cams.library["Zoé"][first]
        kept = files("Zoé")
        link.include("zoé", False)
        account.dirty = False
        link.work()
        link.work()
        assert not link.error and files("Zoé") >= kept
        # Son homonyme est la même personne : la réunir à lui la garde écartée.
        twin = fake.group(user, "Zoé", twin, 9, .3)
        account.refresh()
        assert link.barred() == {"zoé"}
        for f in fake.inside(p_zoe):
            fake.faces[f][0] = twin
        del fake.people[user][p_zoe]
        account.refresh()
        assert link.data["excluded"] == [twin]


def test_doubles() -> None:
    """Doublons de personnes : signalés, jamais réunis ; « ce sont deux personnes » est retenu."""
    fake = FakeImmich()
    user, lea = fake.user("a@b.c"), fake.look()
    one, two = fake.group(user, "Léa", lea, 9, .3), fake.group(user, "Mimi", lea, 6, .3)
    old = fake.group(user, "Zoé", fake.look(), 5, .3)
    fake.group(user, "Tom", fake.look(), 9, .3)
    with tempfile.TemporaryDirectory() as tmp, fake.patched(), mock.patch.object(app, "CONFIG_DIR", Path(tmp)), \
            mock.patch.object(app, "log"):
        account = Account(user)
        account.saved["key"] = user

        def shown() -> list:
            account.refresh()
            return [{p["id"] for p in d["people"]} for d in account.state()["doubles"]]

        before = {f: g for f, (g, _) in fake.faces.items()}
        assert shown() == [{one, two}] and account.lessons() == []
        assert _refused(lambda: account.set_distinct(one, old)) and _refused(lambda: account.set_distinct(one, one))
        account.set_distinct(two, one)
        assert shown() == [] == Account(user).state()["doubles"] and {f: g for f, (g, _) in fake.faces.items()} == before
        # Le choix suit la personne : renommée, puis réunie à une autre dans Immich.
        fake.people[user][two] = fake.people[user][two]._replace(name="Lea")
        assert shown() == []
        new = fake.group(user, "Lea", lea, 9, .3)
        assert {one, new} in shown()
        account.set_distinct(one, new)
        for f in fake.inside(one):
            fake.faces[f][0] = new
        del fake.people[user][one]
        shown()
        assert account.saved["distinct"] == [sorted((two, new))]        # plus de paire avec elle-même
        # Jamais une photo de plus qu'une seule où elles sont ensemble.
        account.saved["distinct"] = []
        assert shown() == [{two, new}]
        for f, g in zip(fake.inside(two)[:2], fake.inside(new)):
            fake.faces[f][1] = fake.faces[g][1]
        assert shown() == []


def test_notify() -> None:
    """Ntfy : peu, une fois, sans rien de personnel ; un échec ne gêne rien et ne dit pas le jeton."""
    got, codes = [], []

    class Ntfy(BaseHTTPRequestHandler):
        def do_POST(self) -> None:
            body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            got.append((self.path, self.headers.get("Authorization"), body))
            self.send_response(codes[-1] if codes else 200)
            self.send_header("Location", "/ailleurs")
            self.send_header("Content-Length", "0")
            self.end_headers()

        def log_message(self, *args) -> None:
            pass

    server = ThreadingHTTPServer(("127.0.0.1", 0), Ntfy)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    url, logs, day = f"http://127.0.0.1:{server.server_port}", [], 86400
    with tempfile.TemporaryDirectory() as tmp, mock.patch.object(app, "CONFIG_DIR", Path(tmp)), \
            mock.patch.object(notify, "TARGET", (url, "sujet", "secret-jeton")), \
            mock.patch.dict(app._accounts, clear=True), mock.patch.dict("os.environ", no_proxy="*"):
        path = Path(tmp) / "notify.json"
        fresh = lambda: notify.Watch(path, app.write_private, logs.append)
        watch, fine = fresh(), {"immich": False, "frigate": False}
        t = 1.8e9
        watch.look(fine, [t] * 4, t)
        assert got == [] and not path.exists()
        watch.look(fine, [t] * 6, t)
        assert got == [("/", "Bearer secret-jeton", {"topic": "sujet", "title": "Bobine",
                                                    "message": "6 visages vus par tes caméras attendent un nom."})]
        watch.look(fine, [t + 9] * 9, t + day - 1)                   # une par jour, même après un redémarrage
        fresh().look(fine, [t] * 9, t + day)                         # et pas pour les mêmes visages
        assert len(got) == 1
        fresh().look(fine, [t + 9] * 5, t + day)
        assert len(got) == 2 and path.stat().st_mode & 0o77 == 0
        # Erreur : seulement si elle dure, une fois ; puis « de nouveau », une fois.
        said, t = (lambda: [m["message"] for *_, m in got[2:]]), t + day
        bad = {"immich": True, "frigate": None}
        watch = fresh()
        for late in (0, 600, 899):
            watch.look(bad, [], t + late)
        watch.look(fine, [], t + 900)
        watch.look(bad, [], t + 1000)
        assert said() == []
        watch.look(bad, [], t + 1900)
        watch.look(bad, [], t + 2900)
        assert said() == [notify.BLOCKED["immich"]]
        watch = fresh()
        watch.look({"immich": None, "frigate": None}, [], t + 3000)     # au démarrage, on ne sait pas encore
        assert len(said()) == 1
        watch.look(fine, [], t + 3100)
        watch.look(fine, [], t + 3200)
        assert said() == [notify.BLOCKED["immich"], notify.BACK["immich"]]
        # Envoi refusé ou redirigé : nouvel essai plus tard, rien de secret dans le journal.
        for code in (403, 302):
            codes.append(code)
            watch.look(fine, [t + 2 * day] * 5, t + 3 * day)
            watch.look(fine, [t + 2 * day] * 5, t + 3 * day + 60)
            watch.wait = 0
        assert len(got) == 6 and all(p == "/" for p, *_ in got)
        with mock.patch.object(notify, "TARGET", ("http://127.0.0.1:1", "sujet", "secret-jeton")):
            watch.look(fine, [t + 2 * day] * 5, t + 3 * day)
        assert logs == ["notification non envoyée (refus 403)", "notification non envoyée (refus 302)",
                        "notification non envoyée (URLError)"]
        codes.clear()
        watch.wait = 0
        watch.look(fine, [t + 2 * day] * 5, t + 3 * day)
        assert len(got) == 7
        # Ce que l'application en dit : hors du verrou, et « on ne sait pas » avant la première lecture.
        account, seen = Account("x"), []
        app._accounts["x"], account.saved["key"] = account, "k"
        spy = mock.Mock(look=lambda errors, faces: seen.append((errors["immich"], errors["frigate"], faces)))
        app.tell(spy)
        account.checked, account.dirty = 1.0, False
        app.tell(spy)
        with mock.patch("bobine.frigate.URL", "http://f"):
            account.link.data["on"] = True
            app.tell(spy)
            account.link.looked, account.link.again = 1.0, False
            app.tell(spy)
            account.link.error = "Frigate : refus de Léa."
            app.tell(spy)
        account.error = "Immich ne répond pas"
        app.tell(spy)
        assert [s[:2] for s in seen] == [(None, None), (False, None), (False, None), (False, False), (False, True),
                                         (True, None)]
    server.shutdown()
    server.server_close()


def _refused(run) -> bool:
    try:
        run()
    except UserError:
        return True
    return False
