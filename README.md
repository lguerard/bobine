<p align="center">
  <img src="bobine/logo.png" alt="Bobine" width="124">
</p>

# Bobine

Range dans [Immich](https://immich.app) les visages restés sans nom, corrige
ceux qui sont chez la mauvaise personne, et apprend de tes réponses jusqu'à le
faire seule.

Dans Immich, nommer quelqu'un n'étiquette qu'un **groupe** de visages. Les
autres groupes de la même personne restent sans nom, et Immich ne les compare
jamais entre eux. Bobine le fait : « Est-ce Léa ? » **Oui** fusionne le groupe
dans Immich.

- **Mal rangés.** Elle cherche aussi, chez chaque personne nommée, les visages
  qui ressemblent plus à quelqu'un d'autre (« Léa ou Tom ? ») ou à personne
  (« Est-ce bien Léa ? »). Ta réponse les déplace dans Immich, ou les confirme
  pour de bon. En attendant, ces visages douteux ne servent plus d'exemples.
- **Quelqu'un d'autre ?** `A` ouvre la liste des personnes déjà nommées, sans
  répondre « Non » d'abord. Les plus ressemblantes sont proposées à côté.
- **Une personne à la fois**, si tu veux : la liste au-dessus de la question.
- **Au clavier ou au doigt.** `→` et `←` répondent, `?` montre les autres
  raccourcis ; sur un téléphone, glisse la carte à droite ou à gauche.
- **Elle apprend.** Après 20 « Oui », elle range seule les groupes plus
  ressemblants que ceux déjà confirmés ; la limite avance avec les réponses.
  Un « Non » la retient pour la personne concernée (« Apprentissage par
  personne » montre où en est chacune, et l'oublie une fois le sosie nommé), des confusions chez
  plusieurs personnes l'arrêtent pour tout le monde. Un interrupteur coupe
  le rangement automatique. Les visages mal rangés ont leur propre compteur.
- **Jamais seule** quand deux personnes nommées sont trop proches (frères,
  sœurs), quand les deux visages sont sur une même photo, et une fois sur 15
  par contrôle.
- **Dans le doute, la photo entière.** Agrandis un visage, puis `Espace` : la
  photo complète, le visage encadré et la date.
- **Tout s'annule** depuis la page : « Erreur » remet les visages où ils
  étaient et compte comme un « Non ». « Tout marquer comme vérifié » vide la
  liste des rangements automatiques, et un groupe ignoré se rétablit.
- Elle regarde les nouvelles photos toutes les heures, ou tout de suite avec
  « Analyser maintenant ».

- **[Frigate](https://frigate.video) suit**, si tu le relies (ci-dessous).

- **Deux fiches pour la même personne** (« Lea » et « Léa », ou des visages
  très proches) sont signalées, avec un lien pour les réunir dans Immich. Elle
  ne le fait jamais elle-même.

Nomme aussi les proches qui se ressemblent (cousins, parents) : un sosie resté
sans nom est la seule confusion qu'elle ne peut pas deviner.

## Installation

Ajoute le service de [`compose.yaml`](compose.yaml) au compose d'Immich, crée
son dossier **avant** le premier démarrage, puis lance-le :

```bash
mkdir -p bobine && sudo chown 1000:1000 bobine
docker compose up -d bobine
```

Ouvre `http://<serveur>:8103` et connecte-toi avec ton compte Immich.

> **Réseau local ou VPN uniquement.** Bobine a accès à la base d'Immich :
> ne l'expose pas sur Internet.

| Variable | Défaut | |
|---|---|---|
| `IMMICH_URL` | `http://immich-server:2283` | adresse d'Immich, vue du conteneur |
| `DB_HOST`, `DB_PORT` | `database`, `5432` | base d'Immich |
| `DB_USERNAME`, `DB_PASSWORD`, `DB_DATABASE_NAME` | | les mêmes que dans le `.env` d'Immich |
| `BOBINE_PORT` | `8103` | port de la page |
| `IMMICH_PUBLIC_URL` | *(vide : pas de lien)* | adresse d'Immich dans ton navigateur, pour « Ouvrir dans Immich » |
| `NTFY_URL`, `NTFY_TOPIC` | *(vides : pas de notification)* | serveur et sujet [ntfy](https://ntfy.sh) |
| `NTFY_TOKEN` | | jeton d'accès, si le sujet est protégé |

Avec ntfy, une notification part quand au moins 5 nouveaux visages de caméra
attendent un nom (au plus une par jour), et quand Immich ou Frigate reste
bloqué plus d'un quart d'heure, puis quand c'est rétabli. Elle ne contient ni
prénom, ni photo, ni détail.

## Relier Frigate, dans les deux sens

Immich et Frigate ont chacun leur reconnaissance de visages. Avec
`FRIGATE_URL`, l'onglet **Caméras** apparaît ; « Relier à Frigate » démarre le
lien, pour un seul compte Immich.

- **D'Immich vers Frigate.** Quatre photos par personne nommée, choisies
  grandes, récentes et variées. Un visage corrigé dans Immich est déplacé ou
  retiré dans Frigate, un nom changé y change aussi. Peu de photos, exprès :
  Frigate reconnaît moins bien avec beaucoup d'images semblables.
- **De Frigate vers Immich.** Une de ces photos déplacée vers une autre
  personne dans Frigate l'est aussi dans Immich, et un nom changé là-bas
  change ici.
- **Visages des caméras.** « Est-ce Léa ? », deviné d'après tes photos Immich :
  la réponse entraîne Frigate. La caméra et l'heure sont affichées. Bobine demande toujours, elle n'apprend rien
  seule à Frigate. Ces images n'entrent pas dans ta photothèque.
- **Photos déjà dans Frigate** qui ressemblent à quelqu'un d'autre : elle
  demande avant d'y toucher.
- **Personnes à écarter** : une connaissance de passage peut rester hors de
  Frigate. Bobine y retire alors les photos qu'elle a envoyées, et seulement
  elles : tes images de caméra et tes propres photos restent.
- Une personne supprimée dans Frigate n'y est pas remise, sauf avec
  « Remettre ».

Il faut Frigate 0.18 avec `face_recognition` activé, sur le même réseau Docker
que Bobine et que le service `immich-machine-learning`. Le port 5000 de Frigate
n'a pas de mot de passe : laisse-le dans Docker, sans le publier.

| Variable | Défaut | |
|---|---|---|
| `FRIGATE_URL` | *(vide : pas de lien)* | port interne de Frigate, `http://frigate:5000` |
| `IMMICH_ML_URL` | `http://immich-machine-learning:3003` | service de visages d'Immich |

## Ce qu'elle touche

- **Base d'Immich : lecture seule** (les empreintes des visages, que l'API ne
  donne pas).
- **Modifications par l'API**, avec une clé créée à la première connexion et
  limitée aux personnes, aux visages et à l'affichage des photos : ni
  suppression ni téléchargement. Supprimer la clé « Bobine (visages) » dans
  Immich coupe tout.
- **Frigate**, si tu le relies : sa bibliothèque de visages, et le nom de la
  caméra de chaque passage à nommer (lu, jamais modifié). Rien d'autre.
- **`/config`** : les réponses et la clé de chaque compte. Le mot de passe
  n'est pas gardé. Se déconnecter ne ferme que la page : Bobine continue de
  ranger les photos de ce compte.

Écrite d'après Immich 3.4 et Frigate 0.18. Elle lit sa base directement : une mise à jour
d'Immich qui en change la forme peut demander une mise à jour de Bobine, qui
l'affiche alors.
