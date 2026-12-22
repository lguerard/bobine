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
- **Elle apprend.** Après 20 « Oui », elle range seule les groupes plus
  ressemblants que ceux déjà confirmés ; la limite avance avec les réponses.
  Un « Non » la retient pour la personne concernée, des confusions chez
  plusieurs personnes l'arrêtent pour tout le monde. Un interrupteur coupe
  le rangement automatique. Les visages mal rangés ont leur propre compteur.
- **Jamais seule** quand deux personnes nommées sont trop proches (frères,
  sœurs), quand les deux visages sont sur une même photo, et une fois sur 15
  par contrôle.
- **Tout s'annule** depuis la page : « Erreur » remet les visages où ils
  étaient et compte comme un « Non ».
- Elle regarde les nouvelles photos toutes les heures.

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

## Ce qu'elle touche

- **Base d'Immich : lecture seule** (les empreintes des visages, que l'API ne
  donne pas).
- **Modifications par l'API**, avec une clé créée à la première connexion et
  limitée aux personnes, aux visages et à l'affichage des photos : ni
  suppression ni téléchargement. Supprimer la clé « Bobine (visages) » dans
  Immich coupe tout.
- **`/config`** : les réponses et la clé de chaque compte. Le mot de passe
  n'est pas gardé.

Écrite d'après Immich 3.4. Elle lit sa base directement : une mise à jour
d'Immich qui en change la forme peut demander une mise à jour de Bobine, qui
l'affiche alors.
