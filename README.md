# NewChessMaster

Auteur : **Elie Renneson**

Projet C++20 + SFML (Apple Silicon / macOS) pour avoir une base d’échecs locale, contre IA, en réseau et avec un socle d’entraînement IA.

## Objectifs atteints

- Compilable avec une `makefile` compatible Apple M1.
- Architecture claire avec couches séparées:
  - `chess` : état de plateau + règles + moteur de parties.
  - `ai` : interface IA + IA de base + Q-learning minimal.
  - `network` : abstraction socket + implémentation TCP.
  - `main` : interface SFML + contrôleur de mode.
- Commentaires de classe et de fonction (documentation par blocs) pour rendre la logique auditable.

## Organisation des fichiers

- `include/chess.hpp` / `src/chess.cpp`
  - `Vec2`, `Piece`, `Move`
  - Entités / héritage: `IEntity`, `IPiece`, `PieceBase<T>` et pièces concrètes
  - `Board`: génération de coups, application, sérialisation `toStateKey`, parse/format algebraique
  - `Game`: tour/jouabilité/check/checkmate/stalemate, legalité

- `include/ai_system.hpp` / `src/ai_system.cpp`
  - `IAIPlayer`: contrat commun
  - `RandomAgent`, `MaterialAgent`, `QLearningAgent`
  - `RingBuffer<T>` + `Sample` pour traces d’expérience
  - export JSON des modèles (`qtable_*.json`) et sorties d’épisodes

- `include/network_match.hpp` / `src/network_match.cpp`
  - `INetworkSession`: contrat transport
  - `TcpSession`: sockets non bloquantes
  - `createDefaultSession()` pour instancier la stratégie réseau

- `src/main.cpp`
  - Menu SFML
  - Mode 2 joueurs local
  - Mode local vs IA
  - Mode réseau hôte/rejoindre
  - Mode entraînement IA vs IA (batchs + sorties JSON)

## Build et exécution (Apple Silicon)

```bash
brew install sfml pkg-config
make          # build debug (debug)
make release  # build release
make run      # lance l'application
```

Le Makefile détecte SFML via `pkg-config`; si indisponible il retombe sur l’installation Homebrew typique.

## Lancement des modes

Le jeu démarre avec un menu en écran principal.

- **Mode local**: clics classiques alternance blanc/noir.
- **Mode vs IA**: le blanc humain joue, l’IA noire.
- **Mode entraînement**:  
  - `Entrée` ou `Espace` : démarre/arrête la boucle IA vs IA en temps réel.  
  - `←` / `→` : ajuste la vitesse entre deux coups.  
  - `R` : relance une nouvelle partie.  
  - `T` : lance un batch d’entraînement écrit en JSON (`training_batch_*`).
- **Mode réseau**: hôte = blanc, join = noir. Les coups sont échangés en texte `e2e4`.

## Format de tracés IA

- `training_batch_<id>.json` : transitions (`state_before`, `move`, `state_after`, `reward`).
- `qtable_white.json`, `qtable_black.json` : tables Q persistées.

## Notes techniques

- Le socle réseau est volontairement minimal et robuste pour démarrer:
  - pas d’authentification
  - pas de chiffrement
  - pas de reprise de connexion
  - pas de messages de version/CRC
- La logique échiquière est volontairement **clean + extensible**; elle est suffisante pour prototyper IA et réseau.

## Idées d’évolution conseillées

- Ajouter castling, en-passant, promotion choisie.
- Ajouter moteur alpha-beta autour de `Game`.
- Persister les modèles IA avec `nlohmann/json` proprement.
- Introduire un vrai `Protocol` réseau (identification + checksums).

## Rappel

Pour la suite de l’IA (apprentissage), le point important est la qualité de la récompense: pour l’instant, reward est simple terminal (`win/draw/loss`) avec bootstrap.
