# NewChessMaster

Auteur : **Elie Renneson**

Projet C++20 + SFML (Apple Silicon / macOS) pour avoir une base d’échecs locale, contre IA, en réseau et avec un socle d’entraînement IA.

## Objectifs atteints

- Compilable avec une `makefile` compatible Apple M1.
- Architecture claire avec couches séparées:
  - `chess` : état de plateau + règles + moteur de parties.
  - `ai` : interfaces IA + modèles (Random/Material/QLearning/Hybrid/BoardCompute).
  - `training` : reward shaping dense + replay prioritaire + curriculum + ligue.
  - `network` : abstraction socket + implémentation TCP.
  - `core` : utilitaires bas niveau (thread pool).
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
  - `RandomAgent`, `MaterialAgent`, `QLearningAgent`, `HybridExplorationAgent`, `BoardComputeAgent`
  - `RingBuffer<T>` + `Sample` pour traces d’expérience
  - validation anti-triche de transition de plateau: `validateBoardTransition(before, after, side)`
  - export JSON des modèles (`models/qtable_*.json`) et sorties d’épisodes
  - merge de reseaux board-compute: `mergeBoardComputeNetworksCsv(...)` + `mergeBoardComputeNetworksWeightedCsv(...)`

- `include/ai_factory.hpp` / `src/ai_factory.cpp`
  - `AgentKind` (enum central)
  - factory d’agents (`createAgent`)
  - introspection (`agentKindLabel`, `readableEpsilon`)

- `include/training_system.hpp` / `src/training_system.cpp`
  - `DenseRewardModel` (material, mobilité, centre, répétition, terminal, pions)
  - `PrioritizedReplayBuffer`
  - `ThreePhaseCurriculum`
  - `LeagueTrainer` + rapports de génération + ELO + champion auto

- `include/thread_pool.hpp`
  - pool de threads pour lancer des matchs de ligue en parallèle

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
  - `V` : change le type d’IA noire (Random/Material/QLearning/Hybrid/BoardCompute).
- **Mode entraînement**:  
  - Nouveau panneau de boutons (colonne droite): run/pause, reset match, animation on/off, turbo on/off, delay +/-,
    burst +/- (nombre de demi-coups calculés par frame), switch IA blanc/noir, batch, merge, league, reset stats,
    et toggle audace `BoardCompute`.
  - `Entrée`/`Espace`: run/pause.
  - `A`: animation on/off.
  - `U`: turbo on/off (entraînement sans attente).
  - `G`: active/désactive l’exploration agressive `BoardCompute`.
  - `←`/`→`: delay +/-.
  - `↑`/`↓`: burst +/-.
  - `R`: reset session de training.
  - `T`: lance un batch d’entraînement écrit en JSON (`training_batch_*`).
  - `W` / `B`: change l’IA blanche/noire d’entraînement.
  - `M`: fusion pondérée des réseaux `BoardCompute`.
  - `L`: lance une génération de ligue (self-play + ELO + replay prioritaire).
  - Les parties sont coupées automatiquement à une limite de demi-coups pour éviter les boucles infinies.
  - Valeurs par défaut: `1000` demi-coups max, `50ms` entre coups, burst turbo `128`.
- **Mode réseau**: hôte = blanc, join = noir. Les coups sont échangés en texte `e2e4`.

## Format de tracés IA

- `training/training_batch_<id>.json` : transitions (`state_before`, `move`, `state_after`, `reward`).
- `models/qtable_white.json`, `models/qtable_black.json` : tables Q persistées.
- Sauvegarde automatique périodique des modèles pendant l’entraînement live.
- `training/episodes.jsonl` : une ligne JSON par partie (meme les parties ridicules), avec:
  - `game_id`, `ply_count`, `result`
  - `white_pawns`, `black_pawns`
  - `white_score`, `black_score`
  - `final_state`
- `training/transitions.jsonl` : toutes les transitions de toutes les parties, taguées par `game_id`.
- `models/board_compute_snapshots.csv` : snapshot de reseau a chaque coup legal.
- `models/board_compute_merged_weighted.model` : reseau fusionne pondéré par performance.
- `models/board_compute_white.model` / `models/board_compute_black.model` : modeles board-compute persistés et rechargés automatiquement.
- `training/league_episodes.jsonl` / `training/league_transitions.jsonl` : traces complètes de ligue.
- `training/league_generation_<id>.json` : métriques strictes de génération (ELO, winrate, score, legal rate).
- `training/league_replay_top_<id>.jsonl` : transitions difficiles prioritaires.

### Scoring d'entrainement

Le reward est dense:

- terminal: `+1` victoire, `0` nulle, `-1` defaite
- bonus pions survivants
- delta matériel
- delta mobilité
- contrôle du centre
- pénalité de répétition/no-progress

Ce score est utilisé pour la ligue et les transitions prioritaires, ce qui accélère l’évolution des modèles.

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
