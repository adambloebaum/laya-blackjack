# Design and scope

The simulator owns privileged state. Its observation method emits the exposed table and aggregate public card memory. Both Laya and the reference consume that same observation. A separate replay export includes the initial seed and actions for reproducibility.

```mermaid
flowchart LR
    G[Finite-shoe game] --> O[Public observation]
    O --> M[Laya typed predictions]
    O --> R[Conditional Monte Carlo]
    M --> D[Dashboard]
    R --> D
    D --> A[Legal action]
    A --> G
    R --> T[Teacher targets]
    O --> T
    T --> S[Separate game-seed splits]
    S --> F[Fine-tune and calibrate]
    F --> E[Held-out evaluation]
    E --> C[Complete local checkpoint]
    C --> M
```

The research objective is expected net return per initial bet. Maximizing the chance of winning is a different objective, especially for doubles, splits, and surrender. Policy output probabilities describe a preference over legal actions; outcome distributions are shown separately.

The first release supports one focal player and up to six tablemates. Every seat is tracked and all cards are consumed from the same finite shoe. Tablemate behavior is a nuisance variable in data generation. There is no table coordination, privileged-state agent, bet sizing, or insurance.

Reference evaluation has two tiers. The interactive dashboard uses conditional hidden-world Monte Carlo rollouts: it compares legal first actions under the public posterior and follows basic strategy thereafter. Changing the rollout budget trades speed for Monte Carlo precision; it does not remove continuation-policy bias. For stronger training targets and final evaluation (`blackjack/exact_reference.py`), a hybrid reference solves supported single-player, unsplit states exactly via finite-shoe public-belief Bellman recursion (up to a 50,000-node limit) and falls back explicitly to conditional Monte Carlo elsewhere. Extending exact recursion to split hands and multiplayer continuations remains open work.

Training distills three targets: reference action, next-hit bust probability, and dealer finish probabilities. Soft cross-entropy is used where a distribution target exists. This version does not implement upstream RLCD or online self-play reward updates. A deterministic, auditable baseline comes first; reinforcement learning should only be added with held-out return and calibration comparisons.

The web app is intentionally one Python service with static assets. GPU dependencies are optional. It remains useful when the model is unloaded and visibly indicates missing inference. Version checks reject duplicate or stale actions. Synchronous FastAPI handlers keep blocking computation outside the event loop.

Training and the dashboard run locally. GitHub hosts the source and documentation; Hugging Face hosts the versioned checkpoint and reproducibility evidence. Downloads use a pinned commit, a pinned manifest digest, and per-file verification before atomic local installation. Publishing model files does not deploy hosted inference or expose the local API.
