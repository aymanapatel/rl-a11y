# Accessible RL Agent

Prototype that trains a PPO agent (RLlib) to navigate government service sites (default: https://www.gov.uk) through keyboard-only actions, leverage Playwright's accessibility tree, and reward discovery of WCAG failures via axe-core.

## Prerequisites

1. Python 3.10+
2. Node/npm (to download `axe.min.js`)
3. Install Python deps:
   ```bash
   python -m venv .venv && source .venv/bin/activate
   pip install -r requirements.txt
   playwright install chromium
   ```
4. Download axe-core bundle:
   ```bash
   npm install axe-core
   cp node_modules/axe-core/axe.min.js assets/axe.min.js
   ```

## Repo layout

- `Learning.md` – background notes on observation/action design and reward shaping.
- `src/a11y_rl/env.py` – RLlib/Gymnasium environment that wraps Playwright, exposes discrete actions, and computes rewards from axe-core violations.
- `train.py` – CLI that registers the environment and launches PPO training with Ray Tune.

## Training

```bash
PYTHONPATH=src python train.py \
  --axe-script assets/axe.min.js \
  --start-paths /,apply-national-insurance-number \
  --expected-violations color-contrast,aria-label \
  --num-workers 2 \
  --stop-iters 20
```

The script logs progress to `results/` and prints the best checkpoint. Each rollout collects DOM + accessibility snapshots, so runs can be slow—start with low `stop_iters` and short `start_paths`.

## Extending

- Expand `A11yAction` with richer screen-reader behaviors (headings/landmarks already stubbed).
- Improve `_string_to_vector` with learned tokenizers (SentencePiece/BPE) for DOM/a11y text.
- Seed curricula by populating `expected_violation_ids` and `start_paths` with curated gov.uk tasks.
