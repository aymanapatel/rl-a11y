

# Accessible RL Agent

Goal: train a PPO agent (RLlib) to drive a headless Playwright browser, detect WCAG issues (axe-core), and complete web flows accessibly (starting with https://www.gov.uk).


## Environment design

### Observation space

- Serialized DOM subtree around focus (tag, attributes, computed styles) truncated to N nodes
- Accessibility tree snapshot: role, name, description, focusable flag, `aria-*`, `tabindex`
- Focus metadata: CSS selector/id of current element, bounding box, keyboard focus indicator flag
- Action result summary from previous step (success, failure, violation ids found)
- Page-level context: URL tokens, history depth, outstanding tasks (form not submitted, nav menu closed)

Represent observation as concatenated embeddings: tokenized DOM/accessibility strings via SentencePiece + numeric feature vector. Normalize before feeding into PPO policy network.

### Action space

1. Keyboard navigation: `tab`, `shift+tab`, `arrow keys`, `enter`, `space`
2. Screen reader commands: announce current element, next/previous landmark, next heading, next form field
3. Element activation: `click` focused element, `type` into focused input (with tokenized text actions)
4. Page navigation: follow focused link, go back, reload, open URL from curated list

Action masking: forbid actions that make no sense given observation (e.g., `type` when focus not in input) to reduce -0.1 penalties.

### Reward function

- +1.0 whenever axe-core surfaces a new WCAG violation (per unique node + rule)
- +0.5 for reaching defined accessible completion states (e.g., successfully submitting a form using only keyboard)
- -0.1 for invalid / ignored actions (Playwright throws, or screen reader command fails)
- -0.5 when an obvious violation (pre-labeled issues) exists in view but agent leaves area without triggering axe-core
- Small shaping bonuses for maintaining logical focus order, discovering labeled form controls, or reading ARIA descriptions

Episodes terminate on: completing flow, exceeding max steps, browser crash, or repeated violations of same rule beyond cap.


## Tooling stack

1. Playwright: launch Chromium with accessibility tree and tracing enabled. Provides deterministic keyboard/screen reader simulation using accessibility snapshot API.
2. Axe-core: injected once per page load; triggered after each agent action to capture `violations`, `passes`, `incomplete`.
3. RLlib PPO: handles rollouts, experience collection, curriculum schedule, and distributed training.


## Implementation plan

1. **Playwright environment wrapper**
   - Reset: navigate to page seed, inject axe-core, set random viewport/task variant.
   - Step: execute chosen action, capture DOM/accessibility snapshot, run axe, compute reward, return observation.
   - Render: optional logging/trace for debugging, stored as HTML + accessibility tree JSON.

2. **Curriculum**
   - Phase 1: simple static gov.uk pages with 1–2 deliberate WCAG issues.
   - Phase 2: multi-step flows (search -> service -> form) introducing dynamic content, ARIA widgets.
   - Phase 3: random accessible tasks from curated site list; gradually relax action masking.

3. **Training loop**

```python
import ray
from ray import tune
from rllib.env.playwright_env import A11yWebEnv

ray.init()
tune.run(
    "PPO",
    config={
        "env": A11yWebEnv,
        "num_workers": 4,
        "lr": 3e-4,
        "framework": "torch",
        "model": {"fcnet_hiddens": [512, 256]},
        "batch_mode": "truncate_episodes",
        "lambda": 0.95,
        "clip_param": 0.2,
        "vf_loss_coeff": 1.0,
        "entropy_coeff": 0.01,
    },
)
```

4. **Evaluation metrics**
   - Precision/recall on finding seeded WCAG violations
   - Average reward per episode vs. baseline scripted tester
   - Completion rate of accessible flows without mouse actions

5. **Logging**
   - Store traces (`.zip`) from Playwright for episodes with high rewards/penalties
   - Persist violation IDs and DOM selectors for analysis
   - Export RLlib metrics (episode reward, length, violation counts) to TensorBoard


## Example: gov.uk navigation test

1. Reset to https://www.gov.uk/ (seed variant with intentionally removed `aria-label` on search button)
2. Agent tabs to search field, types query, submits via Enter
3. On results page, agent uses heading navigation and screen reader commands to find service link
4. Axe-core runs after each action; reward delivered when the unlabeled button violation detected
5. Episode ends when agent successfully reaches service page and announces confirmation heading

Future extensions: multi-browser (WebKit/Firefox), speech synthesis for screen reader output, LLM-guided curriculum generation.



