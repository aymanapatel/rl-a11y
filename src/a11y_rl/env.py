import enum
import json
import numbers
import os
import random
import string
import time
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

import numpy as np
from gymnasium import spaces
from gymnasium.core import Env
from playwright.sync_api import BrowserContext, Page, sync_playwright


@enum.unique
class A11yAction(enum.IntEnum):
    """Discrete actions the agent can issue against the page."""

    TAB = 0
    SHIFT_TAB = 1
    ARROW_DOWN = 2
    ARROW_UP = 3
    ACTIVATE = 4  # Enter
    SPACE = 5
    TYPE_TEXT = 6
    READ_CURRENT = 7
    READ_NEXT_HEADING = 8
    READ_NEXT_LANDMARK = 9
    FOLLOW_LINK = 10
    GO_BACK = 11
    RELOAD = 12


@dataclass
class AxeViolation:
    """Lightweight representation of an axe-core violation."""

    rule_id: str
    target: Tuple[str, ...]
    impact: Optional[str] = None

    def signature(self) -> str:
        return f"{self.rule_id}:{'|'.join(self.target)}"


@dataclass
class StepResult:
    """Bookkeeping for what happened at the last environment step."""

    success: bool
    message: str
    violations: List[AxeViolation] = field(default_factory=list)
    newly_found: int = 0


class PlaywrightController:
    """Helper that encapsulates browser lifecycle and accessibility helpers."""

    def __init__(
        self,
        base_url: str,
        axe_script_path: Optional[str] = None,
        headless: bool = True,
        bypass_csp: bool = True,
    ) -> None:
        self.base_url = base_url
        self.axe_script_path = axe_script_path
        self.headless = headless
        self.bypass_csp = bypass_csp
        self._play = None
        self._browser = None
        self._context: Optional[BrowserContext] = None
        self._page: Optional[Page] = None
        self._axe_source: Optional[str] = None

    @property
    def page(self) -> Page:
        if self._page is None:
            raise RuntimeError("Playwright page not initialized")
        return self._page

    def __enter__(self) -> "PlaywrightController":
        self._play = sync_playwright().start()
        self._browser = self._play.chromium.launch(headless=self.headless)
        self._context = self._browser.new_context(bypass_csp=self.bypass_csp)
        self._page = self._context.new_page()
        if self.axe_script_path:
            with open(self.axe_script_path, "r", encoding="utf-8") as handle:
                self._axe_source = handle.read()
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        if self._context:
            self._context.close()
        if self._browser:
            self._browser.close()
        if self._play:
            self._play.stop()

    def reset(self, path: str = "/") -> None:
        target_url = self.base_url.rstrip("/") + "/" + path.lstrip("/")
        self.page.goto(target_url, wait_until="networkidle")
        self._inject_axe()

    def _inject_axe(self) -> None:
        if not self._axe_source:
            return
        self.page.add_script_tag(content=self._axe_source)

    def run_axe(self) -> List[AxeViolation]:
        if not self._axe_source:
            return []
        payload = self.page.evaluate(
            """
            async () => {
                const result = await axe.run();
                return result.violations;
            }
            """
        )
        violations: List[AxeViolation] = []
        for item in payload:
            nodes = tuple(" ".join(node.get("target", [])) for node in item.get("nodes", []))
            if not nodes:
                nodes = ("document",)
            violations.append(
                AxeViolation(
                    rule_id=item.get("id", "unknown"),
                    target=nodes,
                    impact=item.get("impact"),
                )
            )
        return violations

    def dom_snapshot(self) -> str:
        return self.page.content()

    def accessibility_snapshot(self) -> Dict:
        return self.page.accessibility.snapshot(root=None, interesting_only=False)

    def focus_metadata(self) -> Dict:
        return self.page.evaluate(
            """
            () => {
                const el = document.activeElement;
                if (!el) {
                    return null;
                }
                const rect = el.getBoundingClientRect();
                return {
                    tag: el.tagName,
                    id: el.id || null,
                    role: el.getAttribute('role'),
                    name: el.getAttribute('aria-label') || el.textContent || '',
                    bounding_box: [rect.x, rect.y, rect.width, rect.height],
                    tabindex: el.getAttribute('tabindex'),
                    focus_visible: window.getComputedStyle(el).outlineStyle !== 'none',
                };
            }
            """
        )

    def perform_action(self, action: A11yAction, text_token: Optional[str] = None) -> StepResult:
        page = self.page
        success = True
        message = "ok"
        try:
            if action == A11yAction.TAB:
                page.keyboard.press("Tab")
            elif action == A11yAction.SHIFT_TAB:
                page.keyboard.down("Shift")
                page.keyboard.press("Tab")
                page.keyboard.up("Shift")
            elif action == A11yAction.ARROW_DOWN:
                page.keyboard.press("ArrowDown")
            elif action == A11yAction.ARROW_UP:
                page.keyboard.press("ArrowUp")
            elif action == A11yAction.ACTIVATE:
                page.keyboard.press("Enter")
            elif action == A11yAction.SPACE:
                page.keyboard.press("Space")
            elif action == A11yAction.TYPE_TEXT:
                if not text_token:
                    raise ValueError("TYPE_TEXT requires a text token")
                page.keyboard.type(text_token, delay=30)
            elif action == A11yAction.READ_CURRENT:
                message = page.evaluate(
                    """
                    () => {
                        const el = document.activeElement;
                        if (!el) return 'no focus';
                        return el.innerText || el.getAttribute('aria-label') || el.outerHTML;
                    }
                    """
                )
            elif action == A11yAction.READ_NEXT_HEADING:
                message = page.evaluate(
                    """
                    () => {
                        const headings = Array.from(document.querySelectorAll('h1, h2, h3, h4, h5, h6'));
                        const active = document.activeElement;
                        const idx = headings.findIndex((h) => h === active);
                        const next = idx >= 0 ? headings[idx + 1] : headings[0];
                        if (!next) return 'no heading';
                        next.focus();
                        return next.innerText;
                    }
                    """
                )
            elif action == A11yAction.READ_NEXT_LANDMARK:
                message = page.evaluate(
                    """
                    () => {
                        const selector = '[role=\"banner\"], [role=\"navigation\"], [role=\"main\"], [role=\"contentinfo\"], header, nav, main, footer';
                        const landmarks = Array.from(document.querySelectorAll(selector));
                        const active = document.activeElement;
                        const idx = landmarks.findIndex((h) => h === active);
                        const next = idx >= 0 ? landmarks[idx + 1] : landmarks[0];
                        if (!next) return 'no landmark';
                        next.setAttribute('tabindex', next.getAttribute('tabindex') || '-1');
                        next.focus();
                        return next.getAttribute('role') || next.tagName;
                    }
                    """
                )
            elif action == A11yAction.FOLLOW_LINK:
                page.keyboard.press("Enter")
                page.wait_for_load_state("networkidle")
            elif action == A11yAction.GO_BACK:
                page.go_back(wait_until="networkidle")
            elif action == A11yAction.RELOAD:
                page.reload(wait_until="networkidle")
            else:
                success = False
                message = "unknown action"
        except Exception as exc:  # noqa: BLE001
            success = False
            message = str(exc)
        return StepResult(success=success, message=message)


class A11yWebEnv(Env):
    """RLlib-compatible environment that exposes accessible web navigation."""

    metadata = {"render_modes": ["human"], "render_fps": 1}

    def __init__(self, config: Optional[Dict] = None) -> None:
        self.config = config or {}
        self.max_steps = self.config.get("max_steps", 60)
        self.reward_invalid = self.config.get("reward_invalid", -0.1)
        self.reward_violation = self.config.get("reward_violation", 1.0)
        self.reward_completion = self.config.get("reward_completion", 0.5)
        self.reward_missed_violation = self.config.get("reward_missed_violation", -0.5)
        self.text_tokens = self.config.get("text_tokens", ["search", "tax", "help"])
        self.start_paths = self.config.get("start_paths", ["/"])
        self.expected_violation_ids = set(self.config.get("expected_violation_ids", []))
        self.controller: Optional[PlaywrightController] = None
        self.current_step = 0
        self._seen_signatures: set[str] = set()
        self._last_observation: Optional[Dict] = None

        vector_len = self.config.get("token_vector_length", 512)
        self.observation_space = spaces.Dict(
            {
                "dom_tokens": spaces.Box(low=-1.0, high=1.0, shape=(vector_len,), dtype=np.float32),
                "a11y_tokens": spaces.Box(low=-1.0, high=1.0, shape=(vector_len,), dtype=np.float32),
                "focus_features": spaces.Box(low=-1.0, high=1.0, shape=(16,), dtype=np.float32),
                "prev_action": spaces.Discrete(len(A11yAction)),
                "recent_reward": spaces.Box(low=-5.0, high=5.0, shape=(1,), dtype=np.float32),
            }
        )

        self.action_space = spaces.Discrete(len(A11yAction))

    def _ensure_controller(self) -> PlaywrightController:
        if self.controller is None:
            axe_path = self.config.get("axe_script_path")
            base_url = self.config.get("base_url", "https://www.gov.uk")
            self.controller = PlaywrightController(
                base_url=base_url,
                axe_script_path=axe_path,
                headless=self.config.get("headless", True),
                bypass_csp=self.config.get("bypass_csp", True),
            )
            self.controller.__enter__()
        return self.controller

    def reset(self, *, seed: Optional[int] = None, options: Optional[Dict] = None):
        super().reset(seed=seed)
        self.current_step = 0
        self._seen_signatures.clear()
        if seed is not None:
            random.seed(seed)
        controller = self._ensure_controller()
        target = random.choice(self.start_paths)
        controller.reset(target)
        observation = self._collect_observation(prev_action=A11yAction.TAB, recent_reward=0.0)
        self._last_observation = observation
        return observation, {}

    def step(self, action: int):
        if not isinstance(action, numbers.Integral):
            raise ValueError("action must be int compatible")
        controller = self._ensure_controller()
        a11y_action = A11yAction(action)
        text_token = None
        if a11y_action == A11yAction.TYPE_TEXT:
            text_token = random.choice(self.text_tokens)
        result = controller.perform_action(a11y_action, text_token=text_token)
        violations = controller.run_axe()
        result.violations = violations
        reward = self._compute_reward(a11y_action, result)
        self.current_step += 1
        terminated = self._check_termination(violations)
        truncated = self.current_step >= self.max_steps
        observation = self._collect_observation(prev_action=a11y_action, recent_reward=reward)
        self._last_observation = observation
        info = {
            "step_result": {
                "success": result.success,
                "message": result.message,
                "new_violations": result.newly_found,
            },
            "violations": [v.__dict__ for v in violations],
        }
        return observation, reward, terminated, truncated, info

    def _collect_observation(
        self, prev_action: A11yAction, recent_reward: float
    ) -> Dict[str, np.ndarray]:
        controller = self._ensure_controller()
        dom_text = controller.dom_snapshot()
        a11y_snapshot = controller.accessibility_snapshot()
        focus_meta = controller.focus_metadata() or {}

        dom_tokens = self._string_to_vector(dom_text, self.observation_space["dom_tokens"].shape[0])
        a11y_tokens = self._string_to_vector(
            json.dumps(a11y_snapshot)[:4096], self.observation_space["a11y_tokens"].shape[0]
        )
        focus_features = self._focus_to_vector(focus_meta)
        observation = {
            "dom_tokens": dom_tokens,
            "a11y_tokens": a11y_tokens,
            "focus_features": focus_features,
            "prev_action": np.array([int(prev_action)], dtype=np.int64),
            "recent_reward": np.array([recent_reward], dtype=np.float32),
        }
        return observation

    def _focus_to_vector(self, focus_meta: Dict) -> np.ndarray:
        vec = np.zeros(self.observation_space["focus_features"].shape[0], dtype=np.float32)
        if not focus_meta:
            return vec
        vec[0] = self._hash_string(focus_meta.get("tag", ""), scale=0.5)
        vec[1] = self._hash_string(focus_meta.get("role") or "", scale=0.5)
        vec[2] = 1.0 if focus_meta.get("focus_visible") else -1.0
        bbox = focus_meta.get("bounding_box") or [0, 0, 0, 0]
        for i, value in enumerate(bbox[:4]):
            vec[3 + i] = np.tanh(float(value) / 500.0)
        return vec

    def _string_to_vector(self, payload: str, length: int) -> np.ndarray:
        vec = np.zeros(length, dtype=np.float32)
        payload = payload or ""
        for idx, ch in enumerate(payload[: length * 2]):
            slot = idx % length
            vec[slot] += (ord(ch) % 32) / 32.0
        vec = np.tanh(vec)
        return vec

    def _hash_string(self, value: str, scale: float = 1.0) -> float:
        if not value:
            return 0.0
        hashed = sum(ord(c) for c in value) % 997
        return np.tanh(hashed / 100.0) * scale

    def _compute_reward(self, action: A11yAction, result: StepResult) -> float:
        reward = 0.0
        if not result.success:
            reward += self.reward_invalid
        else:
            reward += 0.01  # tiny shaping for valid action
        new_signatures = 0
        for violation in result.violations:
            sig = violation.signature()
            if sig not in self._seen_signatures:
                self._seen_signatures.add(sig)
                new_signatures += 1
        if new_signatures:
            reward += self.reward_violation * new_signatures
        result.newly_found = new_signatures
        missing_expected = self.expected_violation_ids - {
            v.rule_id for v in result.violations
        }
        if self.current_step > self.max_steps // 2 and missing_expected:
            reward += self.reward_missed_violation
        if action in {A11yAction.FOLLOW_LINK, A11yAction.GO_BACK} and result.success:
            reward += self.reward_completion
        return reward

    def _check_termination(self, violations: List[AxeViolation]) -> bool:
        if self.expected_violation_ids:
            found = {v.rule_id for v in violations}
            if self.expected_violation_ids.issubset(found):
                return True
        return False

    def close(self) -> None:
        if self.controller:
            self.controller.__exit__(None, None, None)
            self.controller = None
