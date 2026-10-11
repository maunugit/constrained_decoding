"""Score the final 7B model's probability for every candidate action at the
prompts the agents actually saw, and at their matched counterparts in the other
action rendering.

For each prompt, every candidate action string ``a`` is scored as a complete
assistant reply: log P(tokens(a)) + log P(end-of-generation | a), using the
same GGUF file, chat template and context size as the final run. No sampling
happens here, and no episodes are rerun.

Two prompt sets are scored:

* ``representation``: every distinct prompt in the 7B unconstrained logs of the
  four matched families (both renderings), plus its counterpart in the other
  rendering. The counterpart is the same state, observation and history, with
  only the action strings rewritten. Candidates are the valid actions.
* ``history_swap``: for each matched pair with a non-empty history, the two
  mixed prompts (list in one spelling, history in the other), separating the
  effect of the valid-action list from that of the history.
* ``hard_planning``: every distinct 7B prompt (all three conditions) in which
  ``unlock_cellar`` was valid. Candidates are the whole canonical action
  space. Per-token distributions are also stored so that the analysis can
  reconstruct Outlines-style token-level masking.

Usage:
    uv run python -m representation_analysis.score_action_probs --model-path <gguf>
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
from pathlib import Path

import numpy as np
from llama_cpp import Llama, llama_chat_format

from representation_analysis.common import (
    FAMILIES,
    MODEL_7B,
    OUTPUT_DIR,
    RENDERINGS,
    episodes,
    load_log,
    prompt_contexts,
    render_prompt,
    translate,
)


def log_softmax(x: np.ndarray) -> np.ndarray:
    x = x.astype(np.float64)
    m = x.max()
    return x - (m + np.log(np.exp(x - m).sum()))


class ActionScorer:
    """Whole-string action scoring with KV-cache reuse across prompts."""

    def __init__(self, model_path: str, n_ctx: int = 2048):
        self.llm = Llama(
            model_path=model_path,
            n_ctx=n_ctx,
            n_gpu_layers=-1,
            logits_all=True,
            verbose=False,
        )
        llm = self.llm
        # Mirror llama-cpp-python's own handler for the GGUF chat template,
        # which is what outlines.from_llamacpp (chat_mode=True) used.
        eos_id, bos_id = llm.token_eos(), llm.token_bos()
        self.formatter = llama_chat_format.Jinja2ChatFormatter(
            template=llm.metadata["tokenizer.chat_template"],
            eos_token=llm._model.token_get_text(eos_id) if eos_id != -1 else "",
            bos_token=llm._model.token_get_text(bos_id) if bos_id != -1 else "",
            stop_token_ids=[eos_id],
        )
        import llama_cpp as _lc

        self.eog_ids = sorted(
            t for t in range(llm.n_vocab()) if _lc.llama_vocab_is_eog(llm._model.vocab, t)
        )

    def prompt_tokens(self, user_text: str) -> list[int]:
        result = self.formatter(messages=[{"role": "user", "content": user_text}])
        return self.llm.tokenize(
            result.prompt.encode("utf-8"),
            add_bos=not result.added_special,
            special=True,
        )

    def action_tokens(self, action: str) -> list[int]:
        return self.llm.tokenize(action.encode("utf-8"), add_bos=False, special=False)

    def _load_prompt(self, tokens: list[int]) -> None:
        """Make the KV cache hold exactly ``tokens``, reusing a shared prefix."""
        llm = self.llm
        current = llm.input_ids[: llm.n_tokens]
        common = 0
        limit = min(len(current), len(tokens) - 1)  # always re-eval >= 1 token
        while common < limit and current[common] == tokens[common]:
            common += 1
        llm.n_tokens = common
        llm.eval(tokens[common:])

    def score(self, user_text: str, candidates: list[str], keep_token_logits: bool = False):
        llm = self.llm
        prompt = self.prompt_tokens(user_text)
        self._load_prompt(prompt)
        p = len(prompt)
        out = {}
        for action in candidates:
            toks = self.action_tokens(action)
            llm.n_tokens = p
            llm.eval(toks)
            # Row p-1 predicts the first action token; row p+i predicts token i+1.
            rows = [llm.scores[p - 1 + i] for i in range(len(toks) + 1)]
            lps = [log_softmax(r) for r in rows]
            tok_lp = [float(lps[i][t]) for i, t in enumerate(toks)]
            end_lp = float(np.logaddexp.reduce(lps[-1][self.eog_ids]))
            rec = {
                "tokens": [llm.detokenize([t]).decode("utf-8", "replace") for t in toks],
                "token_ids": toks,
                "token_logprobs": tok_lp,
                "end_logprob": end_lp,
                "logprob": sum(tok_lp) + end_lp,
            }
            if keep_token_logits:
                # Copy: llm.scores rows are overwritten by the next candidate.
                rec["_raw_rows"] = [np.array(r, dtype=np.float32, copy=True) for r in rows]
            out[action] = rec
        llm.n_tokens = p
        return out, p


def collect_representation_prompts() -> list[dict]:
    prompts: dict[tuple, dict] = {}
    for family in FAMILIES:
        for rendering in RENDERINGS:
            template = load_log("7b", f"{family}_{rendering}")["prompt_template"]
            other = "param" if rendering == "flat" else "flat"
            for ep in episodes("7b", f"{family}_{rendering}"):
                for step, history in prompt_contexts(ep):
                    variants = [
                        (rendering, step["valid_actions"], history, "logged"),
                        (
                            other,
                            [translate(family, rendering, other, a) for a in step["valid_actions"]],
                            [translate(family, rendering, other, a) for a in history],
                            "counterpart",
                        ),
                    ]
                    # The pair key is rendering-independent (flat spelling).
                    pair_key = (
                        family,
                        step["observation"],
                        tuple(translate(family, rendering, "flat", a) for a in step["valid_actions"]),
                        tuple(translate(family, rendering, "flat", a) for a in history),
                    )
                    for rend, valid, hist, origin in variants:
                        key = (pair_key, rend)
                        rec = prompts.setdefault(key, {
                            "set": "representation",
                            "family": family,
                            "rendering": rend,
                            "pair_key": json.dumps(pair_key),
                            "observation": step["observation"],
                            "valid_actions": list(valid),
                            "history": list(hist),
                            "prompt": render_prompt(template, step["observation"], valid, hist),
                            "candidates": list(valid),
                            "logged_count": 0,
                            "logged_choices": {},
                        })
                        if origin == "logged":
                            rec["logged_count"] += 1
                            c = step["raw_output"]
                            rec["logged_choices"][c] = rec["logged_choices"].get(c, 0) + 1
    return list(prompts.values())


def collect_history_swap_prompts(representation: list[dict]) -> list[dict]:
    """For every matched pair, the two mixed prompts: valid-action list in one
    spelling and history in the other. Together with the pure prompts this
    gives a 2x2 (list spelling x history spelling) decomposition."""
    out = []
    by_pair: dict[str, dict] = {}
    for rec in representation:
        by_pair.setdefault(rec["pair_key"], {})[rec["rendering"]] = rec
    for pair_key, both in by_pair.items():
        if len(both) != 2:
            continue
        flat, param = both["flat"], both["param"]
        template = load_log("7b", f"{flat['family']}_flat")["prompt_template"]
        if not flat["history"]:
            continue  # nothing to swap
        for list_from, hist_from in ((param, flat), (flat, param)):
            out.append({
                "set": "history_swap",
                "family": flat["family"],
                "rendering": f"list_{list_from['rendering']}__history_{hist_from['rendering']}",
                "pair_key": pair_key,
                "observation": flat["observation"],
                "valid_actions": list_from["valid_actions"],
                "history": hist_from["history"],
                "prompt": render_prompt(template, flat["observation"], list_from["valid_actions"], hist_from["history"]),
                "candidates": list_from["valid_actions"],
                "logged_count": 0,
                "logged_choices": {},
            })
    return out


def collect_hard_planning_prompts() -> list[dict]:
    log = load_log("7b", "hard_planning_flat")
    template, space = log["prompt_template"], log["action_space"]
    prompts: dict[tuple, dict] = {}
    for condition in ["unconstrained", "canonical_choice", "state_valid_choice"]:
        for ep in episodes("7b", "hard_planning_flat", condition):
            for step, history in prompt_contexts(ep):
                if "unlock_cellar" not in step["valid_actions"]:
                    continue
                key = (step["observation"], tuple(step["valid_actions"]), tuple(history))
                rec = prompts.setdefault(key, {
                    "set": "hard_planning",
                    "family": "hard_planning",
                    "rendering": "flat",
                    "observation": step["observation"],
                    "valid_actions": step["valid_actions"],
                    "history": list(history),
                    "prompt": render_prompt(template, step["observation"], step["valid_actions"], history),
                    "candidates": list(space),
                    "logged_count": 0,
                    "logged_choices": {},
                })
                rec["logged_count"] += 1
                tag = f"{condition}:{step['raw_output']}"
                rec["logged_choices"][tag] = rec["logged_choices"].get(tag, 0) + 1
    return list(prompts.values())


_SUBSTRING_CACHE: dict = {}
_ALLOWED_CACHE: dict = {}


def _substring_tokens(admitted: tuple, vocab: list[str]) -> list[int]:
    if admitted not in _SUBSTRING_CACHE:
        _SUBSTRING_CACHE[admitted] = [
            t for t, piece in enumerate(vocab)
            if piece and any(piece in s for s in admitted)
        ]
    return _SUBSTRING_CACHE[admitted]


def _allowed_tokens(prefix: str, admitted: tuple, candidates: list[int], vocab: list[str]) -> list[int]:
    key = (prefix, admitted)
    if key not in _ALLOWED_CACHE:
        _ALLOWED_CACHE[key] = [
            t for t in candidates
            if any(s.startswith(prefix + vocab[t]) for s in admitted)
        ]
    return _ALLOWED_CACHE[key]


def masked_token_distributions(scorer: ActionScorer, rec: dict, scored: dict, admitted: list[str], vocab: list[str]):
    """Outlines-style token-level masking along each action's canonical
    tokenization: at every prefix, renormalise over all vocabulary tokens that
    keep the text a prefix of some admitted string (plus end-of-generation once
    the text is a complete admitted string). Returns per-action probability at
    temperature 1 and 0.2, plus the mass covered by canonical paths."""
    eog = scorer.eog_ids
    key_set = tuple(sorted(admitted))
    # Only tokens whose text occurs inside some admitted string can ever be allowed.
    candidates = _substring_tokens(key_set, vocab)
    result = {}
    for temp in (1.0, 0.2):
        probs = {}
        for action in admitted:
            info = scored[action]
            prefix, logp = "", 0.0
            for i, row in enumerate(info["_raw_rows"]):
                lp = log_softmax(row / temp)
                allowed = _allowed_tokens(prefix, key_set, candidates, vocab)
                if prefix in admitted:
                    allowed = allowed + eog
                denom = np.logaddexp.reduce(lp[allowed])
                if i < len(info["token_ids"]):
                    logp += lp[info["token_ids"][i]] - denom
                    prefix += vocab[info["token_ids"][i]]
                else:
                    logp += np.logaddexp.reduce(lp[eog]) - denom
            probs[action] = float(np.exp(logp))
        result[f"T{temp}"] = {"probs": probs, "canonical_path_mass": sum(probs.values())}
    return result


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1 << 24), b""):
            h.update(block)
    return h.hexdigest()


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--model-path", required=True)
    ap.add_argument("--skip-hash", action="store_true")
    ap.add_argument("--limit", type=int, default=None, help="Score only N prompts per set (smoke test)")
    args = ap.parse_args()

    model_path = Path(args.model_path)
    if not args.skip_hash:
        digest = sha256(model_path)
        if digest != MODEL_7B["sha256"]:
            sys.exit(f"Model SHA-256 mismatch: {digest}")

    scorer = ActionScorer(str(model_path))
    vocab = [
        scorer.llm.detokenize([t]).decode("utf-8", "replace")
        for t in range(scorer.llm.n_vocab())
    ]
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    representation = collect_representation_prompts()
    sets = {
        "representation": representation,
        "hard_planning": collect_hard_planning_prompts(),
        "history_swap": collect_history_swap_prompts(representation),
    }
    for name, records in sets.items():
        if args.limit:
            records = records[: args.limit]
        out_path = OUTPUT_DIR / f"scores_{name}{'_smoke' if args.limit else ''}.jsonl"
        t0 = time.time()
        with out_path.open("w") as f:
            for i, rec in enumerate(records, 1):
                hp = name == "hard_planning"
                scored, n_prompt = scorer.score(rec["prompt"], rec["candidates"], keep_token_logits=hp)
                if hp:
                    rec["masked_state_valid"] = masked_token_distributions(
                        scorer, rec, scored, rec["valid_actions"], vocab)
                    rec["masked_canonical"] = masked_token_distributions(
                        scorer, rec, scored, rec["candidates"], vocab)
                for v in scored.values():
                    v.pop("_raw_rows", None)
                rec["prompt_tokens"] = n_prompt
                rec["scores"] = scored
                f.write(json.dumps(rec) + "\n")
                if i % 50 == 0 or i == len(records):
                    rate = i / (time.time() - t0)
                    print(f"[{name}] {i}/{len(records)} prompts ({rate:.2f}/s)", flush=True)

    meta = {
        "model": MODEL_7B,
        "model_path": str(model_path),
        "sha256_verified": not args.skip_hash,
        "llama_cpp_python": __import__("llama_cpp").__version__,
        "n_ctx": 2048,
        "chat_template": "GGUF tokenizer.chat_template via Jinja2ChatFormatter (single user message)",
        "scoring": "log P(action tokens) + log P(any end-of-generation token), temperature 1, no truncation",
        "prompt_counts": {k: len(v) for k, v in sets.items()},
    }
    (OUTPUT_DIR / "scores_meta.json").write_text(json.dumps(meta, indent=2))


if __name__ == "__main__":
    main()
