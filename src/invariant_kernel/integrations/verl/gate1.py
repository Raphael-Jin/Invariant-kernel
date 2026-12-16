# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: MIT

"""Step-zero capture and every-step rollout/FSDP selected-logprob enforcement for RL.

RL Gate 1 is the in-run invariance gate: on the first optimizer edge it captures
the Step-0 artifact comparing the selected response-token log-probabilities the
rollout engine recorded against the ones the independent training forward computes,
byte for byte, and on every subsequent recomputed step (or resumed run reusing an
existing Step-0 artifact path) it continues checking live batches in memory and
blocks the optimizer update on any bitwise mismatch without clobbering the frozen
Step-0 artifact. It is distinct from standalone rollout-vs-trainer re-scoring
scripts, which score frozen sequences in fresh processes outside a real RL run;
both kinds of evidence are complementary.

The comparison reads only VeRL's own batch keys, so nothing here is model
specific. A model contributes a slug (artifact ``kind`` and the stdout prefix)
and a display name (operator-facing messages) through ``GATE1_MODELS``.

The optional ``setting`` parameter records *which* configuration the run
exercised, as a lowercase ``[a-z][a-z0-9_]*`` identifier matching the
corresponding ``docs/limitations.md`` configuration row. No arithmetic depends
on it.
"""

from __future__ import annotations

import hashlib
import json
import os
import re
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import torch


# A setting id, not a sentence: lowercase snake_case configuration slug.
_SETTING_PATTERN = re.compile(r"\A[a-z][a-z0-9_]*\Z")
_PATCH_FLAG = "_invariant_kernel_gate1_patched"
_PATCH_MODEL = "_invariant_kernel_gate1_model"
_CONFIG_GATE1_KEY = "_invariant_gate1"

# VeRL V1 binds `calculate_debug_metrics` at module import time via
# `from verl.utils.debug.metrics import calculate_debug_metrics`, so any
# already-imported trainer module must also have its binding updated.
_BOUND_DEBUG_METRICS_MODULES: tuple[str, ...] = (
    "verl.trainer.ppo.v1.trainer_base",
    "verl.trainer.v1.trainer_base",
)

# The independent pre-update oracle. Without it `old_log_probs` is the rollout's
# own copy and the comparison is vacuous, so a missing key is a launch error.
_BYPASS_HINT = (
    "algorithm.rollout_correction.bypass_mode=false and "
    "actor_rollout_ref.actor.calculate_entropy=true"
)


@dataclass(frozen=True)
class Gate1Model:
    """Naming for one model's Gate 1 evidence; no arithmetic depends on it."""

    slug: str
    name: str


GATE1_MODELS = {
    "qwen35": Gate1Model("qwen35", "Qwen3.5"),
    "qwen38": Gate1Model("qwen38", "Qwen3.8"),
    "qwen4_35b": Gate1Model("qwen4_35b", "Qwen4-35B-A3B"),
    "gemma4": Gate1Model("gemma4", "Gemma 4"),
    "glm5": Gate1Model("glm5", "GLM-5.3"),
}


def resolve_model(model: str | Gate1Model) -> Gate1Model:
    if isinstance(model, Gate1Model):
        return model
    try:
        return GATE1_MODELS[model]
    except KeyError:
        known = ", ".join(sorted(GATE1_MODELS))
        raise ValueError(
            f"unknown RL Gate 1 model {model!r}; known models: {known}"
        ) from None


def _resolve_setting(setting: str | None = None) -> str | None:
    """Validate the optional configuration setting slug for this run, or return ``None``.

    Rejecting a malformed slug here fails the launch at the first optimizer edge
    instead of after the run, catching shell-quoting accidents early.
    """
    if setting is None:
        return None
    raw = str(setting).strip()
    if not raw:
        return None
    if not _SETTING_PATTERN.match(raw):
        raise RuntimeError(
            f"setting={raw!r} is not a valid setting id (expected [a-z][a-z0-9_]*). "
            "Use a lowercase snake_case slug for the docs/limitations.md configuration "
            "this run exercises, for example 'reference_recipe'."
        )
    return raw


def _resolve_artifact_path(artifact_path: str | Path | None) -> Path | None:
    if artifact_path is None:
        return None
    raw = str(artifact_path).strip()
    if not raw:
        return None
    return Path(raw).expanduser()


def extract_gate1_config_kwargs(config: Any, *, pop: bool = False) -> dict[str, Any]:
    """Extract optional ``artifact_path`` / ``setting`` kwargs attached to a launch config."""
    raw = None
    if isinstance(config, dict):
        raw = config.pop(_CONFIG_GATE1_KEY, None) if pop else config.get(_CONFIG_GATE1_KEY)
    elif hasattr(config, "get"):
        raw = config.get(_CONFIG_GATE1_KEY, None)
        if pop and raw is not None:
            try:
                from omegaconf import open_dict

                with open_dict(config):
                    del config[_CONFIG_GATE1_KEY]
            except Exception:
                pass
    else:
        raw = getattr(config, _CONFIG_GATE1_KEY, None)
    if not raw:
        return {}
    get_fn = raw.get if hasattr(raw, "get") else lambda k, d=None: getattr(raw, k, d)
    out: dict[str, Any] = {}
    artifact_path = get_fn("artifact_path", None)
    setting = get_fn("setting", None)
    if artifact_path is not None:
        out["artifact_path"] = str(artifact_path)
    if setting is not None:
        out["setting"] = str(setting)
    return out


def _json_value(value: Any) -> Any:
    if value is None or isinstance(value, (bool, int, float, str)):
        return value
    if isinstance(value, (list, tuple)):
        return [_json_value(item) for item in value]
    if isinstance(value, dict):
        return {str(key): _json_value(item) for key, item in value.items()}
    return repr(value)


def _require_key(batch: Any, key: str, model: Gate1Model) -> Any:
    try:
        value = batch[key]
    except KeyError:
        value = None
    if value is None:
        raise RuntimeError(
            f"{model.name} RL Gate 1 needs batch key {key!r}, which this run does "
            f"not produce. Override {_BYPASS_HINT}, or omit artifact_path to run "
            "without writing a Gate 1 artifact."
        )
    return value


@dataclass(frozen=True)
class _Gate1BatchEvaluation:
    source_shape: list[int]
    dtype: str
    valid_rollout: torch.Tensor
    valid_actor: torch.Tensor
    valid_tokens: torch.Tensor
    total_count: int
    equal_count: int
    exact: bool
    first_mismatch: dict[str, Any] | None

    @property
    def mismatch_count(self) -> int:
        return self.total_count - self.equal_count


def _evaluate_gate1_batch(data: Any, model: Gate1Model) -> _Gate1BatchEvaluation:
    rollout = _require_key(data.batch, "rollout_log_probs", model).detach().cpu().contiguous()
    actor = _require_key(data.batch, "old_log_probs", model).detach().cpu().contiguous()
    responses = _require_key(data.batch, "responses", model).detach().cpu().contiguous()
    mask = data.batch.get("response_mask")
    if mask is None:
        attention_mask = _require_key(data.batch, "attention_mask", model)
        mask = attention_mask[:, -responses.shape[1] :]
    mask = mask.detach().cpu().bool().contiguous()

    if rollout.shape != actor.shape or rollout.shape != mask.shape:
        raise RuntimeError(
            f"{model.name} RL Gate 1 shape mismatch: "
            f"rollout={tuple(rollout.shape)}, actor={tuple(actor.shape)}, "
            f"mask={tuple(mask.shape)}"
        )
    if rollout.dtype != actor.dtype:
        raise RuntimeError(
            f"{model.name} RL Gate 1 dtype mismatch: "
            f"rollout={rollout.dtype}, actor={actor.dtype}"
        )

    valid_rollout = rollout[mask].contiguous()
    valid_actor = actor[mask].contiguous()
    valid_tokens = responses[mask].to(torch.int64).contiguous()
    if valid_rollout.numel() == 0:
        raise RuntimeError(f"{model.name} RL Gate 1 has no valid response tokens")

    element_bytes = valid_rollout.element_size()
    rollout_u8 = valid_rollout.view(torch.uint8).reshape(-1, element_bytes)
    actor_u8 = valid_actor.view(torch.uint8).reshape(-1, element_bytes)
    equal_elements = torch.all(rollout_u8 == actor_u8, dim=1)
    equal_count = int(equal_elements.sum().item())
    total_count = int(equal_elements.numel())
    exact = equal_count == total_count

    first_mismatch = None
    if not exact:
        index = int(torch.nonzero(~equal_elements, as_tuple=False)[0].item())
        positions = torch.nonzero(mask, as_tuple=False)
        row, column = (int(item) for item in positions[index].tolist())
        first_mismatch = {
            "valid_index": index,
            "row": row,
            "response_column": column,
            "token_id": int(valid_tokens[index].item()),
            "rollout_value": float(valid_rollout[index].item()),
            "actor_value": float(valid_actor[index].item()),
            "rollout_bytes_hex": bytes(rollout_u8[index].tolist()).hex(),
            "actor_bytes_hex": bytes(actor_u8[index].tolist()).hex(),
        }

    return _Gate1BatchEvaluation(
        source_shape=list(rollout.shape),
        dtype=str(valid_rollout.dtype),
        valid_rollout=valid_rollout,
        valid_actor=valid_actor,
        valid_tokens=valid_tokens,
        total_count=total_count,
        equal_count=equal_count,
        exact=exact,
        first_mismatch=first_mismatch,
    )


def _validate_reused_gate1_artifact(
    output: Path,
    model: Gate1Model,
    *,
    required: bool,
) -> None:
    """Validate a pre-existing Gate 1 file on disk before reusing its path without overwriting."""
    try:
        raw_text = output.read_text(encoding="utf-8")
    except OSError as exc:
        raise RuntimeError(
            f"{model.name} RL Gate 1 could not read existing artifact at {output}: {exc}"
        ) from exc

    stripped = raw_text.lstrip()
    if not stripped:
        raise RuntimeError(
            f"{model.name} RL Gate 1 existing artifact at {output} is empty."
        )
    try:
        loaded = json.loads(raw_text)
    except json.JSONDecodeError as exc:
        if stripped.startswith(("{", "[")):
            raise RuntimeError(
                f"{model.name} RL Gate 1 existing artifact at {output} is malformed JSON: {exc}"
            ) from exc
        return

    if not isinstance(loaded, dict):
        raise RuntimeError(
            f"{model.name} RL Gate 1 existing artifact at {output} must be a JSON object, "
            f"got {type(loaded).__name__}."
        )
    existing_model = loaded.get("model")
    if existing_model is not None and existing_model != model.slug:
        raise RuntimeError(
            f"{model.name} RL Gate 1 existing artifact at {output} belongs to model "
            f"{existing_model!r}, expected {model.slug!r}."
        )
    gate1_passed = loaded.get("gate1_passed")
    if not isinstance(gate1_passed, bool):
        raise RuntimeError(
            f"{model.name} RL Gate 1 existing artifact at {output} is missing boolean "
            f"'gate1_passed' field (got {gate1_passed!r})."
        )
    if required and not gate1_passed:
        raise RuntimeError(
            f"{model.name} RL Gate 1 existing artifact at {output} recorded "
            "gate1_passed=False; optimizer update is blocked."
        )


def _write_gate1_artifact(
    data: Any,
    output: Path,
    model: Gate1Model,
    *,
    setting: str | None = None,
) -> dict[str, Any]:
    # Before the raw sidecars, so a malformed id costs nothing and writes nothing.
    resolved_setting = _resolve_setting(setting)
    ev = _evaluate_gate1_batch(data, model)

    rollout_bytes = ev.valid_rollout.numpy().tobytes(order="C")
    actor_bytes = ev.valid_actor.numpy().tobytes(order="C")
    token_bytes = ev.valid_tokens.numpy().tobytes(order="C")
    output.parent.mkdir(parents=True, exist_ok=True)
    stem = output.with_suffix("")
    raw_paths = {
        "rollout_logprobs": stem.with_name(stem.name + ".rollout.f32le.bin"),
        "actor_old_logprobs": stem.with_name(stem.name + ".actor.f32le.bin"),
        "token_ids": stem.with_name(stem.name + ".tokens.i64le.bin"),
    }
    raw_paths["rollout_logprobs"].write_bytes(rollout_bytes)
    raw_paths["actor_old_logprobs"].write_bytes(actor_bytes)
    raw_paths["token_ids"].write_bytes(token_bytes)

    artifact = {
        "schema_version": 3,
        "model": model.slug,
        "setting": resolved_setting,
        "kind": f"{model.slug}_rl_step0_rollout_vs_fsdp_old_logprob",
        "boundary": "same-weight selected response-token logprobs",
        "gate1_passed": ev.exact,
        "dtype": ev.dtype,
        "source_shape": ev.source_shape,
        "valid_token_count": ev.total_count,
        "bitwise_equal_token_count": ev.equal_count,
        "bitwise_mismatch_token_count": ev.mismatch_count,
        "first_mismatch": ev.first_mismatch,
        "raw": {
            name: {
                "path": str(path),
                "size": path.stat().st_size,
                "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
            }
            for name, path in raw_paths.items()
        },
        "batch_meta_info": _json_value(getattr(data, "meta_info", {})),
    }
    temporary = output.with_suffix(output.suffix + ".tmp")
    temporary.write_text(
        json.dumps(artifact, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    os.replace(temporary, output)
    return artifact


def _sync_bound_debug_metrics_targets(wrapped: Any) -> None:
    """Rebind loaded VeRL V1 trainer modules that imported ``calculate_debug_metrics`` by value."""
    for module_name in _BOUND_DEBUG_METRICS_MODULES:
        module = sys.modules.get(module_name)
        if module is not None and hasattr(module, "calculate_debug_metrics"):
            setattr(module, "calculate_debug_metrics", wrapped)


def install_rl_gate1_capture(
    model: str | Gate1Model,
    *,
    required: bool = True,
    artifact_path: str | Path | None = None,
    setting: str | None = None,
) -> None:
    """Capture the first independent rollout/old-prob edge on the driver.

    Installing is unconditional and inert: the hook does nothing until an explicit
    ``artifact_path`` names an output path, so a launch that does not ask for
    Gate 1 artifact output is unaffected. ``setting`` names the matrix row the
    run is evidence for; it is optional, and omitting it costs the artifact its
    place in the coverage report, not its verdict.
    """
    if not isinstance(required, bool):
        raise ValueError(f"required must be a bool, got {required!r}")

    resolved = resolve_model(model)
    resolved_output = _resolve_artifact_path(artifact_path)
    if setting is not None:
        _resolve_setting(setting)

    from verl.utils.debug import metrics as debug_metrics

    current = debug_metrics.calculate_debug_metrics
    if getattr(current, _PATCH_FLAG, False):
        installed = getattr(current, _PATCH_MODEL, None)
        if installed is not None and installed != resolved.slug:
            raise RuntimeError(
                f"RL Gate 1 is already installed for {installed!r}; one process "
                f"cannot also gate {resolved.slug!r}"
            )
        if artifact_path is not None:
            if resolved_output != current._gate1_artifact_path:
                current._gate1_call_count = 0
                current._gate1_written_path = None
                current._gate1_validated = None
            current._gate1_artifact_path = resolved_output
        if setting is not None:
            current._gate1_setting = setting
        if current._gate1_required != required:
            current._gate1_validated = None
        current._gate1_required = required
        _sync_bound_debug_metrics_targets(current)
        return

    def wrapped(data):
        metrics = current(data)
        output = wrapped._gate1_artifact_path
        if output is None:
            return metrics
        step_index = wrapped._gate1_call_count
        wrapped._gate1_call_count = step_index + 1
        if not output.exists():
            artifact = _write_gate1_artifact(
                data, output, resolved, setting=wrapped._gate1_setting
            )
            wrapped._gate1_written_path = output
            wrapped._gate1_validated = (output, wrapped._gate1_required)
            print(
                f"{resolved.slug.upper()}_RL_GATE1 "
                + json.dumps(artifact, sort_keys=True, separators=(",", ":")),
                flush=True,
            )
            if wrapped._gate1_required and not artifact["gate1_passed"]:
                raise RuntimeError(
                    f"{resolved.name} RL Gate 1 failed; optimizer update is blocked. "
                    f"See {output}."
                )
            return metrics

        validation_key = (output, wrapped._gate1_required)
        if wrapped._gate1_written_path != output and wrapped._gate1_validated != validation_key:
            _validate_reused_gate1_artifact(
                output, resolved, required=wrapped._gate1_required
            )
            wrapped._gate1_validated = validation_key

        ev = _evaluate_gate1_batch(data, resolved)
        if not ev.exact:
            summary = {
                "model": resolved.slug,
                "step_call_index": step_index,
                "gate1_passed": False,
                "valid_token_count": ev.total_count,
                "bitwise_equal_token_count": ev.equal_count,
                "bitwise_mismatch_token_count": ev.mismatch_count,
                "first_mismatch": ev.first_mismatch,
                "step0_artifact_path": str(output),
            }
            print(
                f"{resolved.slug.upper()}_RL_GATE1_STEP_MISMATCH "
                + json.dumps(summary, sort_keys=True, separators=(",", ":")),
                flush=True,
            )
            if wrapped._gate1_required:
                raise RuntimeError(
                    f"{resolved.name} RL Gate 1 failed on step {step_index} "
                    f"({ev.mismatch_count}/{ev.total_count} valid response tokens differed "
                    f"bitwise; first_mismatch={ev.first_mismatch}); optimizer update is "
                    f"blocked. Step-0 artifact preserved at {output}."
                )
        return metrics

    setattr(wrapped, _PATCH_FLAG, True)
    setattr(wrapped, _PATCH_MODEL, resolved.slug)
    wrapped._gate1_artifact_path = resolved_output
    wrapped._gate1_setting = setting
    wrapped._gate1_required = required
    wrapped._gate1_call_count = 0
    wrapped._gate1_written_path = None
    wrapped._gate1_validated = None
    wrapped._original_calculate_debug_metrics = current
    debug_metrics.calculate_debug_metrics = wrapped
    _sync_bound_debug_metrics_targets(wrapped)


__all__ = [
    "Gate1Model",
    "GATE1_MODELS",
    "extract_gate1_config_kwargs",
    "install_rl_gate1_capture",
    "resolve_model",
]
