# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: MIT

"""CPU checks of the shared in-run RL Gate 1 that blocks the optimizer update.

The comparison reads only VeRL's own batch keys, so every case here builds a
small CPU batch by hand. `verl` itself is absent from the CPU test extra, so
the wrapper tests stub `verl.utils.debug.metrics`, which is the one module
`install_rl_gate1_capture` touches.
"""
import hashlib
import json
import struct
import sys
from types import ModuleType, SimpleNamespace

import pytest
import torch

from invariant_kernel.integrations.verl.gate1 import (
    GATE1_MODELS,
    Gate1Model,
    _write_gate1_artifact,
    install_rl_gate1_capture,
    resolve_model,
)


ROLLOUT = torch.tensor([[-0.5, -1.25, -2.0, -9.0], [-0.125, -3.5, -4.75, -9.0]])
# The final column is prompt padding: no gate evidence is drawn from it.
MASK = torch.tensor([[1, 1, 1, 0], [1, 1, 1, 0]], dtype=torch.long)
RESPONSES = torch.tensor([[11, 12, 13, 0], [21, 22, 23, 0]], dtype=torch.long)


def _data(rollout=None, actor=None, mask=MASK, meta_info=None, **batch):
    rollout = ROLLOUT.clone() if rollout is None else rollout
    actor = rollout.clone() if actor is None else actor
    full = {
        "rollout_log_probs": rollout,
        "old_log_probs": actor,
        "responses": RESPONSES.clone(),
    }
    if mask is not None:
        full["response_mask"] = mask
    full.update(batch)
    return SimpleNamespace(batch=full, meta_info=meta_info or {})


@pytest.fixture
def debug_metrics(monkeypatch):
    """Stub the single VeRL module the installer patches, plus its parents."""
    modules = {}
    for name in ("verl", "verl.utils", "verl.utils.debug", "verl.utils.debug.metrics"):
        modules[name] = ModuleType(name)
        monkeypatch.setitem(sys.modules, name, modules[name])
    modules["verl.utils"].debug = modules["verl.utils.debug"]
    modules["verl.utils.debug"].metrics = modules["verl.utils.debug.metrics"]
    metrics = modules["verl.utils.debug.metrics"]
    metrics.calculate_debug_metrics = lambda data: {"upstream": 1}
    return metrics


@pytest.fixture
def armed(debug_metrics, tmp_path):
    """A stubbed VeRL debug_metrics module paired with a fresh artifact path."""
    output = tmp_path / "step0-rollout-vs-old-logprob.json"
    return debug_metrics, output


def test_identical_bytes_pass_and_write_the_three_raw_sidecars(tmp_path):
    output = tmp_path / "gate1.json"
    artifact = _write_gate1_artifact(_data(), output, resolve_model("qwen35"))

    assert artifact["gate1_passed"] is True
    assert artifact["first_mismatch"] is None
    assert artifact["schema_version"] == 3
    assert artifact["model"] == "qwen35"
    assert artifact["setting"] is None
    assert artifact["valid_token_count"] == 6
    assert artifact["bitwise_equal_token_count"] == 6
    assert artifact["bitwise_mismatch_token_count"] == 0
    assert artifact["dtype"] == "torch.float32"
    assert artifact["source_shape"] == [2, 4]
    assert json.loads(output.read_text()) == artifact

    raw = artifact["raw"]
    assert set(raw) == {"rollout_logprobs", "actor_old_logprobs", "token_ids"}
    assert raw["rollout_logprobs"]["path"] == str(tmp_path / "gate1.rollout.f32le.bin")
    assert raw["actor_old_logprobs"]["path"] == str(tmp_path / "gate1.actor.f32le.bin")
    assert raw["token_ids"]["path"] == str(tmp_path / "gate1.tokens.i64le.bin")
    assert raw["rollout_logprobs"]["size"] == 6 * 4
    assert raw["actor_old_logprobs"]["size"] == 6 * 4
    assert raw["token_ids"]["size"] == 6 * 8
    for entry in raw.values():
        payload = (tmp_path / entry["path"]).read_bytes()
        assert len(payload) == entry["size"]
        assert hashlib.sha256(payload).hexdigest() == entry["sha256"]
    # The sidecars carry the masked tokens in row-major order, not the padding.
    assert struct.unpack("<6f", (tmp_path / "gate1.rollout.f32le.bin").read_bytes()) == (
        -0.5, -1.25, -2.0, -0.125, -3.5, -4.75)
    assert struct.unpack("<6q", (tmp_path / "gate1.tokens.i64le.bin").read_bytes()) == (
        11, 12, 13, 21, 22, 23)


def test_one_differing_token_fails_and_localizes_the_first_mismatch(tmp_path):
    actor = ROLLOUT.clone()
    actor[1, 2] = torch.nextafter(actor[1, 2], torch.tensor(0.0))
    artifact = _write_gate1_artifact(
        _data(actor=actor), tmp_path / "gate1.json", resolve_model("gemma4")
    )

    assert artifact["gate1_passed"] is False
    assert artifact["bitwise_equal_token_count"] == 5
    assert artifact["bitwise_mismatch_token_count"] == 1
    mismatch = artifact["first_mismatch"]
    assert mismatch["valid_index"] == 5
    assert mismatch["row"] == 1
    assert mismatch["response_column"] == 2
    assert mismatch["token_id"] == 23
    assert mismatch["rollout_value"] == -4.75
    assert mismatch["rollout_bytes_hex"] == struct.pack("<f", -4.75).hex()
    assert mismatch["actor_bytes_hex"] == struct.pack("<f", float(actor[1, 2])).hex()
    assert mismatch["rollout_bytes_hex"] != mismatch["actor_bytes_hex"]


def test_response_mask_absent_falls_back_to_the_attention_mask_tail(tmp_path):
    attention = torch.cat([torch.ones(2, 3, dtype=torch.long), MASK], dim=1)
    artifact = _write_gate1_artifact(
        _data(mask=None, attention_mask=attention),
        tmp_path / "gate1.json",
        resolve_model("qwen35"),
    )
    assert artifact["gate1_passed"] is True
    assert artifact["valid_token_count"] == 6


def test_meta_info_is_recorded_as_json_safe_values(tmp_path):
    artifact = _write_gate1_artifact(
        _data(meta_info={"global_steps": 1, "temperature": 1.0, "obj": object()}),
        tmp_path / "gate1.json",
        resolve_model("qwen35"),
    )
    meta = artifact["batch_meta_info"]
    assert meta["global_steps"] == 1 and meta["temperature"] == 1.0
    assert meta["obj"].startswith("<object object at")


def test_shape_and_dtype_mismatch_raise_with_the_model_display_name(tmp_path):
    qwen = resolve_model("qwen35")
    with pytest.raises(RuntimeError, match=r"^Qwen3\.5 RL Gate 1 shape mismatch: "):
        _write_gate1_artifact(
            _data(actor=ROLLOUT[:, :3].clone()), tmp_path / "a.json", qwen
        )
    with pytest.raises(RuntimeError, match=r"^Qwen3\.5 RL Gate 1 dtype mismatch: "):
        _write_gate1_artifact(
            _data(actor=ROLLOUT.double()), tmp_path / "b.json", qwen
        )
    with pytest.raises(RuntimeError, match=r"^Gemma 4 RL Gate 1 dtype mismatch: "):
        _write_gate1_artifact(
            _data(actor=ROLLOUT.double()), tmp_path / "c.json", resolve_model("gemma4")
        )
    assert sorted(p.name for p in tmp_path.iterdir()) == []


def test_an_all_padding_batch_has_no_evidence_to_offer(tmp_path):
    with pytest.raises(RuntimeError, match="no valid response tokens"):
        _write_gate1_artifact(
            _data(mask=torch.zeros_like(MASK)), tmp_path / "gate1.json",
            resolve_model("qwen35"),
        )


@pytest.mark.parametrize("missing", ["rollout_log_probs", "old_log_probs", "responses"])
def test_a_missing_batch_key_names_the_bypass_mode_override(tmp_path, missing):
    data = _data()
    del data.batch[missing]
    with pytest.raises(RuntimeError) as error:
        _write_gate1_artifact(data, tmp_path / "gate1.json", resolve_model("gemma4"))
    message = str(error.value)
    assert f"needs batch key {missing!r}" in message
    assert "algorithm.rollout_correction.bypass_mode=false" in message
    assert "actor_rollout_ref.actor.calculate_entropy=true" in message
    assert "artifact_path" in message
    # A key present but None is the same vacuous comparison as a key absent.
    none_data = _data()
    none_data.batch[missing] = None
    with pytest.raises(RuntimeError, match="bypass_mode"):
        _write_gate1_artifact(none_data, tmp_path / "gate1.json", resolve_model("gemma4"))


def test_resolve_model_accepts_slugs_and_rejects_anything_else():
    assert resolve_model("qwen35") is GATE1_MODELS["qwen35"]
    assert resolve_model("qwen38") is GATE1_MODELS["qwen38"]
    assert resolve_model("gemma4").name == "Gemma 4"
    assert resolve_model("glm5").name == "GLM-5.3"
    custom = Gate1Model("custom", "Custom")
    assert resolve_model(custom) is custom
    with pytest.raises(ValueError, match="unknown RL Gate 1 model 'nope'; known models: gemma4, glm5, qwen35, qwen38"):
        resolve_model("nope")


def test_installing_is_inert_until_artifact_path_names_a_path(debug_metrics, tmp_path):
    install_rl_gate1_capture("gemma4")
    assert debug_metrics.calculate_debug_metrics(_data()) == {"upstream": 1}
    install_rl_gate1_capture("gemma4", artifact_path="   ")
    assert debug_metrics.calculate_debug_metrics(_data()) == {"upstream": 1}
    assert list(tmp_path.iterdir()) == []


def test_an_existing_output_path_is_left_alone(armed):
    debug_metrics, output = armed
    output.write_text("earlier evidence\n")
    install_rl_gate1_capture("qwen35", artifact_path=output)
    assert debug_metrics.calculate_debug_metrics(_data()) == {"upstream": 1}
    assert output.read_text() == "earlier evidence\n"
    assert not (output.parent / "step0-rollout-vs-old-logprob.rollout.f32le.bin").exists()


def test_the_wrapper_passes_and_prints_the_qwen_prefix_verbatim(armed, capsys):
    debug_metrics, output = armed
    install_rl_gate1_capture("qwen35", artifact_path=output)
    assert debug_metrics.calculate_debug_metrics(_data()) == {"upstream": 1}

    line = capsys.readouterr().out.strip()
    prefix, payload = line.split(" ", 1)
    assert prefix == "QWEN35_RL_GATE1"
    artifact = json.loads(payload)
    assert artifact == json.loads(output.read_text())
    assert artifact["kind"] == "qwen35_rl_step0_rollout_vs_fsdp_old_logprob"
    assert artifact["boundary"] == "same-weight selected response-token logprobs"
    assert artifact["gate1_passed"] is True


def test_gemma4_gets_its_own_prefix_and_kind(armed, capsys):
    debug_metrics, output = armed
    install_rl_gate1_capture("gemma4", artifact_path=output)
    debug_metrics.calculate_debug_metrics(_data())

    assert capsys.readouterr().out.startswith("GEMMA4_RL_GATE1 {")
    artifact = json.loads(output.read_text())
    assert artifact["kind"] == "gemma4_rl_step0_rollout_vs_fsdp_old_logprob"
    assert artifact["model"] == "gemma4"


@pytest.mark.parametrize("required", [None, True])
def test_a_mismatch_blocks_the_optimizer_update_by_default(armed, required):
    debug_metrics, output = armed
    if required is None:
        install_rl_gate1_capture("qwen35", artifact_path=output)
    else:
        install_rl_gate1_capture("qwen35", required=required, artifact_path=output)

    actor = ROLLOUT.clone()
    actor[0, 1] = torch.nextafter(actor[0, 1], torch.tensor(0.0))
    with pytest.raises(RuntimeError) as error:
        debug_metrics.calculate_debug_metrics(_data(actor=actor))
    assert str(error.value) == (
        f"Qwen3.5 RL Gate 1 failed; optimizer update is blocked. See {output}."
    )
    # The evidence survives the raise, so the failure is diagnosable.
    assert json.loads(output.read_text())["gate1_passed"] is False


def test_the_gate_can_be_demoted_to_evidence_only(armed):
    debug_metrics, output = armed
    install_rl_gate1_capture("gemma4", required=False, artifact_path=output)

    actor = ROLLOUT.clone()
    actor[0, 1] = torch.nextafter(actor[0, 1], torch.tensor(0.0))
    assert debug_metrics.calculate_debug_metrics(_data(actor=actor)) == {"upstream": 1}
    assert json.loads(output.read_text())["gate1_passed"] is False


def test_reinstalling_is_idempotent_per_model_and_refuses_a_second_model(debug_metrics):
    upstream = debug_metrics.calculate_debug_metrics
    install_rl_gate1_capture("qwen35")
    wrapped = debug_metrics.calculate_debug_metrics
    assert wrapped is not upstream
    assert wrapped._original_calculate_debug_metrics is upstream
    assert wrapped._invariant_kernel_gate1_model == "qwen35"

    install_rl_gate1_capture("qwen35")
    install_rl_gate1_capture(GATE1_MODELS["qwen35"])
    assert debug_metrics.calculate_debug_metrics is wrapped

    with pytest.raises(RuntimeError, match="already installed for 'qwen35'"):
        install_rl_gate1_capture("gemma4")
    assert debug_metrics.calculate_debug_metrics is wrapped


def test_the_qwen_gate1_entry_point_and_strings(armed, capsys):
    debug_metrics, output = armed
    install_rl_gate1_capture("qwen35")
    install_rl_gate1_capture("qwen35", artifact_path=output)
    assert debug_metrics.calculate_debug_metrics(_data()) == {"upstream": 1}
    assert capsys.readouterr().out.startswith("QWEN35_RL_GATE1 {")
    assert json.loads(output.read_text())["kind"] == (
        "qwen35_rl_step0_rollout_vs_fsdp_old_logprob"
    )


def test_the_setting_arg_records_the_matrix_row_the_run_is_evidence_for(tmp_path):
    output = tmp_path / "gate1.json"
    artifact = _write_gate1_artifact(
        _data(), output, resolve_model("gemma4"), setting="rollout_temperature_0_7_and_1_3"
    )

    assert artifact["setting"] == "rollout_temperature_0_7_and_1_3"
    assert json.loads(output.read_text())["setting"] == "rollout_temperature_0_7_and_1_3"


@pytest.mark.parametrize("blank", ["", "   ", "\t"])
def test_a_blank_setting_is_no_setting(tmp_path, blank):
    artifact = _write_gate1_artifact(
        _data(), tmp_path / "gate1.json", resolve_model("qwen35"), setting=blank
    )

    assert artifact["setting"] is None


@pytest.mark.parametrize("bad", [
    "Reference recipe",          # the table's label instead of the id
    "reference recipe",          # an unquoted two-word shell value
    "reference_recipe ;",        # shell punctuation
    "_reference_recipe",         # ids start with a letter
    "9_lives",
])
def test_a_malformed_setting_is_rejected_before_anything_is_written(tmp_path, bad):
    output = tmp_path / "gate1.json"
    with pytest.raises(RuntimeError) as excinfo:
        _write_gate1_artifact(_data(), output, resolve_model("qwen35"), setting=bad)

    message = str(excinfo.value)
    assert "setting=" in message
    # A bad id costs the run nothing: no artifact, no raw sidecar, nothing to clean up.
    assert list(tmp_path.iterdir()) == []


def test_step0_gate1_pass_records_evidence_and_preserves_across_passing_steps(armed, capsys):
    debug_metrics, output = armed
    install_rl_gate1_capture("qwen4_35b", artifact_path=output, setting="reference_recipe")

    # Step 0: records artifact + raw sidecars and emits single stdout capture line.
    assert debug_metrics.calculate_debug_metrics(_data(meta_info={"global_steps": 0})) == {
        "upstream": 1
    }
    step0_out = capsys.readouterr().out.strip()
    assert step0_out.startswith("QWEN4_35B_RL_GATE1 {")
    step0_bytes = output.read_bytes()
    step0_artifact = json.loads(step0_bytes.decode("utf-8"))
    assert step0_artifact["gate1_passed"] is True
    assert step0_artifact["model"] == "qwen4_35b"
    assert step0_artifact["setting"] == "reference_recipe"
    assert step0_artifact["bitwise_mismatch_token_count"] == 0
    assert step0_artifact["valid_token_count"] == 6

    sidecar_hashes = {
        name: hashlib.sha256(json_entry["path"].encode("utf-8") and open(json_entry["path"], "rb").read()).hexdigest()
        for name, json_entry in step0_artifact["raw"].items()
    }
    for name, digest in sidecar_hashes.items():
        assert digest == step0_artifact["raw"][name]["sha256"]

    # Step 1: distinct valid batch passes in-memory check without clobbering Step-0 files.
    step1_rollout = ROLLOUT - 0.375
    assert debug_metrics.calculate_debug_metrics(
        _data(rollout=step1_rollout, actor=step1_rollout.clone(), meta_info={"global_steps": 1})
    ) == {"upstream": 1}
    assert capsys.readouterr().out == ""
    assert output.read_bytes() == step0_bytes
    for name, json_entry in step0_artifact["raw"].items():
        with open(json_entry["path"], "rb") as fh:
            assert hashlib.sha256(fh.read()).hexdigest() == sidecar_hashes[name]


def test_step2_mismatch_raises_after_step0_passed_without_clobbering_step0_evidence(armed, capsys):
    debug_metrics, output = armed
    install_rl_gate1_capture("qwen35", artifact_path=output)

    # Step 0 passes and writes Step-0 evidence.
    assert debug_metrics.calculate_debug_metrics(_data(meta_info={"global_steps": 0})) == {
        "upstream": 1
    }
    step0_json_bytes = output.read_bytes()
    step0_artifact = json.loads(step0_json_bytes.decode("utf-8"))
    assert step0_artifact["gate1_passed"] is True
    capsys.readouterr()

    # Step 1 passes after first optimizer update + weight publication.
    step1_lp = ROLLOUT - 0.125
    assert debug_metrics.calculate_debug_metrics(
        _data(rollout=step1_lp, actor=step1_lp.clone(), meta_info={"global_steps": 1})
    ) == {"upstream": 1}
    assert capsys.readouterr().out == ""

    # Step 2 introduces a 1-ULP rollout-vs-trainer mismatch: must raise and block update!
    step2_rollout = ROLLOUT - 0.25
    step2_actor = step2_rollout.clone()
    step2_actor[1, 0] = torch.nextafter(step2_actor[1, 0], torch.tensor(0.0))
    with pytest.raises(RuntimeError) as excinfo:
        debug_metrics.calculate_debug_metrics(
            _data(rollout=step2_rollout, actor=step2_actor, meta_info={"global_steps": 2})
        )

    msg = str(excinfo.value)
    assert "Qwen3.5 RL Gate 1 failed on step 2" in msg
    assert "1/6 valid response tokens differed bitwise" in msg
    assert "optimizer update is blocked" in msg

    mismatch_line = capsys.readouterr().out.strip()
    prefix, payload = mismatch_line.split(" ", 1)
    assert prefix == "QWEN35_RL_GATE1_STEP_MISMATCH"
    summary = json.loads(payload)
    assert summary["step_call_index"] == 2
    assert summary["bitwise_mismatch_token_count"] == 1
    assert summary["first_mismatch"]["row"] == 1
    assert summary["first_mismatch"]["response_column"] == 0
    assert summary["first_mismatch"]["token_id"] == 21

    # Frozen Step-0 evidence on disk must remain untouched (still gate1_passed=True).
    assert output.read_bytes() == step0_json_bytes
    assert json.loads(output.read_text(encoding="utf-8"))["gate1_passed"] is True


def test_step2_mismatch_with_required_false_logs_without_raising_or_clobbering_step0(armed, capsys):
    debug_metrics, output = armed
    install_rl_gate1_capture("qwen38", required=False, artifact_path=output)

    assert debug_metrics.calculate_debug_metrics(_data()) == {"upstream": 1}
    step0_bytes = output.read_bytes()
    capsys.readouterr()

    assert debug_metrics.calculate_debug_metrics(_data()) == {"upstream": 1}
    bad_actor = ROLLOUT.clone()
    bad_actor[0, 2] = torch.nextafter(bad_actor[0, 2], torch.tensor(0.0))
    assert debug_metrics.calculate_debug_metrics(_data(actor=bad_actor)) == {"upstream": 1}

    out = capsys.readouterr().out.strip()
    assert out.startswith("QWEN38_RL_GATE1_STEP_MISMATCH {")
    assert output.read_bytes() == step0_bytes


def test_reusing_existing_passed_gate1_evidence_path_succeeds_and_still_checks_live_batches(
    monkeypatch, tmp_path
):
    output = tmp_path / "reused_step0_gate1.json"
    step0_artifact = _write_gate1_artifact(
        _data(meta_info={"global_steps": 0}),
        output,
        resolve_model("qwen35"),
        setting="reference_recipe",
    )
    assert step0_artifact["gate1_passed"] is True
    original_json_bytes = output.read_bytes()
    original_rollout_bin = (tmp_path / "reused_step0_gate1.rollout.f32le.bin").read_bytes()

    # Simulate a fresh driver process resuming / reusing the existing Gate 1 evidence path.
    modules = {}
    for name in ("verl", "verl.utils", "verl.utils.debug", "verl.utils.debug.metrics"):
        modules[name] = ModuleType(name)
        monkeypatch.setitem(sys.modules, name, modules[name])
    modules["verl.utils"].debug = modules["verl.utils.debug"]
    modules["verl.utils.debug"].metrics = modules["verl.utils.debug.metrics"]
    metrics_mod = modules["verl.utils.debug.metrics"]
    metrics_mod.calculate_debug_metrics = lambda data: {"upstream": 1}

    install_rl_gate1_capture("qwen35", artifact_path=output)

    # Valid resumed batch passes cleanly and does not overwrite Step-0 artifact or sidecars.
    resumed_lp = ROLLOUT - 0.5
    assert metrics_mod.calculate_debug_metrics(
        _data(rollout=resumed_lp, actor=resumed_lp.clone(), meta_info={"global_steps": 50})
    ) == {"upstream": 1}
    assert output.read_bytes() == original_json_bytes
    assert (tmp_path / "reused_step0_gate1.rollout.f32le.bin").read_bytes() == original_rollout_bin

    # Live mismatch on reused evidence path MUST still fail closed (never false-pass!).
    bad_actor = resumed_lp.clone()
    bad_actor[0, 0] = torch.nextafter(bad_actor[0, 0], torch.tensor(0.0))
    with pytest.raises(RuntimeError, match="RL Gate 1 failed on step 1"):
        metrics_mod.calculate_debug_metrics(_data(rollout=resumed_lp, actor=bad_actor))
    assert output.read_bytes() == original_json_bytes


def test_reusing_existing_failed_or_foreign_or_corrupt_gate1_evidence_fails_closed(
    debug_metrics, tmp_path
):
    # 1. Existing failed Gate 1 artifact (gate1_passed=False) must block reuse even if new batch matches.
    failed_output = tmp_path / "failed_gate1.json"
    bad_actor = ROLLOUT.clone()
    bad_actor[0, 0] = torch.nextafter(bad_actor[0, 0], torch.tensor(0.0))
    failed_art = _write_gate1_artifact(_data(actor=bad_actor), failed_output, resolve_model("qwen35"))
    assert failed_art["gate1_passed"] is False

    install_rl_gate1_capture("qwen35", artifact_path=failed_output)
    with pytest.raises(RuntimeError, match="gate1_passed=False"):
        debug_metrics.calculate_debug_metrics(_data())

    # 2. Existing foreign-model artifact (model='gemma4') reused under 'qwen35' must fail closed.
    foreign_output = tmp_path / "foreign_gate1.json"
    _write_gate1_artifact(_data(), foreign_output, resolve_model("gemma4"))
    install_rl_gate1_capture("qwen35", artifact_path=foreign_output)
    with pytest.raises(RuntimeError, match="belongs to model 'gemma4', expected 'qwen35'"):
        debug_metrics.calculate_debug_metrics(_data())

    # 3. Existing truncated/corrupt JSON object must fail closed instead of silently skipping.
    corrupt_output = tmp_path / "corrupt_gate1.json"
    corrupt_output.write_text('{"schema_version": 3, "gate1_passed": ', encoding="utf-8")
    install_rl_gate1_capture("qwen35", artifact_path=corrupt_output)
    with pytest.raises(RuntimeError, match="malformed JSON"):
        debug_metrics.calculate_debug_metrics(_data())

    # 4. Existing empty file (e.g. touch / NamedTemporaryFile) or unrelated JSON dict lacking
    #    boolean 'gate1_passed' must fail closed instead of silently suppressing Step-0 capture.
    empty_output = tmp_path / "empty_gate1.json"
    empty_output.write_text("   \n", encoding="utf-8")
    install_rl_gate1_capture("qwen35", artifact_path=empty_output)
    with pytest.raises(RuntimeError, match="is empty"):
        debug_metrics.calculate_debug_metrics(_data())

    untyped_json_output = tmp_path / "unrelated_dict.json"
    untyped_json_output.write_text('{"other_config": true}\n', encoding="utf-8")
    install_rl_gate1_capture("qwen35", artifact_path=untyped_json_output)
    with pytest.raises(RuntimeError, match="missing boolean 'gate1_passed'"):
        debug_metrics.calculate_debug_metrics(_data())


def test_multi_step_cadence_reuse_and_missing_key_edge_cases_with_gate1(armed, capsys):
    debug_metrics, output = armed
    install_rl_gate1_capture("gemma4", artifact_path=output)

    # Step 1 (recomputed old_log_probs): writes Step-0 artifact.
    assert debug_metrics.calculate_debug_metrics(_data(meta_info={"global_steps": 1})) == {
        "upstream": 1
    }
    step0_bytes = output.read_bytes()
    assert capsys.readouterr().out.startswith("GEMMA4_RL_GATE1 {")

    # Steps 2..4 (old_logprob_cadence reuse where old_log_probs == rollout.float() or aliases rollout):
    # must pass cleanly without false crashes or clobbering Step-0 artifact.
    for step in (2, 3, 4):
        step_rollout = ROLLOUT - (0.125 * step)
        reused_actor = step_rollout.float() if step % 2 == 0 else step_rollout
        assert debug_metrics.calculate_debug_metrics(
            _data(rollout=step_rollout, actor=reused_actor, meta_info={"global_steps": step})
        ) == {"upstream": 1}
    assert capsys.readouterr().out == ""
    assert output.read_bytes() == step0_bytes

    # Post-Step-0 batch missing rollout_log_probs or old_log_probs must still fail closed (never false-pass)
    # while leaving the frozen Step-0 artifact untouched.
    for missing_key in ("rollout_log_probs", "old_log_probs"):
        incomplete = _data()
        del incomplete.batch[missing_key]
        with pytest.raises(RuntimeError, match=f"needs batch key {missing_key!r}"):
            debug_metrics.calculate_debug_metrics(incomplete)
    assert output.read_bytes() == step0_bytes
