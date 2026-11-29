"""MAGI-2 toy through the DiT trainer loop: finite steps and DCP resume equivalence.

Batches are synthetic, already-embedded packed samples (``magi2`` dummy dataset), fed to
the model by ``tests/train_scripts/train_dit_test.py``, which bypasses the condition model.
"""

import json
import math
import os
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

from scripts.ci.accelerator.launch_plan import LaunchSpec


sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from tools.data_generators import DummyDataset  # noqa: E402


ROOT = Path(__file__).resolve().parents[3]
TOY_CONFIG = "tests/toy_config/magi2_toy/config.json"
TOTAL_STEPS = 6
SAVE_STEPS = 3
_SINGLE_LAUNCH = LaunchSpec(nproc=1)
_FSDP2_LAUNCH = LaunchSpec(nproc=2)
_FSDP2_ARGS = ("--model.accelerator.fsdp_config.fsdp_mode=fsdp2", "--model.accelerator.init_device=meta")
_SINGLE_PROCESS_ARGS = ("--model.accelerator.fsdp_config.fsdp_mode=ddp",)


def _materialize_weights(target_dir: Path) -> None:
    import torch
    from tools.training_utils import make_eager_ops_config

    from veomni.models.auto import build_foundation_model

    torch.manual_seed(0)
    model = build_foundation_model(
        config_path=TOY_CONFIG,
        weights_path=None,
        torch_dtype="float32",
        init_device="cpu",
        ops_implementation=make_eager_ops_config(),
    )
    model.save_pretrained(target_dir)


def _run(nproc: int, output_dir: Path, train_path: str, weights_dir: Path, load_path: Path | None = None) -> dict:
    from veomni.utils.device import get_device_type

    shutil.rmtree(output_dir, ignore_errors=True)
    cmd = [
        sys.executable,
        "-m",
        "torch.distributed.run",
        "--nnodes=1",
        f"--nproc_per_node={nproc}",
        "--standalone",
        "tests/train_scripts/train_dit_test.py",
        f"--model.config_path={TOY_CONFIG}",
        f"--model.model_path={weights_dir}",
        f"--data.train_path={train_path}",
        "--data.max_seq_len=64",
        # Two packed samples per micro-batch on every rank.
        f"--train.global_batch_size={2 * nproc}",
        "--train.micro_batch_size=2",
        f"--train.max_steps={TOTAL_STEPS}",
        "--train.num_train_epochs=1",
        "--train.bsz_warmup_ratio=0",
        "--train.enable_full_determinism=True",
        "--train.checkpoint.manager=dcp",
        f"--train.checkpoint.save_steps={SAVE_STEPS}",
        "--train.checkpoint.save_epochs=0",
        "--train.checkpoint.save_hf_weights=False",
        f"--train.checkpoint.output_dir={output_dir}",
        # FSDP needs world_size > 1; a single process trains through the DDP path on the device.
        *(_FSDP2_ARGS if nproc > 1 else _SINGLE_PROCESS_ARGS),
        "--model.accelerator.gradient_checkpointing.enable=False",
    ]
    if nproc == 1:
        cmd.append(f"--model.accelerator.init_device={get_device_type()}")
    if load_path is not None:
        cmd.append(f"--train.checkpoint.load_path={load_path}")
    env = dict(os.environ, PYTHONPATH=str(ROOT) + os.pathsep + os.environ.get("PYTHONPATH", ""))
    result = subprocess.run(cmd, cwd=ROOT, capture_output=True, text=True, env=env)
    if result.returncode != 0:
        raise AssertionError(f"trainer failed ({result.returncode})\n{result.stdout[-6000:]}\n{result.stderr[-6000:]}")
    return json.loads((output_dir / "log_dict.json").read_text())


def _train_and_resume(tmp_path: Path, nproc: int) -> None:
    import torch

    from veomni.utils.device import get_device_type

    if get_device_type() == "cpu":
        pytest.skip("needs an accelerator: the trainer cannot run on CPU")
    if nproc > 1 and torch.cuda.device_count() < nproc:
        pytest.skip(f"needs {nproc} accelerators")

    dataset = DummyDataset(num_samples=32, seq_len=64, dataset_type="magi2")
    weights_dir = tmp_path / "weights"
    _materialize_weights(weights_dir)

    full = _run(nproc, tmp_path / "full", dataset.save_path, weights_dir)
    assert len(full["loss"]) == TOTAL_STEPS
    assert all(math.isfinite(v) for v in full["loss"] + full["grad_norm"])
    assert all(v > 0 for v in full["grad_norm"])

    checkpoint = tmp_path / "full" / "checkpoints" / f"global_step_{SAVE_STEPS}"
    assert checkpoint.is_dir(), f"no checkpoint at {checkpoint}"
    resumed = _run(nproc, tmp_path / "resumed", dataset.save_path, weights_dir, load_path=checkpoint)

    assert len(resumed["loss"]) == TOTAL_STEPS - SAVE_STEPS
    for key in ("loss", "grad_norm"):
        for step, (want, got) in enumerate(zip(full[key][SAVE_STEPS:], resumed[key]), start=SAVE_STEPS + 1):
            assert math.isclose(want, got, rel_tol=1e-5, abs_tol=1e-6), f"step {step} {key}: {want} vs {got}"


@pytest.mark.launch_plan(provider=_SINGLE_LAUNCH)
def test_magi2_toy_trains_and_resumes_single_process(tmp_path):
    _train_and_resume(tmp_path, nproc=1)


@pytest.mark.launch_plan(provider=_FSDP2_LAUNCH)
def test_magi2_toy_trains_and_resumes_fsdp2(tmp_path):
    _train_and_resume(tmp_path, nproc=2)
