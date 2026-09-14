"""The objective must actually be able to fit data, not merely be finite.

The 2026-09 reproduction attempt trained 8xH100 for eight hours before the loss
went NaN.  The root cause was that the contrastive term never learned at all:
it sat at ``ln(batch)`` -- the uniform-distribution optimum -- from step 1 at
every world size, while the entailment term drove the embedding radii until the
cone half-apertures collapsed and gradients overflowed.

Every test in the suite passed throughout, because they only asserted that the
loss was finite and that the step counter advanced.  These tests assert that
the objective can *descend*, which is the property that was actually broken.
"""

from __future__ import annotations

import math
from pathlib import Path

import pytest
import torch

from conftest import requires_tokenizer

OVERFIT_STEPS = 200


def _overfit(shard: Path, tmp_path: Path, entail_weight: float) -> dict[str, float]:
    """Repeatedly fit ONE batch of the paper recipe; report contrastive descent.

    This deliberately uses the *paper* config (real CLIP-B/32 text tower) with
    only the vision backbone shrunk.  The 2-layer 64-d fixture tower used by the
    other training tests does **not** reproduce the failure: the defect only
    shows up once the entailment term is strong enough relative to a realistic
    text encoder, which is why the original bug survived the whole suite.
    """
    import yaml

    from hyper3_clip.training.config import RunConfig
    from hyper3_clip.training.trainer import Trainer, build_dataloader

    payload = yaml.safe_load(Path("configs/paper/hyper3_clip_vitb_500k.yaml").read_text(encoding="utf-8"))
    payload["output_dir"] = str(tmp_path)
    payload["model"]["vision_backbone"] = "vit_tiny_patch16_224"
    payload["objective"]["entail_weight"] = entail_weight
    payload["training"].update(
        batch_size=8, amp=False, warmup_steps=1, ckpt_interval=0, log_interval=1,
        total_steps=1, find_unused_parameters=False,
    )
    payload["data"].update(
        tarfiles=[str(shard)], num_workers=0, pin_memory=False, shuffle_buffer=4,
        max_parts=3, deterministic_transforms=True,
    )
    run = RunConfig.from_dict(payload)

    trainer = Trainer(run, device=torch.device("cpu"))
    model = trainer.raw_model
    batch = next(iter(build_dataloader(run, model.tokenizer)))
    batch_size = int(batch["image"].shape[0])
    history = []
    for step in range(OVERFIT_STEPS):
        trainer.optimizer.zero_grad(set_to_none=True)
        losses = model(batch, step=step, return_loss=True)
        losses["loss"].backward()
        trainer.optimizer.step()
        history.append(float(losses["contrastive_global"].detach()))
    return {
        "batch": batch_size,
        "first": history[0],
        # The per-step value is noisy, so judge descent by the best value reached
        # rather than wherever the last step happened to land.  A term that is
        # not learning never leaves ln(B) at all, so its minimum is ln(B).
        "best": min(history),
        "last": history[-1],
        # Steps sitting essentially ON the uniform optimum.  Measured on this
        # fixture: 191/199 with the calibration broken, 6/199 with it correct.
        # The raw spread does NOT separate the two (0.82 vs 4.91, both large),
        # because a pinned term still jumps around during the first few steps.
        "pinned_steps": sum(1 for value in history[1:] if abs(value - math.log(batch_size)) < 0.01),
        "total_steps": len(history) - 1,
        "entailment": float(losses["entailment"].detach()),
    }


@requires_tokenizer
@pytest.mark.slow
def test_contrastive_is_not_pinned_at_the_uniform_optimum(tmp_path: Path, grit_shard: Path) -> None:
    """Under the paper's ``entail_weight`` the contrastive term must stay responsive.

    ``ln(B)`` is what cross-entropy returns when every logit in a row is equal,
    i.e. when the model has learned nothing.  With the entailment calibration
    broken the term sits within ~0.001 of ``ln(B)`` for the whole run -- it is
    pinned, and no amount of further training moves it.  A working objective
    leaves it within a few steps.  The assertion counts how many steps sit on
    the plateau rather than testing any single step's value, because the
    per-step value is noisy and the absolute level reached is not reproducible.
    """
    out = _overfit(grit_shard, tmp_path, entail_weight=0.2)
    uniform = math.log(out["batch"])
    assert out["pinned_steps"] < out["total_steps"] // 4, (
        f"contrastive_global sat within 0.01 of the uniform optimum "
        f"ln({out['batch']})={uniform:.4f} on {out['pinned_steps']}/{out['total_steps']} steps "
        f"(best={out['best']:.4f}). The objective is not training."
    )


@requires_tokenizer
@pytest.mark.slow
def test_entailment_does_not_collapse_the_embeddings(tmp_path: Path, grit_shard: Path) -> None:
    """Entailment must not be driven to ~0 at the expense of the contrastive term.

    Satisfying every cone constraint at once is trivially achievable by
    destroying the angular diversity of the embeddings, which is precisely the
    degenerate optimum that broke the reproduction run.  A healthy run keeps a
    substantial entailment residual (the dev run that produced the paper ends
    at ~245) while the contrastive term falls.  Measured on this fixture: the
    entailment ends at ~0.97 with the calibration broken and ~127 with it
    correct, so the bar sits an order of magnitude clear of both.
    """
    out = _overfit(grit_shard, tmp_path, entail_weight=0.2)
    assert out["entailment"] > 10.0, (
        f"entailment collapsed to {out['entailment']:.4f}; the cone constraints are being "
        "satisfied by degenerate embeddings rather than by learning"
    )
