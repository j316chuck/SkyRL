"""Checks the value target sent through the Tinker model-pass path."""

from contextlib import nullcontext
from types import SimpleNamespace

import pytest
import torch

from skyrl.backends.skyrl_train.workers.chess_value_loss import chess_hl_gauss_loss
from skyrl.backends.skyrl_train.workers.worker import PolicyWorkerBase
from skyrl.backends.skyrl_train_backend import SkyRLTrainBackend
from skyrl.tinker import types
from skyrl.tinker.engine import prepare_model_pass_batch


def test_chess_value_batch_has_unshifted_sequence_and_one_value():
    datum = types.Datum(
        model_input=types.ModelInput(chunks=[types.EncodedTextChunk(tokens=list(range(79)))]),
        loss_fn_inputs=types.LossFnInputs(
            target_tokens=types.TensorData(data=[]),
            weights=types.TensorData(data=[]),
            advantages=types.TensorData(data=[]),
            logprobs=types.TensorData(data=[]),
            values=types.TensorData(data=[0.25]),
        ),
    )
    prepared = prepare_model_pass_batch(
        {"req1": ("model1", types.ForwardBackwardInput(data=[datum], loss_fn="chess_hl_gauss"))}
    )
    backend = SimpleNamespace(_renderer=None, _tokenizer=SimpleNamespace(pad_token_id=0))
    batch = SkyRLTrainBackend._to_training_batch(backend, prepared, role="policy", loss_fn="chess_hl_gauss")

    assert batch["sequences"].tolist() == [list(range(79))]
    assert batch["values"].tolist() == [[0.25]]
    assert batch.metadata["response_length"] == 1


def test_chess_hl_gauss_matches_uniform_reference():
    logits = torch.zeros((2, 128))
    values = torch.tensor([0.0, 1.0])
    torch.testing.assert_close(
        chess_hl_gauss_loss(logits, values),
        torch.full((2,), torch.log(torch.tensor(128.0)).item()),
        rtol=0,
        atol=1e-6,
    )


def test_chess_hl_gauss_rejects_wrong_head():
    with pytest.raises(ValueError, match="128"):
        chess_hl_gauss_loss(torch.zeros((2, 127)), torch.zeros(2))


def test_chess_worker_backpropagates_value_loss(monkeypatch):
    monkeypatch.setattr(torch.cuda, "current_device", lambda: "cpu")
    monkeypatch.setattr(torch, "autocast", lambda **_kwargs: nullcontext())

    class ValueModel(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.logits = torch.nn.Parameter(torch.zeros((2, 128)))

        def forward(self, _sequences, **_kwargs):
            return self.logits

    model = ValueModel()
    strategy = SimpleNamespace(backward=lambda loss, *_args: loss.backward())
    worker = SimpleNamespace(
        model=model,
        strategy=strategy,
        optimizer=object(),
        scheduler=SimpleNamespace(get_last_lr=lambda: [1e-4]),
        mesh_rank=SimpleNamespace(dp_size=2),
    )
    experience = SimpleNamespace(
        to_device=lambda _device: None,
        sequences=torch.zeros((2, 79), dtype=torch.long),
        attention_mask=torch.ones((2, 79), dtype=torch.long),
        values=torch.tensor([[0.0], [1.0]]),
    )

    result = PolicyWorkerBase._forward_backward_micro(
        worker,
        experience,
        microbatch_weight=0.5,
        loss_fn="chess_hl_gauss",
        loss_fn_config={"global_batch_scale": 0.25},
    )
    torch.testing.assert_close(torch.tensor(result["loss"]), torch.log(torch.tensor(128.0)) / 4, rtol=0, atol=1e-6)
    assert model.logits.grad is not None
    expected = torch.autograd.grad(
        chess_hl_gauss_loss(model.logits, experience.values[:, 0]).mean() * 0.125,
        model.logits,
    )[0]
    torch.testing.assert_close(model.logits.grad, expected)
