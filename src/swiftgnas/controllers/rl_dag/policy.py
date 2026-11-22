from __future__ import annotations
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

try:
    import torch
    from torch import nn
    from torch.distributions import Categorical
except ModuleNotFoundError as exc:
    raise ModuleNotFoundError("RLDAGController requires torch") from exc
from swiftgnas.controllers.rl_dag.context import CONTEXT_DIM

ALLOWED_MERGES = ("sum", "concat")


@dataclass(frozen=True, slots=True)
class PolicyState:
    action_embed: torch.Tensor
    h: torch.Tensor
    c: torch.Tensor


class DAGPolicy(nn.Module):
    def __init__(
        self,
        *,
        op_vocab: Sequence[str],
        param_slots: Mapping[tuple[str, str], Sequence[Any]],
        hidden_size: int = 128,
        temperature: float = 5.0,
        tanh_constant: float = 2.5,
    ) -> None:
        super().__init__()
        if not op_vocab:
            raise ValueError("DAGPolicy requires a non-empty op vocab")
        self.op_vocab = tuple(op_vocab)
        self.op_to_idx = {op_name: index for index, op_name in enumerate(self.op_vocab)}
        self.hidden_size = hidden_size
        self.temperature = temperature
        self.tanh_constant = tanh_constant
        self.start_embedding = nn.Embedding(1, hidden_size)
        self.op_embedding = nn.Embedding(len(self.op_vocab), hidden_size)
        self.merge_embedding = nn.Embedding(len(ALLOWED_MERGES), hidden_size)
        self.lstm = nn.LSTMCell(hidden_size + CONTEXT_DIM, hidden_size)
        self.op_head = nn.Linear(hidden_size, len(self.op_vocab))
        self.merge_head = nn.Linear(hidden_size, len(ALLOWED_MERGES))
        self.param_slots: dict[tuple[str, str], tuple[Any, ...]] = {}
        self.param_heads = nn.ModuleDict()
        self.param_embeddings = nn.ModuleDict()
        self._slot_name_map: dict[tuple[str, str], str] = {}
        for op_name, param_name in sorted(param_slots):
            values = tuple(param_slots[op_name, param_name])
            if not values:
                raise ValueError(f"param slot {(op_name, param_name)!r} has empty value space")
            slot_name = self._slot_name(op_name, param_name)
            self.param_slots[op_name, param_name] = values
            self._slot_name_map[op_name, param_name] = slot_name
            self.param_heads[slot_name] = nn.Linear(hidden_size, len(values))
            self.param_embeddings[slot_name] = nn.Embedding(len(values), hidden_size)

    @staticmethod
    def _slot_name(op_name: str, param_name: str) -> str:
        return f"{op_name}__{param_name}".replace("-", "_")

    @property
    def device(self):
        return self.op_head.weight.device

    def initial_state(self) -> PolicyState:
        device = self.device
        action_embed = self.start_embedding(torch.zeros(1, dtype=torch.long, device=device))
        zeros = torch.zeros(1, self.hidden_size, device=device)
        return PolicyState(action_embed=action_embed, h=zeros, c=zeros)

    def step(self, state: PolicyState, context: torch.Tensor) -> PolicyState:
        lstm_input = torch.cat([state.action_embed, context], dim=1)
        h, c = self.lstm(lstm_input, (state.h, state.c))
        return PolicyState(action_embed=state.action_embed, h=h, c=c)

    def sample_op(
        self,
        state: PolicyState,
        context: torch.Tensor,
        allowed_ops: Sequence[str],
        *,
        generator: torch.Generator | None = None,
    ):
        next_state = self.step(state, context)
        allowed_indices = [self.op_to_idx[name] for name in allowed_ops]
        action_idx, log_prob, entropy = self._sample_from_logits(
            self.op_head(next_state.h), allowed_indices=allowed_indices, generator=generator
        )
        op_name = self.op_vocab[action_idx]
        action_embed = self.op_embedding(torch.tensor([action_idx], dtype=torch.long, device=self.device))
        return (op_name, log_prob, entropy, PolicyState(action_embed=action_embed, h=next_state.h, c=next_state.c))

    def evaluate_op(self, state: PolicyState, context: torch.Tensor, allowed_ops: Sequence[str], selected_op: str):
        next_state = self.step(state, context)
        allowed_indices = [self.op_to_idx[name] for name in allowed_ops]
        action_idx = self.op_to_idx[selected_op]
        log_prob, entropy = self._evaluate_from_logits(
            self.op_head(next_state.h), action_idx=action_idx, allowed_indices=allowed_indices
        )
        action_embed = self.op_embedding(torch.tensor([action_idx], dtype=torch.long, device=self.device))
        return (log_prob, entropy, PolicyState(action_embed=action_embed, h=next_state.h, c=next_state.c))

    def sample_param(
        self,
        state: PolicyState,
        context: torch.Tensor,
        *,
        op_name: str,
        param_name: str,
        allowed_values: Sequence[Any] | None = None,
        generator: torch.Generator | None = None,
    ):
        next_state = self.step(state, context)
        slot = (op_name, param_name)
        slot_name = self._slot_name_map[slot]
        allowed_indices = None
        if allowed_values is not None:
            values = self.param_slots[slot]
            invalid = [value for value in allowed_values if value not in values]
            if invalid:
                raise ValueError(f"param slot {slot!r} received invalid allowed values {invalid}")
            allowed_indices = [values.index(value) for value in allowed_values]
        action_idx, log_prob, entropy = self._sample_from_logits(
            self.param_heads[slot_name](next_state.h), allowed_indices=allowed_indices, generator=generator
        )
        value = self.param_slots[slot][action_idx]
        action_embed = self.param_embeddings[slot_name](
            torch.tensor([action_idx], dtype=torch.long, device=self.device)
        )
        return (value, log_prob, entropy, PolicyState(action_embed=action_embed, h=next_state.h, c=next_state.c))

    def evaluate_param(
        self,
        state: PolicyState,
        context: torch.Tensor,
        *,
        op_name: str,
        param_name: str,
        selected_value: Any,
        allowed_values: Sequence[Any] | None = None,
    ):
        next_state = self.step(state, context)
        slot = (op_name, param_name)
        slot_name = self._slot_name_map[slot]
        values = self.param_slots[slot]
        if selected_value not in values:
            raise ValueError(f"param slot {slot!r} received invalid selected value {selected_value!r}")
        allowed_indices = None
        if allowed_values is not None:
            invalid = [value for value in allowed_values if value not in values]
            if invalid:
                raise ValueError(f"param slot {slot!r} received invalid allowed values {invalid}")
            allowed_indices = [values.index(value) for value in allowed_values]
        action_idx = values.index(selected_value)
        log_prob, entropy = self._evaluate_from_logits(
            self.param_heads[slot_name](next_state.h), action_idx=action_idx, allowed_indices=allowed_indices
        )
        action_embed = self.param_embeddings[slot_name](
            torch.tensor([action_idx], dtype=torch.long, device=self.device)
        )
        return (log_prob, entropy, PolicyState(action_embed=action_embed, h=next_state.h, c=next_state.c))

    def sample_merge(
        self,
        state: PolicyState,
        context: torch.Tensor,
        allowed_merges: Sequence[str],
        *,
        generator: torch.Generator | None = None,
    ):
        next_state = self.step(state, context)
        merge_to_idx = {name: index for index, name in enumerate(ALLOWED_MERGES)}
        allowed_indices = [merge_to_idx[name] for name in allowed_merges]
        action_idx, log_prob, entropy = self._sample_from_logits(
            self.merge_head(next_state.h), allowed_indices=allowed_indices, generator=generator
        )
        merge = ALLOWED_MERGES[action_idx]
        action_embed = self.merge_embedding(torch.tensor([action_idx], dtype=torch.long, device=self.device))
        return (merge, log_prob, entropy, PolicyState(action_embed=action_embed, h=next_state.h, c=next_state.c))

    def evaluate_merge(
        self, state: PolicyState, context: torch.Tensor, allowed_merges: Sequence[str], selected_merge: str
    ):
        next_state = self.step(state, context)
        merge_to_idx = {name: index for index, name in enumerate(ALLOWED_MERGES)}
        allowed_indices = [merge_to_idx[name] for name in allowed_merges]
        action_idx = merge_to_idx[selected_merge]
        log_prob, entropy = self._evaluate_from_logits(
            self.merge_head(next_state.h), action_idx=action_idx, allowed_indices=allowed_indices
        )
        action_embed = self.merge_embedding(torch.tensor([action_idx], dtype=torch.long, device=self.device))
        return (log_prob, entropy, PolicyState(action_embed=action_embed, h=next_state.h, c=next_state.c))

    def _scaled_masked_logits(
        self, logits: torch.Tensor, *, allowed_indices: Sequence[int] | None = None
    ) -> torch.Tensor:
        scaled_logits = logits
        if self.temperature > 0:
            scaled_logits = scaled_logits / self.temperature
            scaled_logits = self.tanh_constant * torch.tanh(scaled_logits)
        if allowed_indices is not None:
            if not allowed_indices:
                raise ValueError("masked categorical received an empty allowed action set")
            mask = torch.full_like(scaled_logits, float("-inf"))
            mask[:, list(allowed_indices)] = 0.0
            scaled_logits = scaled_logits + mask
        return scaled_logits

    def _evaluate_from_logits(
        self, logits: torch.Tensor, *, action_idx: int, allowed_indices: Sequence[int] | None = None
    ) -> tuple[torch.Tensor, torch.Tensor]:
        if allowed_indices is not None and action_idx not in allowed_indices:
            raise ValueError(f"frozen action index {action_idx} is outside the masked action set")
        scaled_logits = self._scaled_masked_logits(logits, allowed_indices=allowed_indices)
        dist = Categorical(logits=scaled_logits)
        action = torch.tensor([action_idx], dtype=torch.long, device=logits.device)
        return (dist.log_prob(action), dist.entropy())

    def _sample_from_logits(
        self,
        logits: torch.Tensor,
        *,
        allowed_indices: Sequence[int] | None = None,
        generator: torch.Generator | None = None,
    ):
        scaled_logits = self._scaled_masked_logits(logits, allowed_indices=allowed_indices)
        dist = Categorical(logits=scaled_logits)
        if generator is None:
            action = dist.sample()
        else:
            probabilities = torch.softmax(scaled_logits, dim=-1)
            action = torch.multinomial(probabilities, 1, generator=generator).reshape(-1)
        return (action.item(), dist.log_prob(action), dist.entropy())
