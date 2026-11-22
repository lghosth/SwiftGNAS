from __future__ import annotations
import copy
import hashlib
import json
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from itertools import count
from typing import Any
import torch
from swiftgnas.controllers.base import Proposal
from swiftgnas.controllers.param_search import conditional_param_candidates
from swiftgnas.controllers.rl_dag.context import build_node_contexts
from swiftgnas.controllers.rl_dag.policy import DAGPolicy
from swiftgnas.controllers.rl_dag.spaces import build_action_spaces
from swiftgnas.controllers.rl_dag.telemetry import (
    RLActionTelemetry,
    RLTelemetry,
    RLTelemetryEvent,
    normalize_action_value,
    telemetry_event_to_dict,
)
from swiftgnas.ir.dag import DagSpec, ResolvedDag, ResolvedDagNode
from swiftgnas.ir.dag.per_head import META as SPACE_META
from swiftgnas.ir.dag.per_head import action_params, validate_profile
from swiftgnas.ir.dag.regularization import META, resolve_fixed_node
from swiftgnas.ir.dag.resolver import DAGNodeResolver
from swiftgnas.ir.dag.validator import validate_dag_topology
from swiftgnas.ir.identity import new_proposal_id, structure_fingerprint
from swiftgnas.ir.registry import RegistryData


@dataclass(slots=True)
class PendingPolicyState:
    log_probs: list[torch.Tensor]
    entropies: list[torch.Tensor]
    actions: list[RLActionTelemetry]


def _bank_entry_fingerprint(entry: Mapping[str, ResolvedDagNode]) -> str:
    payload = []
    for nid in sorted(entry):
        node = entry[nid]
        params_items = tuple(sorted((node.params or {}).items()))
        payload.append((nid, node.op_name, params_items, node.merge))
    return hashlib.sha256(json.dumps(payload, default=str, sort_keys=True).encode("utf-8")).hexdigest()


class RLDAGController:
    def __init__(
        self,
        template: DagSpec,
        registry: RegistryData,
        *,
        hidden_size: int = 128,
        temperature: float = 5.0,
        tanh_constant: float = 2.5,
        entropy_weight: float = 0.0001,
        baseline_decay: float = 0.9,
        lr: float = 0.0003,
        seed: int | None = None,
        resolver: DAGNodeResolver | None = None,
        max_resample_attempts: int = 32,
        prefix_bank: list[Mapping[str, ResolvedDagNode]] | None = None,
        hierarchical: bool = False,
        proposal_seed: int | None = None,
    ) -> None:
        validate_profile(template)
        self.template = template
        self.registry = registry
        self.resolver = resolver or DAGNodeResolver(registry)
        self.max_resample_attempts = max_resample_attempts
        self.entropy_weight = entropy_weight
        self.baseline_decay = baseline_decay
        self.baseline = 0.0
        self.telemetry = RLTelemetry()
        self._proposal_ids = count(1)
        self._proposal_counter = 0
        self._pending: dict[str, PendingPolicyState] = {}
        self._telemetry_outbox: dict[str, RLTelemetryEvent] = {}
        self._hierarchical_mode = bool(hierarchical)
        self._proposal_rng: torch.Generator | None = None
        self._hierarchical_suffix_steps = 0
        errors = validate_dag_topology(template, registry, domain=template.domain)
        if errors:
            detail = "\n".join((f"- {error.message}" for error in errors))
            raise ValueError(f"unresolved DAG topology validation failed:\n{detail}")
        self.action_spaces = build_action_spaces(template, registry, domain=template.domain)
        self.node_contexts = build_node_contexts(template)
        if hierarchical:
            with torch.random.fork_rng(devices=[]):
                if seed is not None:
                    torch.manual_seed(int(seed))
                self.policy = DAGPolicy(
                    op_vocab=self.action_spaces.op_vocab,
                    param_slots=self.action_spaces.param_slots,
                    hidden_size=hidden_size,
                    temperature=temperature,
                    tanh_constant=tanh_constant,
                )
        else:
            self.policy = DAGPolicy(
                op_vocab=self.action_spaces.op_vocab,
                param_slots=self.action_spaces.param_slots,
                hidden_size=hidden_size,
                temperature=temperature,
                tanh_constant=tanh_constant,
            )
        self.optimizer = torch.optim.Adam(self.policy.parameters(), lr=lr)
        self._prefix_bank: list[Mapping[str, ResolvedDagNode]] | None = None
        self._bank_action_spaces_cache: dict[int, Any] = {}
        self._bank_fps: list[str] = []
        if prefix_bank is not None:
            self._init_prefix_bank(prefix_bank)
        if seed is not None and (not hierarchical):
            torch.manual_seed(seed)
        if hierarchical:
            self._proposal_rng = torch.Generator(device="cpu")
            self._proposal_rng.manual_seed(int(proposal_seed if proposal_seed is not None else seed or 0))

    @classmethod
    def build_hierarchical(
        cls,
        template: DagSpec,
        registry: RegistryData,
        *,
        seed: int = 0,
        proposal_seed: int | None = None,
        **kwargs: Any,
    ) -> RLDAGController:
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(int(seed))
            controller = cls(
                template,
                registry,
                seed=int(seed),
                hierarchical=True,
                proposal_seed=proposal_seed if proposal_seed is not None else int(seed),
                **kwargs,
            )
        return controller

    def _init_prefix_bank(self, prefix_bank: list[Mapping[str, ResolvedDagNode]]) -> None:
        if not prefix_bank:
            raise ValueError("prefix_bank must be a non-empty list of entries")
        template_node_ids = {n.id for n in self.template.nodes if n.id != self.template.input_node}
        first_keyset = frozenset(prefix_bank[0].keys())
        if META in self.template.metadata and first_keyset != {"gnn1", "act1", "drop1"}:
            raise ValueError("fixed regularization requires a rebuilt bank including drop1")
        bank_fps: list[str] = []
        for bidx, entry in enumerate(prefix_bank):
            if not entry:
                raise ValueError(f"prefix_bank[{bidx}] is empty")
            entry_keyset = frozenset(entry.keys())
            if entry_keyset != first_keyset:
                raise ValueError(
                    f"prefix_bank[{bidx}] keyset {sorted(entry_keyset)} != prefix_bank[0] keyset {sorted(first_keyset)}; all bank entries must cover the same prefix node set (P1-2)."
                )
            unknown = set(entry) - template_node_ids
            if unknown:
                raise ValueError(
                    f"prefix_bank[{bidx}] contains node ids not in template (or is the input node): {sorted(unknown)}"
                )
            for nid, node in entry.items():
                if node.id != nid:
                    raise ValueError(
                        f"prefix_bank[{bidx}][{nid!r}].id ({node.id!r}) != key {nid!r}; the ResolvedDagNode id must match its key (else _resolved_validation_spec crashes, P1-2)."
                    )
            fp = _bank_entry_fingerprint(entry)
            if fp in bank_fps:
                raise ValueError(
                    f"prefix_bank[{bidx}] collides with an earlier entry on prefix fingerprint {fp[:12]}… — two bank entries mapping to the same prefix fp would collapse distinct_prefixes and break the gate B premise (P0-7'). Rebuild the bank with distinct op/params per entry."
                )
            bank_fps.append(fp)
            self._bank_action_spaces_cache[bidx] = self.action_spaces.with_prefix_override(
                entry, template=self.template
            )
        first_override = self._bank_action_spaces_cache[0]
        first_entry = prefix_bank[0]
        has_suffix_policy_action = False
        for node_id in self.template.topological_order():
            if node_id == self.template.input_node:
                continue
            if node_id in first_entry:
                continue
            ops = first_override.node_ops.get(node_id, ())
            if len(ops) > 1:
                has_suffix_policy_action = True
                break
            for op_name in ops:
                for (nid, op, pname), vals in first_override.node_param_values.items():
                    if nid == node_id and op == op_name and (len(vals) > 1):
                        has_suffix_policy_action = True
                        break
            if first_override.node_merges.get(node_id) and len(first_override.node_merges[node_id]) > 1:
                has_suffix_policy_action = True
                break
        if not has_suffix_policy_action:
            raise ValueError(
                "prefix_bank leaves no suffix node with a policy action (all suffix nodes have single-element op/params/merge); _sample_dag would hit 'DAG RL requires at least one policy action'. The template needs at least one suffix node with >1 searchable choice (P1-11')."
            )
        self._prefix_bank = prefix_bank
        self._bank_fps = bank_fps

    def propose(self, count: int = 1, bank_plan: list[int] | None = None) -> list[Proposal]:
        bank_mode = self._prefix_bank is not None
        if bank_mode:
            if bank_plan is None:
                raise ValueError(
                    "prefix_bank is configured but bank_plan is None; call propose(count, bank_plan=[...]) (RLSearchLoop builds it via divmod+round_id rotation)"
                )
            self._validate_bank_plan(count, bank_plan)
        elif bank_plan is not None:
            raise ValueError(
                "bank_plan provided but no prefix_bank configured; pass prefix_bank to the constructor to enable bank mode"
            )
        proposals: list[Proposal] = []
        for i in range(count):
            proposal_id = self._new_proposal_id()
            bank_idx: int | None = None
            if bank_mode:
                bank_idx = bank_plan[i]
                override_as = self._bank_action_spaces_cache[bank_idx]
                prefix_nodes = self._prefix_bank[bank_idx]
                resolved, log_probs, entropies, actions = self._sample_valid_dag(
                    action_spaces=override_as, prefix_nodes=prefix_nodes
                )
            else:
                resolved, log_probs, entropies, actions = self._sample_valid_dag()
            self._pending[proposal_id] = PendingPolicyState(log_probs=log_probs, entropies=entropies, actions=actions)
            metadata: dict[str, Any] = {"controller": "dag-rl"}
            if bank_idx is not None:
                metadata["bank_idx"] = bank_idx
            proposals.append(
                Proposal(
                    dag=resolved,
                    proposal_id=proposal_id,
                    fingerprint=structure_fingerprint(resolved),
                    metadata=metadata,
                )
            )
        return proposals

    def _new_proposal_id(self) -> str:
        self._proposal_counter += 1
        self._proposal_ids = count(self._proposal_counter + 1)
        return new_proposal_id("dag-rl", self._proposal_counter)

    @property
    def committed_proposal_counter(self) -> int:
        return self._proposal_counter

    def propose_hierarchical(
        self,
        *,
        bank_idx: int,
        bank_entry: Any,
        round_id: int,
        planned_slot: int,
        policy_version: int,
        policy_seed: int,
        model_seed: int,
        data_seed: int,
        raw_draw_budget: int = 32,
        duplicate_structure_digests: Iterable[str] = (),
    ) -> tuple[list[Proposal], tuple[dict[str, Any], ...]]:
        if self._prefix_bank is None:
            raise ValueError("hierarchical proposal generation requires a configured prefix bank")
        if bank_idx < 0 or bank_idx >= len(self._prefix_bank):
            raise ValueError(f"hierarchical bank_idx {bank_idx} is out of range")
        if raw_draw_budget != 32:
            raise ValueError("hierarchical proposal generation freezes raw_draw_budget=32")
        generator = self._proposal_rng
        if generator is None:
            generator = torch.Generator(device="cpu")
            generator.manual_seed(int(policy_seed))
            self._proposal_rng = generator
        duplicate_set = set((str(value) for value in duplicate_structure_digests))
        attempts: list[dict[str, Any]] = []
        action_spaces = self._bank_action_spaces_cache[bank_idx]
        prefix_nodes = self._prefix_bank[bank_idx]
        for draw_index in range(1, raw_draw_budget + 1):
            try:
                resolved, log_probs, entropies, actions = self._sample_dag(
                    action_spaces=action_spaces, prefix_nodes=prefix_nodes, generator=generator
                )
                errors = validate_dag_topology(
                    self._resolved_validation_spec(resolved), self.registry, domain=self.template.domain
                )
            except Exception as exc:
                attempts.append(
                    {"planned_slot": planned_slot, "draw_index": draw_index, "status": "invalid", "reason": str(exc)}
                )
                continue
            if errors:
                attempts.append(
                    {
                        "planned_slot": planned_slot,
                        "draw_index": draw_index,
                        "status": "invalid",
                        "reason": "; ".join((error.message for error in errors)),
                    }
                )
                continue
            structure = structure_fingerprint(resolved)
            if structure in duplicate_set:
                attempts.append(
                    {
                        "planned_slot": planned_slot,
                        "draw_index": draw_index,
                        "status": "duplicate",
                        "reason": "duplicate_structure",
                        "structure_digest": structure,
                    }
                )
                continue
            proposal_id = self._new_proposal_id()
            action_payload = [
                {
                    "node_id": action.node_id,
                    "kind": action.kind,
                    "name": action.name,
                    "value": action.value,
                    "log_prob": action.log_prob,
                    "entropy": action.entropy,
                }
                for action in actions
            ]
            action_digest = hashlib.sha256(
                json.dumps(action_payload, sort_keys=True, separators=(",", ":"), default=str).encode("utf-8")
            ).hexdigest()
            metadata: dict[str, Any] = {
                "controller": "dag-rl-hierarchical",
                "bank_idx": bank_idx,
                "round_id": int(round_id),
                "planned_slot": int(planned_slot),
                "policy_version": int(policy_version),
                "policy_seed": int(policy_seed),
                "model_seed": int(model_seed),
                "data_seed": int(data_seed),
                "runtime_prefix_fingerprint": str(bank_entry.runtime_prefix_fingerprint),
                "action_digest": action_digest,
                "suffix_actions": action_payload,
            }
            self._pending[proposal_id] = PendingPolicyState(log_probs=log_probs, entropies=entropies, actions=actions)
            proposal = Proposal(dag=resolved, proposal_id=proposal_id, fingerprint=structure, metadata=metadata)
            attempts.append(
                {
                    "planned_slot": planned_slot,
                    "draw_index": draw_index,
                    "status": "accepted",
                    "proposal_id": proposal_id,
                    "structure_digest": structure,
                }
            )
            return ([proposal], tuple(attempts))
        raise ValueError(
            f"hierarchical slot {planned_slot} exhausted the combined 32 raw-draw budget without a valid proposal"
        )

    def materialize_frozen_hierarchical_action(
        self,
        *,
        bank_idx: int,
        bank_entry: Any,
        resolved_dag: ResolvedDag,
        round_id: int,
        planned_slot: int,
        policy_version: int,
        policy_seed: int,
        model_seed: int,
        data_seed: int,
        expected_structure_digest: str | None = None,
        expected_action_digest: str | None = None,
        replay_only: bool = False,
        production: bool = False,
        system_profile: str | None = None,
    ) -> Proposal:
        if replay_only is not True:
            raise ValueError("frozen hierarchical action materialization requires replay_only=True")
        if production or system_profile is not None:
            raise ValueError("frozen hierarchical action materialization rejects production/system profiles")
        if not self._hierarchical_mode or self._prefix_bank is None:
            raise ValueError("frozen hierarchical action materialization requires hierarchical mode")
        if bank_idx < 0 or bank_idx >= len(self._prefix_bank):
            raise ValueError(f"hierarchical bank_idx {bank_idx} is out of range")
        if bank_entry.runtime_prefix_fingerprint != _bank_entry_fingerprint(self._prefix_bank[bank_idx]):
            from swiftgnas.search.probe import runtime_prefix_identity

            prefix_fp, _, _ = runtime_prefix_identity(resolved_dag, prefix_depth=1)
            if prefix_fp != bank_entry.runtime_prefix_fingerprint:
                raise ValueError("frozen action bank/runtime prefix identity mismatch")
        errors = validate_dag_topology(
            self._resolved_validation_spec(resolved_dag), self.registry, domain=self.template.domain
        )
        if errors:
            raise ValueError("frozen action DAG is invalid: " + "; ".join((error.message for error in errors)))
        spaces = self._bank_action_spaces_cache[bank_idx]
        prefix_nodes = self._prefix_bank[bank_idx]
        resolved_by_id = {node.id: node for node in resolved_dag.nodes}
        state = self.policy.initial_state()
        log_probs: list[torch.Tensor] = []
        entropies: list[torch.Tensor] = []
        actions: list[RLActionTelemetry] = []
        for node_id in self.template.topological_order():
            if node_id == self.template.input_node:
                continue
            resolved = resolved_by_id[node_id]
            fixed = resolve_fixed_node(self.template, self.template.node_by_id(node_id), self.resolver)
            if fixed is not None:
                if resolved != fixed:
                    raise ValueError("frozen proposal changed fixed regularization")
                continue
            if node_id in prefix_nodes:
                if resolved != prefix_nodes[node_id]:
                    raise ValueError(f"frozen proposal prefix node {node_id!r} differs from controller bank")
                continue
            context = self._context_tensor(node_id)
            allowed_ops = spaces.node_ops[node_id]
            if resolved.op_name not in allowed_ops:
                raise ValueError(f"frozen op {resolved.op_name!r} is outside the action space for {node_id!r}")
            if len(allowed_ops) > 1:
                log_prob, entropy, state = self.policy.evaluate_op(state, context, allowed_ops, resolved.op_name)
                log_probs.append(log_prob)
                entropies.append(entropy)
                actions.append(_action_telemetry(node_id, "op", "op", resolved.op_name, log_prob, entropy))
            op_def = self.registry.get_by_name(resolved.op_name, domain=self.template.domain)
            semantic_params = action_params(self.template.node_by_id(node_id), resolved.op_name, resolved.params)
            for param_name in op_def.searchable_params():
                if param_name not in semantic_params:
                    raise ValueError(f"frozen proposal is missing parameter {node_id}.{param_name}")
                allowed_values = spaces.node_param_values[node_id, resolved.op_name, param_name]
                allowed_values = conditional_param_candidates(
                    op_def, param_name=param_name, values=allowed_values, sampled_params=semantic_params
                )
                value = semantic_params[param_name]
                if value not in allowed_values:
                    raise ValueError(
                        f"frozen parameter {node_id}.{param_name}={value!r} is outside the conditional action mask (legal={list(allowed_values)})"
                    )
                log_prob, entropy, state = self.policy.evaluate_param(
                    state,
                    context,
                    op_name=resolved.op_name,
                    param_name=param_name,
                    selected_value=value,
                    allowed_values=allowed_values,
                )
                log_probs.append(log_prob)
                entropies.append(entropy)
                if len(allowed_values) > 1:
                    actions.append(_action_telemetry(node_id, "param", param_name, value, log_prob, entropy))
            if node_id in spaces.node_merges:
                allowed_merges = spaces.node_merges[node_id]
                if resolved.merge not in allowed_merges:
                    raise ValueError(f"frozen merge {resolved.merge!r} is outside the action space for {node_id!r}")
                if len(allowed_merges) > 1:
                    log_prob, entropy, state = self.policy.evaluate_merge(
                        state, context, allowed_merges, resolved.merge
                    )
                    log_probs.append(log_prob)
                    entropies.append(entropy)
                    actions.append(_action_telemetry(node_id, "merge", "merge", resolved.merge, log_prob, entropy))
        if not log_probs:
            raise ValueError("frozen hierarchical action has no suffix policy actions")
        structure = structure_fingerprint(resolved_dag)
        action_payload = [
            {
                "node_id": action.node_id,
                "kind": action.kind,
                "name": action.name,
                "value": action.value,
                "log_prob": action.log_prob,
                "entropy": action.entropy,
            }
            for action in actions
        ]
        evaluated_action_digest = hashlib.sha256(
            json.dumps(action_payload, sort_keys=True, separators=(",", ":"), default=str).encode("utf-8")
        ).hexdigest()
        resolved_action_payload = [
            {"node_id": node.id, "op_name": node.op_name, "params": dict(node.params), "merge": node.merge}
            for node in resolved_dag.nodes
            if node.id not in prefix_nodes
        ]
        action_digest = hashlib.sha256(
            json.dumps(
                {
                    "runtime_prefix_fingerprint": bank_entry.runtime_prefix_fingerprint,
                    "resolved_suffix_actions": resolved_action_payload,
                },
                sort_keys=True,
                separators=(",", ":"),
                default=str,
            ).encode("utf-8")
        ).hexdigest()
        if expected_structure_digest is not None and structure != expected_structure_digest:
            raise ValueError("frozen action structure digest mismatch")
        if expected_action_digest is not None and action_digest != expected_action_digest:
            raise ValueError("frozen action digest mismatch")
        proposal_id = f"phase4-r{int(round_id):03d}-p{int(planned_slot):03d}"
        if proposal_id in self._pending:
            raise ValueError(f"frozen replay proposal_id collision: {proposal_id}")
        self._pending[proposal_id] = PendingPolicyState(log_probs=log_probs, entropies=entropies, actions=actions)
        return Proposal(
            dag=resolved_dag,
            proposal_id=proposal_id,
            fingerprint=structure,
            metadata={
                "controller": "dag-rl-hierarchical-replay",
                "bank_idx": bank_idx,
                "round_id": int(round_id),
                "planned_slot": int(planned_slot),
                "policy_version": int(policy_version),
                "policy_seed": int(policy_seed),
                "model_seed": int(model_seed),
                "data_seed": int(data_seed),
                "runtime_prefix_fingerprint": str(bank_entry.runtime_prefix_fingerprint),
                "action_digest": action_digest,
                "evaluated_action_digest": evaluated_action_digest,
                "suffix_actions": action_payload,
                "suffix_log_probs": tuple(log_probs),
                "suffix_entropies": tuple(entropies),
                "replay_only": True,
            },
        )

    def _validate_bank_plan(self, count: int, bank_plan: list[int]) -> None:
        bank_size = len(self._prefix_bank)
        if bank_size <= 0:
            raise ValueError(f"bank_size must be > 0, got {bank_size}")
        if len(bank_plan) != count:
            raise ValueError(
                f"len(bank_plan)={len(bank_plan)} != count={count}; bank_plan must have one entry per proposal"
            )
        if count < bank_size:
            raise ValueError(f"count ({count}) < bank_size ({bank_size}); cannot cover every bank entry at least once")
        bad = [(i, x) for i, x in enumerate(bank_plan) if not isinstance(x, int) or x < 0 or x >= bank_size]
        if bad:
            raise ValueError(
                f"bank_plan contains non-int or out-of-range elements (bank_size={bank_size}): {bad[:5]}{('…' if len(bad) > 5 else '')}"
            )
        if set(bank_plan) != set(range(bank_size)):
            missing = set(range(bank_size)) - set(bank_plan)
            raise ValueError(
                f"bank_plan does not cover every bank entry; missing: {sorted(missing)} (bank_size={bank_size})"
            )

    def observe(self, results: list[Any]) -> None:
        assert all((_result_success(result) for result in results)), (
            "RLDAGController.observe() must only receive SUCCESS results"
        )
        if not results:
            return
        losses: list[torch.Tensor] = []
        for result in results:
            proposal_id = _require_proposal_id(result)
            pending = self._pending.pop(proposal_id, None)
            if pending is None or not pending.log_probs:
                raise ValueError(f"RLDAGController.observe missing pending state for proposal_id={proposal_id}")
            reward = _result_reward(result)
            baseline_before = self.baseline
            self.baseline = self.baseline_decay * self.baseline + (1 - self.baseline_decay) * reward
            baseline_after = self.baseline
            advantage = reward - baseline_after
            log_prob_sum = torch.stack(pending.log_probs).sum()
            entropy_sum = (
                torch.stack(pending.entropies).sum()
                if pending.entropies
                else torch.tensor(0.0, device=log_prob_sum.device)
            )
            loss = -(log_prob_sum * advantage + self.entropy_weight * entropy_sum)
            losses.append(loss)
            event = RLTelemetryEvent(
                proposal_id=proposal_id,
                reward=reward,
                baseline_before=baseline_before,
                baseline_after=baseline_after,
                advantage=advantage,
                loss=float(loss.detach().cpu()),
                entropy=float(entropy_sum.detach().cpu()),
                log_prob_sum=float(log_prob_sum.detach().cpu()),
                num_sampled_actions=len(pending.actions),
                actions=tuple(pending.actions),
            )
            self.telemetry.record(event)
            self._telemetry_outbox[proposal_id] = event
        if losses:
            total_loss = torch.stack(losses).mean()
            self.optimizer.zero_grad()
            total_loss.backward()
            self.optimizer.step()

    def forget(self, proposal_ids: Iterable[str]) -> None:
        for proposal_id in proposal_ids:
            self._pending.pop(proposal_id, None)
            self._telemetry_outbox.pop(proposal_id, None)

    @property
    def prefix_bank(self) -> list[Mapping[str, ResolvedDagNode]] | None:
        return self._prefix_bank

    @property
    def bank_size(self) -> int:
        return len(self._prefix_bank) if self._prefix_bank is not None else 0

    def drain_telemetry(self, proposal_ids: Iterable[str]) -> dict[str, dict[str, Any]]:
        drained: dict[str, dict[str, Any]] = {}
        for proposal_id in proposal_ids:
            event = self._telemetry_outbox.pop(proposal_id, None)
            if event is not None:
                drained[proposal_id] = telemetry_event_to_dict(event)
        return drained

    def proposal_rng_state(self) -> list[int] | None:
        if self._proposal_rng is None:
            return None
        return [int(item) for item in self._proposal_rng.get_state().tolist()]

    def snapshot_hierarchical_state(self) -> dict[str, Any]:
        return {
            **({META: dict(self.template.metadata[META])} if META in self.template.metadata else {}),
            **({SPACE_META: self.template.metadata[SPACE_META]} if SPACE_META in self.template.metadata else {}),
            "proposal_counter": self._proposal_counter,
            "proposal_rng_state": None if self._proposal_rng is None else self._proposal_rng.get_state().clone(),
            "torch_rng_state": torch.random.get_rng_state().clone(),
            "policy": copy.deepcopy(self.policy.state_dict()),
            "optimizer": copy.deepcopy(self.optimizer.state_dict()),
            "baseline": self.baseline,
            "pending": copy.deepcopy(self._pending),
            "telemetry_outbox": copy.deepcopy(self._telemetry_outbox),
            "telemetry_events": copy.deepcopy(self.telemetry.events),
            "hierarchical_suffix_steps": self._hierarchical_suffix_steps,
        }

    def restore_hierarchical_state(self, snapshot: Mapping[str, Any]) -> None:
        if snapshot.get(SPACE_META) != self.template.metadata.get(SPACE_META):
            raise ValueError("controller checkpoint common space mismatch")
        if snapshot.get(META) != self.template.metadata.get(META):
            raise ValueError("controller checkpoint regularization profile mismatch")
        self._proposal_counter = int(snapshot["proposal_counter"])
        self._proposal_ids = count(self._proposal_counter + 1)
        if snapshot.get("proposal_rng_state") is not None:
            if self._proposal_rng is None:
                self._proposal_rng = torch.Generator(device="cpu")
            self._proposal_rng.set_state(snapshot["proposal_rng_state"].clone())
        torch.random.set_rng_state(snapshot["torch_rng_state"].clone())
        self.policy.load_state_dict(copy.deepcopy(snapshot["policy"]))
        self.optimizer.load_state_dict(copy.deepcopy(snapshot["optimizer"]))
        self.baseline = float(snapshot["baseline"])
        self._pending = copy.deepcopy(snapshot["pending"])
        self._telemetry_outbox = copy.deepcopy(snapshot["telemetry_outbox"])
        self.telemetry.events = copy.deepcopy(snapshot["telemetry_events"])
        self._hierarchical_suffix_steps = int(snapshot.get("hierarchical_suffix_steps", 0))

    @property
    def hierarchical_suffix_steps(self) -> int:
        return self._hierarchical_suffix_steps

    def dispose_hierarchical_proposal_graph(self, proposal_id: str) -> None:
        pending = self._pending.get(proposal_id)
        if pending is None:
            return
        self._pending[proposal_id] = PendingPolicyState(
            log_probs=[value.detach().clone() for value in pending.log_probs],
            entropies=[value.detach().clone() for value in pending.entropies],
            actions=pending.actions,
        )

    def recompute_hierarchical_log_probs(self, prepared: Any) -> tuple[torch.Tensor, ...]:
        if prepared.proposal.dag.template.metadata.get(SPACE_META) != self.template.metadata.get(SPACE_META):
            raise ValueError("frozen proposal common space mismatch")
        if prepared.proposal.dag.template.metadata.get(META) != self.template.metadata.get(META):
            raise ValueError("frozen proposal regularization profile mismatch")
        bank_idx = int(prepared.bank_idx)
        if self._prefix_bank is None or bank_idx < 0 or bank_idx >= len(self._prefix_bank):
            raise ValueError(f"cannot replay hierarchical proposal for bank_idx={bank_idx}")
        spaces = self._bank_action_spaces_cache[bank_idx]
        prefix_nodes = self._prefix_bank[bank_idx]
        resolved_by_id = {node.id: node for node in prepared.proposal.dag.nodes}
        state = self.policy.initial_state()
        log_probs: list[torch.Tensor] = []
        for node_id in self.template.topological_order():
            if node_id == self.template.input_node:
                continue
            resolved = resolved_by_id[node_id]
            fixed = resolve_fixed_node(self.template, self.template.node_by_id(node_id), self.resolver)
            if fixed is not None:
                if resolved != fixed:
                    raise ValueError("frozen proposal changed fixed regularization")
                continue
            if node_id in prefix_nodes:
                if resolved != prefix_nodes[node_id]:
                    raise ValueError(f"frozen proposal prefix node {node_id!r} differs from controller bank")
                continue
            context = self._context_tensor(node_id)
            allowed_ops = spaces.node_ops[node_id]
            if resolved.op_name not in allowed_ops:
                raise ValueError(f"frozen op {resolved.op_name!r} is outside the action space for {node_id!r}")
            if len(allowed_ops) > 1:
                log_prob, _, state = self.policy.evaluate_op(state, context, allowed_ops, resolved.op_name)
                log_probs.append(log_prob)
            op_def = self.registry.get_by_name(resolved.op_name, domain=self.template.domain)
            semantic_params = action_params(self.template.node_by_id(node_id), resolved.op_name, resolved.params)
            for param_name in op_def.searchable_params():
                allowed_values = spaces.node_param_values[node_id, resolved.op_name, param_name]
                allowed_values = conditional_param_candidates(
                    op_def, param_name=param_name, values=allowed_values, sampled_params=semantic_params
                )
                if param_name not in semantic_params:
                    raise ValueError(f"frozen proposal is missing parameter {node_id}.{param_name}")
                if semantic_params[param_name] not in allowed_values:
                    raise ValueError(
                        f"frozen parameter {node_id}.{param_name}={semantic_params[param_name]!r} is outside the conditional action mask (legal={list(allowed_values)})"
                    )
                log_prob, _, state = self.policy.evaluate_param(
                    state,
                    context,
                    op_name=resolved.op_name,
                    param_name=param_name,
                    selected_value=semantic_params[param_name],
                    allowed_values=allowed_values,
                )
                log_probs.append(log_prob)
            if node_id in spaces.node_merges:
                allowed_merges = spaces.node_merges[node_id]
                if resolved.merge not in allowed_merges:
                    raise ValueError(f"frozen merge {resolved.merge!r} is outside the action space for {node_id!r}")
                if len(allowed_merges) > 1:
                    log_prob, _, state = self.policy.evaluate_merge(state, context, allowed_merges, resolved.merge)
                    log_probs.append(log_prob)
        recorded = tuple(prepared.suffix_log_probs)
        if len(recorded) != len(log_probs):
            raise ValueError(
                f"recomputed suffix action count differs for {prepared.proposal_id}: recorded={len(recorded)} actual={len(log_probs)}"
            )
        for actual, frozen in zip(log_probs, recorded, strict=True):
            if not torch.isclose(
                actual.detach(), frozen.detach().to(device=actual.device, dtype=actual.dtype), rtol=1e-05, atol=1e-05
            ).all():
                raise ValueError(f"recomputed suffix log-probability differs for {prepared.proposal_id}")
        return tuple(log_probs)

    @staticmethod
    def _prepare_controller_gradients(
        loss: torch.Tensor, parameters: tuple[torch.nn.Parameter, ...]
    ) -> tuple[tuple[torch.Tensor, ...], float]:
        if not isinstance(loss, torch.Tensor) or loss.numel() != 1 or (not loss.requires_grad):
            raise ValueError("hierarchical suffix loss must be a scalar tensor requiring gradients")
        if not bool(torch.isfinite(loss.detach()).all()):
            raise ValueError("hierarchical suffix loss must be finite")
        raw = torch.autograd.grad(loss, parameters, allow_unused=True, retain_graph=False)
        gradients: list[torch.Tensor] = []
        for parameter, gradient in zip(parameters, raw, strict=True):
            value = torch.zeros_like(parameter) if gradient is None else gradient
            if not bool(torch.isfinite(value.detach()).all()):
                raise ValueError("hierarchical suffix gradients must be finite")
            gradients.append(value.detach().clone())
        squared_norm = sum((float(torch.sum(value.detach().double() ** 2)) for value in gradients))
        norm = squared_norm**0.5
        scale = min(1.0, 5.0 / (norm + 1e-12))
        return (tuple((value.mul(scale) for value in gradients)), norm)

    def prepare_hierarchical_feedback(
        self,
        *,
        prepared: Any,
        outcomes: Sequence[Any],
        rewards: Any,
        baseline_before: float,
        numerical_failure_protocol: str | None = None,
    ) -> dict[str, Any] | None:
        outcomes_by_id = {str(outcome.proposal_id): outcome for outcome in outcomes}
        candidate_rewards = rewards.candidate_rewards
        terms_by_bank: dict[int, list[torch.Tensor]] = {}
        eligible_ids: list[str] = []
        for item in prepared.proposals:
            if outcomes_by_id.get(item.proposal_id) is None:
                raise ValueError(f"missing typed outcome for {item.proposal_id}")
            reward = candidate_rewards.get(item.proposal_id)
            if reward is None:
                continue
            log_probs = self.recompute_hierarchical_log_probs(item)
            if not log_probs:
                raise ValueError(f"frozen proposal has no suffix policy actions for {item.proposal_id}")
            log_prob_sum = torch.stack(log_probs).sum()
            advantage = float(rewards.suffix_advantages[item.proposal_id])
            terms_by_bank.setdefault(item.bank_idx, []).append(-advantage * log_prob_sum)
            eligible_ids.append(item.proposal_id)
        if not terms_by_bank:
            if numerical_failure_protocol is not None:
                return None
            raise ValueError("typed hierarchical round has no eligible suffix feedback")
        prefix_losses = [torch.stack(terms).mean() for _, terms in sorted(terms_by_bank.items())]
        loss = torch.stack(prefix_losses).mean()
        parameters = tuple(self.policy.parameters())
        gradients, norm = self._prepare_controller_gradients(loss, parameters)
        return {
            "gradients": gradients,
            "loss": float(loss.detach()),
            "grad_norm": norm,
            "proposal_ids": tuple(eligible_ids),
            "all_proposal_ids": tuple((item.proposal_id for item in prepared.proposals)),
            "baseline_before": float(baseline_before),
            "candidate_rewards": dict(rewards.candidate_rewards),
        }

    def apply_prepared_hierarchical_feedback(self, token: Mapping[str, Any]) -> dict[str, Any]:
        parameters = tuple(self.policy.parameters())
        optimizer_state = copy.deepcopy(self.optimizer.state_dict())
        snapshots = [parameter.detach().clone() for parameter in parameters]
        try:
            self.optimizer.zero_grad(set_to_none=True)
            for parameter, gradient in zip(parameters, token["gradients"], strict=True):
                parameter.grad = gradient.to(device=parameter.device, dtype=parameter.dtype)
            self.optimizer.step()
        except Exception:
            with torch.no_grad():
                for parameter, snapshot in zip(parameters, snapshots, strict=True):
                    parameter.copy_(snapshot)
            self.optimizer.load_state_dict(optimizer_state)
            self.optimizer.zero_grad(set_to_none=True)
            raise
        for proposal_id in token["all_proposal_ids"]:
            self._pending.pop(proposal_id, None)
            self._telemetry_outbox.pop(proposal_id, None)
        self._hierarchical_suffix_steps += 1
        return {
            "step": True,
            "loss": token["loss"],
            "grad_norm": token["grad_norm"],
            "proposal_ids": token["all_proposal_ids"],
        }

    def forget_hierarchical_proposals(self, proposal_ids: Iterable[str]) -> dict[str, Any]:
        ids = tuple((str(value) for value in proposal_ids))
        for proposal_id in ids:
            self._pending.pop(proposal_id, None)
            self._telemetry_outbox.pop(proposal_id, None)
        return {"step": False, "proposal_ids": ids}

    def tensor_checkpoint_payload(self) -> dict[str, Any]:
        return {
            **({META: dict(self.template.metadata[META])} if META in self.template.metadata else {}),
            **({SPACE_META: self.template.metadata[SPACE_META]} if SPACE_META in self.template.metadata else {}),
            "policy": copy.deepcopy(self.policy.state_dict()),
            "optimizer": copy.deepcopy(self.optimizer.state_dict()),
            "baseline": self.baseline,
            "proposal_counter": self._proposal_counter,
            "proposal_rng_state": None if self._proposal_rng is None else self._proposal_rng.get_state().clone(),
            "hierarchical_suffix_steps": self._hierarchical_suffix_steps,
        }

    def restore_checkpoint(
        self, state_payload: Mapping[str, Any], tensor_payload: Mapping[str, Any] | None = None
    ) -> None:
        tensor = dict(tensor_payload or {})
        if tensor.get(SPACE_META) != self.template.metadata.get(SPACE_META):
            raise ValueError("controller checkpoint common space mismatch")
        if tensor.get(META) != self.template.metadata.get(META):
            raise ValueError("controller checkpoint regularization profile mismatch")
        if tensor.get("policy") is not None:
            self.policy.load_state_dict(copy.deepcopy(tensor["policy"]))
        if tensor.get("optimizer") is not None:
            self.optimizer.load_state_dict(copy.deepcopy(tensor["optimizer"]))
        self.baseline = float(tensor.get("baseline", state_payload.get("baseline", 0.0)))
        self._proposal_counter = int(tensor.get("proposal_counter", state_payload.get("committed_proposal_counter", 0)))
        self._proposal_ids = count(self._proposal_counter + 1)
        proposal_rng_state = tensor.get("proposal_rng_state")
        if proposal_rng_state is not None:
            if self._proposal_rng is None:
                self._proposal_rng = torch.Generator(device="cpu")
            self._proposal_rng.set_state(proposal_rng_state.clone())
        self._pending.clear()
        self._telemetry_outbox.clear()
        self._hierarchical_suffix_steps = int(tensor.get("hierarchical_suffix_steps", 0))

    def _sample_valid_dag(
        self,
        action_spaces: Any = None,
        prefix_nodes: Mapping[str, ResolvedDagNode] | None = None,
        *,
        generator: torch.Generator | None = None,
    ) -> tuple[ResolvedDag, list[torch.Tensor], list[torch.Tensor], list[RLActionTelemetry]]:
        last_errors = None
        for _ in range(self.max_resample_attempts):
            resolved, log_probs, entropies, actions = self._sample_dag(
                action_spaces=action_spaces, prefix_nodes=prefix_nodes, generator=generator
            )
            errors = validate_dag_topology(
                self._resolved_validation_spec(resolved), self.registry, domain=self.template.domain
            )
            if not errors:
                return (resolved, log_probs, entropies, actions)
            last_errors = errors
        detail = "\n".join((f"- {error.message}" for error in last_errors or []))
        raise ValueError(f"RLDAGController could not sample a valid DAG:\n{detail}")

    def _sample_dag(
        self,
        *,
        action_spaces: Any = None,
        prefix_nodes: Mapping[str, ResolvedDagNode] | None = None,
        generator: torch.Generator | None = None,
    ) -> tuple[ResolvedDag, list[torch.Tensor], list[torch.Tensor], list[RLActionTelemetry]]:
        spaces = action_spaces if action_spaces is not None else self.action_spaces
        state = self.policy.initial_state()
        log_probs: list[torch.Tensor] = []
        entropies: list[torch.Tensor] = []
        actions: list[RLActionTelemetry] = []
        resolved_nodes: list[ResolvedDagNode] = []
        for node_id in self.template.topological_order():
            if node_id == self.template.input_node:
                continue
            node = self.template.node_by_id(node_id)
            fixed = resolve_fixed_node(self.template, node, self.resolver)
            if fixed is not None:
                if prefix_nodes is not None and node_id in prefix_nodes and (prefix_nodes[node_id] != fixed):
                    raise ValueError("bank fixed dropout differs from effective template")
                resolved_nodes.append(fixed)
                continue
            if prefix_nodes is not None and node_id in prefix_nodes:
                bank_node = prefix_nodes[node_id]
                resolved_nodes.append(bank_node)
                continue
            context = self._context_tensor(node_id)
            allowed_ops = spaces.node_ops[node_id]
            if len(allowed_ops) == 1:
                op_name = allowed_ops[0]
            else:
                op_name, log_prob, entropy, state = self.policy.sample_op(
                    state, context, allowed_ops, generator=generator
                )
                log_probs.append(log_prob)
                entropies.append(entropy)
                actions.append(_action_telemetry(node_id, "op", "op", op_name, log_prob, entropy))
            op_def = self.registry.get_by_name(op_name, domain=self.template.domain)
            sampled_params: dict[str, Any] = {}
            param_order = self._conditional_param_order(op_def.searchable_params())
            for param_name in param_order:
                allowed_values = spaces.node_param_values[node_id, op_name, param_name]
                allowed_values = conditional_param_candidates(
                    op_def, param_name=param_name, values=allowed_values, sampled_params=sampled_params
                )
                value, log_prob, entropy, state = self.policy.sample_param(
                    state,
                    context,
                    op_name=op_name,
                    param_name=param_name,
                    allowed_values=allowed_values,
                    generator=generator,
                )
                sampled_params[param_name] = value
                log_probs.append(log_prob)
                entropies.append(entropy)
                if len(allowed_values) > 1:
                    actions.append(_action_telemetry(node_id, "param", param_name, value, log_prob, entropy))
            merge = None
            if node_id in spaces.node_merges:
                merge_candidates = spaces.node_merges[node_id]
                if len(merge_candidates) == 1:
                    merge = merge_candidates[0]
                else:
                    merge, log_prob, entropy, state = self.policy.sample_merge(
                        state, context, merge_candidates, generator=generator
                    )
                    log_probs.append(log_prob)
                    entropies.append(entropy)
                    actions.append(_action_telemetry(node_id, "merge", "merge", merge, log_prob, entropy))
            resolved_nodes.append(
                self.resolver.resolve_node(
                    node,
                    op_name=op_name,
                    config=sampled_params,
                    merge=merge,
                    input_count=len(self.template.predecessors(node_id)),
                    domain=self.template.domain,
                )
            )
        if not log_probs:
            raise ValueError("DAG RL requires at least one policy action")
        return (ResolvedDag(template=self.template, nodes=tuple(resolved_nodes)), log_probs, entropies, actions)

    @staticmethod
    def _conditional_param_order(param_names: Iterable[str]) -> list[str]:
        ordered = list(param_names)
        if "num_heads" in ordered and "hidden_dims" in ordered:
            ordered.remove("num_heads")
            ordered.insert(ordered.index("hidden_dims") + 1, "num_heads")
        return ordered

    def _context_tensor(self, node_id: str) -> torch.Tensor:
        return torch.tensor([self.node_contexts[node_id]], dtype=torch.float32, device=self.policy.device)

    def _resolved_validation_spec(self, resolved: ResolvedDag) -> DagSpec:
        from dataclasses import replace

        if resolved.template.metadata.get(SPACE_META) != self.template.metadata.get(SPACE_META):
            raise ValueError("resolved proposal common space mismatch")
        if resolved.template.metadata.get(META) != self.template.metadata.get(META):
            raise ValueError("resolved proposal regularization profile mismatch")
        resolved_by_id = {node.id: node for node in resolved.nodes}
        nodes = []
        for node in self.template.nodes:
            fixed_attrs = dict(node.fixed_attrs)
            if node.id == self.template.input_node:
                fixed_attrs["node_type"] = "input"
            else:
                fixed_attrs["node_type"] = resolved_by_id[node.id].op_name
            nodes.append(replace(node, fixed_attrs=fixed_attrs))
        return DagSpec(
            nodes=tuple(nodes),
            edges=self.template.edges,
            input_node=self.template.input_node,
            output_node=self.template.output_node,
            domain=self.template.domain,
            metadata=self.template.metadata,
        )


def _require_proposal_id(result: Any) -> str:
    if isinstance(result, dict):
        proposal_id = result.get("proposal_id") or result.get("extra", {}).get("proposal_id")
    else:
        proposal_id = getattr(result, "proposal_id", None)
        if proposal_id is None:
            extra = getattr(result, "extra", {}) or {}
            proposal_id = extra.get("proposal_id")
    if not proposal_id:
        raise ValueError("RLDAGController requires proposal_id for pending-state alignment")
    return str(proposal_id)


def _result_reward(result: Any) -> float:
    metrics = result.get("metrics", result) if isinstance(result, dict) else getattr(result, "metrics", {})
    if not isinstance(metrics, dict):
        return 0.0
    return float(metrics.get("test_accuracy", metrics.get("accuracy", 0.0)))


def _result_success(result: Any) -> bool:
    if isinstance(result, dict):
        status = result.get("status", "success")
    else:
        status = getattr(result, "status", "success")
    return str(status).lower() in {"success", "resultstatus.success"}


def _action_telemetry(
    node_id: str, kind: str, name: str, value: Any, log_prob: torch.Tensor, entropy: torch.Tensor
) -> RLActionTelemetry:
    return RLActionTelemetry(
        node_id=node_id,
        kind=kind,
        name=name,
        value=normalize_action_value(value),
        log_prob=float(log_prob.detach().cpu()),
        entropy=float(entropy.detach().cpu()),
    )
