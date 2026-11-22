import torch
import torch.nn as nn
from torch.distributions import Categorical
import numpy as np
from typing import List, Dict, Any, Tuple


class SearchSpace:
    def __init__(self, strategy: str = "layer_wise"):
        self.strategy = strategy
        if self.strategy == "layer_wise":
            self.encoding_ops = ["gcn", "gat", "sage"]
            self.activations = ["relu", "elu"]
            self.num_heads = [1, 2, 4]
            self.hidden_dims = [64, 128]
            self._create_maps(["encoding_ops", "activations", "num_heads", "hidden_dims"])
        elif self.strategy == "cell_based":
            self.cell_operations = [
                "identity",
                "zero",
                "gat_8_head",
                "gat_6_head",
                "gat_4_head",
                "gat_2_head",
                "gat_1_head",
                "gcn",
                "chebnet",
                "mean_sage",
                "arma",
                "sgc",
            ]
            self.readout_operations = ["add", "concat"]
            self.activations = ["sigmoid", "tanh", "relu", "none", "softplus", "leaky_relu", "relu6", "elu"]
            self._create_maps(["cell_operations", "readout_operations", "activations"])
        else:
            raise ValueError(f"未知的搜索策略: '{strategy}'可用选项为 'layer_wise' 或 'cell_based'")

    def _create_maps(self, names: List[str]):
        for name in names:
            values = getattr(self, name)
            setattr(self, f"{name}_map", {val: i for i, val in enumerate(values)})

    def get_len(self, key: str) -> int:
        if hasattr(self, key):
            return len(getattr(self, key))
        return 0


class GNNController(nn.Module):
    def __init__(
        self,
        search_space: SearchSpace,
        num_layers: int = 2,
        hidden_size: int = 100,
        num_intermediate_nodes: int = 4,
        tanh_constant: float = 2.5,
        temperature: float = 5.0,
        weight_init_range: float = 0.1,
    ):
        super(GNNController, self).__init__()
        self.search_space = search_space
        self.strategy = self.search_space.strategy
        self.num_layers = num_layers
        self.hidden_size = hidden_size
        self.num_intermediate_nodes = num_intermediate_nodes
        self.tanh_constant = tanh_constant
        self.temperature = temperature
        if num_layers != 2 and self.strategy == "layer_wise":
            raise ValueError(f"v2 首批共同空间固定 2 层，得到 num_layers={num_layers}")
        self.input_embedding = nn.Embedding(1, self.hidden_size)
        self.lstm = nn.LSTMCell(self.hidden_size, self.hidden_size)
        if self.strategy == "layer_wise":
            self.encoding_classifier = nn.Linear(self.hidden_size, self.search_space.get_len("encoding_ops"))
            self.activation_classifier = nn.Linear(self.hidden_size, self.search_space.get_len("activations"))
            self.heads_classifier = nn.Linear(self.hidden_size, self.search_space.get_len("num_heads"))
            self.dims_classifier = nn.Linear(self.hidden_size, self.search_space.get_len("hidden_dims"))
        elif self.strategy == "cell_based":
            self.op_classifier = nn.Linear(self.hidden_size, self.search_space.get_len("cell_operations"))
            self.readout_classifier = nn.Linear(self.hidden_size, self.search_space.get_len("readout_operations"))
            self.activation_classifier = nn.Linear(self.hidden_size, self.search_space.get_len("activations"))
            self.prev_node_classifiers = nn.ModuleList(
                [nn.Linear(self.hidden_size, 2 + i) for i in range(self.num_intermediate_nodes)]
            )
        self.h_0 = nn.Parameter(torch.zeros(1, self.hidden_size), requires_grad=False)
        self.c_0 = nn.Parameter(torch.zeros(1, self.hidden_size), requires_grad=False)
        self._init_weights(weight_init_range)

    def _init_weights(self, weight_init_range: float):
        for name, param in self.named_parameters():
            if "weight" in name:
                nn.init.uniform_(param, -weight_init_range, weight_init_range)
            elif "bias" in name:
                nn.init.zeros_(param)

    def _sample_action(self, logits: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        if self.temperature > 0:
            scaled_logits = logits / self.temperature
            scaled_logits = self.tanh_constant * torch.tanh(scaled_logits)
        else:
            scaled_logits = logits
        dist = Categorical(logits=scaled_logits)
        action = dist.sample()
        log_prob = dist.log_prob(action)
        entropy = dist.entropy()
        return (action, log_prob, entropy)

    def _forward_layer_wise(self) -> Tuple[List[torch.Tensor], List[torch.Tensor], List[torch.Tensor]]:
        inputs = self.input_embedding.weight
        h, c = (self.h_0, self.c_0)
        all_log_probs, all_actions, all_entropies = ([], [], [])
        for _ in range(self.num_layers):
            h, c = self.lstm(inputs, (h, c))
            classifiers = [
                self.encoding_classifier,
                self.activation_classifier,
                self.heads_classifier,
                self.dims_classifier,
            ]
            for classifier in classifiers:
                logits = classifier(h)
                action, log_prob, entropy = self._sample_action(logits)
                all_actions.append(action)
                all_log_probs.append(log_prob)
                all_entropies.append(entropy)
            inputs = h
        return (all_log_probs, all_actions, all_entropies)

    def _forward_cell_based(self) -> Tuple[List[torch.Tensor], List[torch.Tensor], List[torch.Tensor]]:
        inputs = self.input_embedding.weight
        h, c = (self.h_0, self.c_0)
        all_log_probs, all_actions, all_entropies = ([], [], [])
        for i in range(self.num_intermediate_nodes):
            h, c = self.lstm(inputs, (h, c))
            prev_node_logits = self.prev_node_classifiers[i](h)
            prev_node_action, prev_node_log_prob, prev_node_entropy = self._sample_action(prev_node_logits)
            all_actions.append(prev_node_action)
            all_log_probs.append(prev_node_log_prob)
            all_entropies.append(prev_node_entropy)
            op_logits = self.op_classifier(h)
            op_action, op_log_prob, op_entropy = self._sample_action(op_logits)
            all_actions.append(op_action)
            all_log_probs.append(op_log_prob)
            all_entropies.append(op_entropy)
            inputs = h
        h, c = self.lstm(inputs, (h, c))
        for classifier in [self.readout_classifier, self.activation_classifier]:
            logits = classifier(h)
            action, log_prob, entropy = self._sample_action(logits)
            all_actions.append(action)
            all_log_probs.append(log_prob)
            all_entropies.append(entropy)
        return (all_log_probs, all_actions, all_entropies)

    def forward(self) -> Tuple[List[torch.Tensor], List[torch.Tensor], List[torch.Tensor]]:
        if self.strategy == "layer_wise":
            return self._forward_layer_wise()
        elif self.strategy == "cell_based":
            return self._forward_cell_based()
        else:
            raise ValueError(f"未知的搜索策略: '{self.strategy}'")


class ControllerManager:
    def __init__(
        self,
        search_strategy: str = "layer_wise",
        num_layers: int = 2,
        num_intermediate_nodes: int = 4,
        learning_rate: float = 0.00035,
        baseline_decay: float = 0.9,
        hidden_size: int = 100,
        tanh_constant: float = 2.5,
        temperature: float = 5.0,
        entropy_weight: float = 0.0001,
        weight_init_range: float = 0.1,
        common_space_profile: str | None = None,
    ):
        from baselines.native.baseline.pipegcn.components.per_head_space import PROFILE
        from baselines.native.baseline.pipegcn.components import full_axes_space

        if common_space_profile not in (None, PROFILE, full_axes_space.PROFILE):
            raise ValueError(f"unknown common_space_profile: {common_space_profile}")
        self.common_space_profile = common_space_profile
        if search_strategy != "layer_wise":
            raise ValueError(f"v2 首批共同空间仅支持 layer_wise，得到 '{search_strategy}'")
        print(f"初始化 ControllerManager, 策略: '{search_strategy}' (v2 共同空间)")
        self.strategy = search_strategy
        self.search_space = SearchSpace(strategy=self.strategy)
        if common_space_profile == full_axes_space.PROFILE:
            self.search_space.activations = list(full_axes_space.ACTIVATIONS)
            self.search_space.num_heads = list(full_axes_space.HEADS)
            self.search_space.hidden_dims = list(full_axes_space.WIDTHS)
            self.search_space._create_maps(["encoding_ops", "activations", "num_heads", "hidden_dims"])
        self.entropy_weight = entropy_weight
        print(f"熵奖励权重设置为: {self.entropy_weight}")
        self.controller = GNNController(
            self.search_space,
            num_layers=num_layers,
            hidden_size=hidden_size,
            tanh_constant=tanh_constant,
            temperature=temperature,
            weight_init_range=weight_init_range,
            num_intermediate_nodes=num_intermediate_nodes,
        )
        self.optimizer = torch.optim.Adam(self.controller.parameters(), lr=learning_rate)
        self.baseline = 0.0
        self.baseline_decay = baseline_decay
        self.best_arch_spec = None
        self.best_arch_accuracy = 0.0
        self.history = []
        self.sample_counter = 0

    def sample_architectures(self, num_samples: int = 1) -> List[Dict[str, Any]]:
        sampled_specs = []
        for _ in range(num_samples):
            log_probs, actions, entropies = self.controller()
            spec = self._actions_to_spec(actions)
            unique_id = f"arch_{self.sample_counter:06d}"
            self.sample_counter += 1
            self.history.append(
                {
                    "id": unique_id,
                    "spec": spec,
                    "log_probs": torch.stack(log_probs),
                    "actions": actions,
                    "entropies": torch.stack(entropies),
                }
            )
            sampled_specs.append({"arch_id": unique_id, "arch_spec": spec})
        return sampled_specs

    def train_step(self, rewards: Dict[str, float], default_reward: float = 0.0):
        self.optimizer.zero_grad()
        total_loss = 0
        if not rewards and (not self.history):
            return
        valid_samples: List[Tuple[Dict[str, Any], float]] = []
        for sample in self.history:
            arch_id = sample["id"]
            if arch_id in rewards and rewards[arch_id] is not None:
                valid_samples.append((sample, rewards[arch_id]))
        if valid_samples:
            current_avg_reward = np.mean([reward for _, reward in valid_samples])
            self.baseline = self.baseline_decay * self.baseline + (1 - self.baseline_decay) * current_avg_reward
        if not valid_samples:
            self.history = []
            return
        for sample, reward in valid_samples:
            arch_id = sample["id"]
            advantage = reward - self.baseline
            policy_loss = -sample["log_probs"].sum() * advantage
            entropy_bonus = sample["entropies"].sum()
            loss = policy_loss - self.entropy_weight * entropy_bonus
            total_loss += loss
            if arch_id in rewards and reward > self.best_arch_accuracy:
                self.best_arch_accuracy = reward
                self.best_arch_spec = sample["spec"]
                print(f"✨ 发现新的最佳架构: {arch_id}, 准确率: {reward:.4f}")
        if valid_samples and total_loss != 0:
            (total_loss / len(valid_samples)).backward()
            self.optimizer.step()
        self.history = []

    def _actions_to_spec(self, actions: List[torch.Tensor]) -> Dict[str, Any]:
        if self.strategy == "layer_wise":
            spec_layers, action_idx = ([], 0)
            for _ in range(self.controller.num_layers):
                enc_idx = actions[action_idx].item()
                act_idx = actions[action_idx + 1].item()
                head_idx = actions[action_idx + 2].item()
                dim_idx = actions[action_idx + 3].item()
                action_idx += 4
                encoding = self.search_space.encoding_ops[int(enc_idx)]
                heads = self.search_space.num_heads[int(head_idx)] if encoding == "gat" else 1
                spec_layers.append(
                    {
                        "encoding": encoding,
                        "activation": self.search_space.activations[int(act_idx)],
                        "num_heads": heads,
                        "hidden_dim": self.search_space.hidden_dims[int(dim_idx)],
                    }
                )
            if self.common_space_profile is not None:
                from baselines.native.baseline.pipegcn.components import full_axes_space, per_head_space

                space = full_axes_space if self.common_space_profile == full_axes_space.PROFILE else per_head_space
                SCHEMA, validate = (space.SCHEMA, space.validate)
                for layer in spec_layers:
                    if layer["encoding"] == "gat":
                        layer["per_head_dim"] = layer.pop("hidden_dim")
                return validate({"schema": SCHEMA, "space_profile": self.common_space_profile, "layers": spec_layers})
            return {"num_layers": self.controller.num_layers, "layers": spec_layers}
        elif self.strategy == "cell_based":
            cell_connections, action_idx = ([], 0)
            for _ in range(self.controller.num_intermediate_nodes):
                prev_node_idx = actions[action_idx].item()
                op_idx = actions[action_idx + 1].item()
                action_idx += 2
                cell_connections.append(
                    {"from_node": prev_node_idx, "op": self.search_space.cell_operations[int(op_idx)]}
                )
            readout_idx = actions[action_idx].item()
            act_idx = actions[action_idx + 1].item()
            return {
                "num_cells_to_stack": self.controller.num_layers,
                "cell_spec": {
                    "intermediate_nodes": self.controller.num_intermediate_nodes,
                    "connections": cell_connections,
                    "readout_op": self.search_space.readout_operations[int(readout_idx)],
                    "final_act": self.search_space.activations[int(act_idx)],
                },
            }
        else:
            raise ValueError(f"未知的搜索策略: '{self.strategy}'")
