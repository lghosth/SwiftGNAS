from collections import OrderedDict
import torch
from torch_geometric.sampler import NeighborSampler


class FGNeighborSamplerCache:
    def __init__(self, graph, capacity=2, *, allow_cuda_topology=False):
        if not isinstance(capacity, int) or isinstance(capacity, bool) or capacity < 1:
            raise ValueError("FG sampler cache capacity must be a positive integer")
        if not isinstance(allow_cuda_topology, bool):
            raise ValueError("allow_cuda_topology must be a boolean")
        edge = getattr(graph, "edge_index", None)
        allowed_devices = {"cpu", "cuda"} if allow_cuda_topology else {"cpu"}
        if not isinstance(edge, torch.Tensor) or edge.device.type not in allowed_devices:
            required = "CPU or CUDA" if allow_cuda_topology else "CPU"
            raise ValueError(f"FG sampler cache requires a {required} COO edge_index")
        if (
            graph.get("num_nodes") is None
            or getattr(graph, "adj", None) is not None
            or getattr(graph, "adj_t", None) is not None
        ):
            raise ValueError("FG sampler cache requires explicit num_nodes and COO-only adjacency")
        self.graph = graph
        self._edge = edge
        self._train_mask = getattr(graph, "train_mask", None)
        self.capacity = capacity
        self._token = self._graph_token(graph)
        self._samplers = OrderedDict()

    @staticmethod
    def _tensor_token(value):
        if value is None:
            return None
        return (id(value), value._version, tuple(value.shape), value.dtype, value.device)

    @classmethod
    def _graph_token(cls, graph):
        return (
            id(graph),
            graph.get("num_nodes"),
            cls._tensor_token(getattr(graph, "edge_index", None)),
            cls._tensor_token(getattr(graph, "train_mask", None)),
            id(getattr(graph, "adj", None)),
            id(getattr(graph, "adj_t", None)),
        )

    def check_graph(self, graph):
        if self._graph_token(graph) != self._token:
            raise RuntimeError("FG sampling graph changed; create a new cache manager")

    def get(self, fan_out):
        self.check_graph(self.graph)
        key = (fan_out,)
        if key not in self._samplers:
            if len(self._samplers) >= self.capacity:
                self._samplers.popitem(last=False)
            self._samplers[key] = NeighborSampler(self.graph, num_neighbors=[fan_out])
        self._samplers.move_to_end(key)
        return self._samplers[key]

    def clear(self):
        self._samplers.clear()

    def __len__(self):
        return len(self._samplers)
