from __future__ import annotations
import hashlib
import importlib
import sys
import types
from pathlib import Path
import torch
import torch_geometric
from torch import nn
from torch_geometric.nn import GATConv, GCNConv
from swiftgnas.execution.trainers import streaming_graph_eval, streaming_gat_eval

IMPLEMENTATION = "cpu_streaming_full_neighbor_v1"


def options(edge_chunk, node_chunk, feature_chunk):
    result = dict(edge_chunk=edge_chunk, node_chunk=node_chunk, feature_chunk=feature_chunk)
    if any((type(value) is not int or value <= 0 for value in result.values())):
        raise ValueError("streaming requires three positive integer chunk sizes")
    return result


class NativeStreamingView(nn.Module):
    def __init__(self, model, *, edge_chunk, node_chunk, feature_chunk):
        super().__init__()
        builder = importlib.import_module("baselines.native.trainer.builder")
        if type(model) is not builder.CommonGNNModel:
            raise ValueError("streaming requires the reviewed native CommonGNNModel")
        self.chunks = options(edge_chunk, node_chunk, feature_chunk)
        self.native = model
        self._builder = builder
        self._validate()

    def _validate(self):
        model = self.native
        builder = self._builder
        expected = {"gcn": GCNConv, "gat": GATConv, "sage": builder._SageLayer}
        if len(model.spec["layers"]) != 2 or type(model.head) is not nn.Linear:
            raise ValueError("unsupported native model structure")
        for index, layer in enumerate((model.layer1, model.layer2)):
            spec = model.spec["layers"][index]
            if type(layer) is not expected.get(spec["encoding"]):
                raise ValueError("native layer/spec mismatch")
            activation = getattr(model, f"activation{index + 1}")
            if activation is not builder._activation_fn(spec["activation"]):
                raise ValueError("native activation mismatch")
        for module in model.modules():
            if "forward" in vars(module) or module._forward_hooks or module._forward_pre_hooks:
                raise ValueError("custom forward/hooks not supported by streaming view")

    def forward(self, x, edge_index):
        self._validate()
        if self.training or self.native.training:
            raise ValueError("streaming view is eval-only")
        return streaming_graph_eval.streaming_chain_eval(
            [self.native.layer1, self.native.layer2],
            [spec["activation"] for spec in self.native.spec["layers"]],
            self.native.head,
            x,
            edge_index,
            **self.chunks,
            sage_type=self._builder._SageLayer,
        )

    def receipt(self):
        paths = []
        for name in (__file__, streaming_graph_eval.__file__, streaming_gat_eval.__file__, self._builder.__file__):
            if name is None:
                raise ValueError("streaming implementation has no source file")
            paths.append(Path(name))
        return {
            "implementation": IMPLEMENTATION,
            "device": "cpu",
            "dtype": "float32",
            "full_neighbors": True,
            "chunks": dict(self.chunks),
            "torch_version": str(torch.__version__),
            "pyg_version": torch_geometric.__version__,
            "source_sha256": {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in paths},
        }
