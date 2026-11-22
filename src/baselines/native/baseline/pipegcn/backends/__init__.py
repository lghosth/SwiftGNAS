__all__ = ["PipeGCNBackend", "PipeGCNWorker", "FeatureExchangeHub"]


def __getattr__(name):
    if name == "PipeGCNBackend":
        from baselines.native.baseline.pipegcn.backends.pipegcn_backend import PipeGCNBackend

        return PipeGCNBackend
    elif name == "PipeGCNWorker":
        from baselines.native.baseline.pipegcn.backends.pipegcn_worker import PipeGCNWorker

        return PipeGCNWorker
    elif name == "FeatureExchangeHub":
        from baselines.native.baseline.pipegcn.backends.feature_exchange_hub import FeatureExchangeHub

        return FeatureExchangeHub
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
