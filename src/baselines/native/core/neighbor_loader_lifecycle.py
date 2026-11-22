from contextlib import contextmanager


def close_neighbor_loader(loader):
    if loader is None:
        return
    if getattr(loader, "num_workers", 0):
        raise RuntimeError("neighbor loader close requires num_workers=0")
    if getattr(getattr(loader, "collate_fn", None), "__self__", None) is loader:
        loader.collate_fn = None
    if hasattr(loader, "node_sampler"):
        loader.node_sampler = None


@contextmanager
def managed_neighbor_loader(loader):
    try:
        yield loader
    finally:
        close_neighbor_loader(loader)


class NeighborSamplerCache:
    def __init__(self, data, sampler_factory):
        self.data = data
        self.sampler_factory = sampler_factory
        self._key = None
        self._sampler = None

    def make_loader(self, loader_factory, *, num_neighbors, **kwargs):
        key = tuple(num_neighbors)
        if key != self._key:
            self.clear()
            sampler = self.sampler_factory(self.data, num_neighbors=list(key))
            self._sampler, self._key = (sampler, key)
        return loader_factory(self.data, num_neighbors=list(key), neighbor_sampler=self._sampler, **kwargs)

    def clear(self):
        self._sampler = None
        self._key = None
