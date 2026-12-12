"""Check the lifetime of split-K partials in captured Ada projections."""

import pytest
import torch

from b12x._lib.device_constants import persistent_constant_allocator
from b12x._lib.sm89_fp8 import _get_sm89_splitk_scratch as scratch

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")


def test_independent_streams_and_export_scopes():
    dev = torch.device("cuda", torch.cuda.current_device())
    streams = [torch.cuda.Stream(), torch.cuda.Stream()]
    allocations = []

    def reserve(*args, **kwargs):
        tensor = torch.empty(*args, **kwargs)
        allocations.append(tensor)
        return tensor

    with persistent_constant_allocator(reserve) as scope:
        left, right = [scratch(dev, s.cuda_stream) for s in streams]
        assert left.data_ptr() != right.data_ptr()
        with torch.cuda.stream(streams[0]):
            assert scratch(dev, None) is left
        assert len(allocations) == 2
        graphs = []
        results = []
        for i, (buf, s) in enumerate(zip((left, right), streams)):
            graph = torch.cuda.CUDAGraph()
            result = torch.empty_like(buf)
            with torch.cuda.graph(graph, stream=s):
                assert scratch(dev, None) is buf
                buf.fill_(i + 1)
                result.copy_(buf)
            graphs.append(graph)
            results.append(result)
        for _ in range(5):
            for s, graph in zip(streams, graphs):
                with torch.cuda.stream(s):
                    graph.replay()
        for i, (s, result) in enumerate(zip(streams, results)):
            s.synchronize()
            assert (result == i + 1).all()
        assert len(allocations) == 2

    with persistent_constant_allocator(reserve):
        new_left = scratch(dev, streams[0].cuda_stream)
        assert new_left.data_ptr() != left.data_ptr()
    with persistent_constant_allocator(None, scope=scope):
        assert scratch(dev, streams[0].cuda_stream) is left
    assert len(allocations) == 3


def test_cold_capture_and_fake_tensor_leave_scope_empty():
    from torch._subclasses.fake_tensor import FakeTensorMode

    dev = torch.device("cuda", torch.cuda.current_device())
    with persistent_constant_allocator(None) as scope:
        with FakeTensorMode():
            assert scratch(dev, None) is None
        assert not scope.snapshot()
        x = torch.zeros(1, device=dev)
        stream = torch.cuda.Stream()
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, stream=stream):
            assert scratch(dev, None) is None
            x.add_(1)
        assert not scope.snapshot()
        graph.replay()
        assert x.item() == 1
