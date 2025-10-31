#
# import torch
# import pytest
# import numpy as np
# import mindspore as ms
# import mindspore.nn as nn
# from mindspore.nn import Cell
# import mindspore.context as context
# import mindspore.ops.operations as P
# from mindspore.common.tensor import Tensor
# from mindspore.common.api import jit
# from mindspore import log as logger
# from tests.mark_utils import arg_mark
# from .meta import MetaFactory
# from .parser_factory import ParserFactory
#
# @arg_mark(plat_marks=['platform_ascend'], level_mark='level0', card_mark='onecard', essential_mark='essential')
# @pytest.mark.parametrize('mode', [ms.PYNATIVE_MODE])
# def test_pynative_ms_function_control_for_multi_if_break(mode):
#     ms.set_context(mode=mode)
#
#     class Net(Cell, MetaFactory):
#         def __init__(self):
#             super().__init__()
#             MetaFactory.__init__(self)
#             self.relu = P.ReLU()
#             self.add = P.TensorAdd()
#
#         @jit(backend="ms_backend")
#         def construct(self, x, y, z):
#             out = z
#             for _ in range(5):
#                 if 2 * x < y:
#                     if 3 * x < y:
#                         out = self.add(out, out)
#                         x = x + 1
#                     out = self.relu(out)
#                 if x + 6 == y:
#                     break
#             out = self.relu(out)
#             return out
#
#     class NetPytorch(nn_pt.Module):
#         def __init__(self):
#             super().__init__()
#
#         def forward(self, x, y, z):
#             out = z
#             for _ in range(5):
#                 if 2 * x < y:
#                     if 3 * x < y:
#                         out = torch.add(out, out)
#                         x = x + 1
#                     out = torch.relu(out)
#                 if x + 6 == y:
#                     break
#             out = torch.relu(out)
#             return out
#
#     net = Net()
#     net_pt = NetPytorch()
#     fact = ParserFactory(net, net_pt, 2, 10, np.random.rand(4, 4, 4))
#     fact.forward_cmp()
#     fact.backward_cmp()
#
