# Copyright 2025 Huawei Technologies Co., Ltd
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
# ============================================================================
import pytest
import numpy as np
import mindspore as ms
from mindspore import register_saved_tensors_hooks, unpack_prefetch
from mindspore.nn import Cell
from mindspore import dtype as mstype
from mindspore import Tensor, nn, ops, Parameter
from tests.mark_utils import arg_mark


def pack(tensor):
    print ("pack ", tensor)
    return tensor + 2
    #return tensor.to(device="CPU")


def unpack(tensor):
    print ("unpack ", tensor)
    return tensor + 3
    # return tensor.to(device="NPU")


@unpack_prefetch(5)
@register_saved_tensors_hooks(pack, unpack)
def my_func(x, w):
    x = x * x + w * x
    x *= x
    return x


class TestOffloadRegister(Cell):
    def construct(self, x, w):
        out = my_func(x, w)
        return out


@arg_mark(plat_marks=['cpu_linux'], level_mark='level0', card_mark='onecard', essential_mark='essential')
def test_offload_register():
    """
    Feature: Support offload.
    Description: Support offload.
    Expectation: No exception.
    """
    ms.set_context(mode=ms.GRAPH_MODE, save_graphs=True, save_graphs_path="test_offload_register")
    input_x = ms.Tensor([1, 1])
    input_w = ms.Tensor([2, 2])
    net = TestOffloadRegister()
    out = net(input_x, input_w)
    print("out: ", out)

class GradOfFirstInput(nn.Cell):
    def __init__(self, net):
        super(GradOfFirstInput, self).__init__()
        self.net = net
        self.grad_op = ops.GradOperation()

    def construct(self, x, y):
        gradient_function = self.grad_op(self.net)
        return gradient_function(x, y)

class TestOffloadRegisterGrad(Cell):
    def construct(self, x, w):
        y = x * w
        w = 2 * x + 3
        out = my_func(y, w)
        return out

@arg_mark(plat_marks=['cpu_linux'], level_mark='level0', card_mark='onecard', essential_mark='essential')
def test_offload_register_grad():
    """
    Feature: Support offload.
    Description: Support offload.
    Expectation: No exception.
    """
    ms.set_context(mode=ms.GRAPH_MODE, save_graphs=3, save_graphs_path="test_offload_register_grad")
    x = ms.Tensor([1], dtype=mstype.float32)
    y = ms.Tensor([2], dtype=mstype.float32)
    output = GradOfFirstInput(TestOffloadRegisterGrad())(x, y)
    print("output:", output)


class TestOffloadTensorTo(Cell):
    def __init__(self):
        super(TestOffloadTensorTo, self).__init__()
        self.z = Parameter(Tensor(np.array([1.0], np.float32)), name="z")

    def construct(self, x):
        # self.z.data = self.z.to(device="Ascend")
        # out = x * self.z
        # return out
        return self.z.to(device="Ascend") * x


@arg_mark(plat_marks=['platform_ascend'], level_mark='level0', card_mark='onecard', essential_mark='essential')
def test_parameter_to():
    ms.set_context(mode=ms.GRAPH_MODE, save_graphs=True, save_graphs_path="test_parameter_to")
    x = ms.Tensor([2], dtype=mstype.float32)
    net = TestOffloadTensorTo()
    out = net(x)
    print("out: ", out)


class OffloadOnCellMethod1(nn.Cell):
    def __init__(self):
        super(OffloadOnCellMethod1, self).__init__()
    @unpack_prefetch(5)
    @register_saved_tensors_hooks(pack, unpack)
    def func(self, x):
        return x * x

    @ms.jit
    def construct(self, x):
        return self.func(x)


class OffloadOnCellMethod2(nn.Cell):
    def __init__(self):
        super(OffloadOnCellMethod2, self).__init__()
    def func(self, x):
        return x * x

    @ms.jit
    @unpack_prefetch(5)
    @register_saved_tensors_hooks(pack, unpack)
    def construct(self, x):
        return self.func(x)

@arg_mark(plat_marks=['cpu_linux'], level_mark='level0', card_mark='onecard', essential_mark='essential')
@pytest.mark.parametrize('net_cls', [OffloadOnCellMethod1]) #, OffloadOnCellMethod2])
def test_offload_on_cell_method(net_cls):
    net = net_cls()
    x = ms.Tensor([2], dtype=mstype.float32)
    out = ms.grad(net)(x)


@arg_mark(plat_marks=['cpu_linux'], level_mark='level0', card_mark='onecard', essential_mark='essential')
def test_cell_register_saved_tensors_hooks_1():
    class CellRegisterSavedTensorsHooks(nn.Cell):
        def __init__(self):
            super(CellRegisterSavedTensorsHooks, self).__init__()
        def func(self, x):
            return x * x
        @ms.jit
        def construct(self, x):
            return self.func(x)
  
    x = ms.Tensor([2], dtype=mstype.float32)
    net = CellRegisterSavedTensorsHooks()
    net.register_saved_tensors_hooks(pack, unpack)
    net.unpack_prefetch(5)
    out = ms.grad(net)(x)

def test_register_on_multi_func1():
    @register_saved_tensors_hooks(pack, unpack)
    @unpack_prefetch(5)
    def add(x):
        return x + x

    @register_saved_tensors_hooks(pack, unpack)
    @unpack_prefetch(5)
    def mul(x):
        return x + x

    @ms.jit
    def net(x):
        o1 = add(x)
        o2 = mul(o1)
        return o2

    out = ms.grad(net)(x)


def test_register_on_multi_func2():
    @register_saved_tensors_hooks(pack, unpack)
    @unpack_prefetch(5)
    def add(x):
        return x + x

    @register_saved_tensors_hooks(pack, unpack)
    @unpack_prefetch(5)
    def mul(x):
        return x + x

    @ms.jit
    def net(x):
        o1 = add(x)
        o2 = o1 + o1
        o3 = mul(o2)
        return o2

    x = ms.Tensor([2], dtype=mstype.float32)
    out = ms.grad(net)(x)

@arg_mark(plat_marks=['cpu_linux'], level_mark='level0', card_mark='onecard', essential_mark='essential')
def test_register_basic():
    ms.set_context(mode=ms.GRAPH_MODE)
    @register_saved_tensors_hooks(pack, unpack)
    def func(x1, x2, p):
        x = x1 * x2
        y = ops.pow(x, p)
        return y

    # @ms.jit
    def net(x1, x2, p):
        o = func(x1, x2, p)
        # op5 = xxx(o)
        return o

    x1 = ms.Tensor([2], dtype=mstype.float32)
    x2 = ms.Tensor([3], dtype=mstype.float32)
    p = ms.Tensor([4], dtype=mstype.float32)
    out = ms.grad(net, grad_position=(0, 1, 2), return_ids = True)(x1, x2, p)
    print (out)
