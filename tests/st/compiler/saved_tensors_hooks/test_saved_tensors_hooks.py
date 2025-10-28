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
from mindspore import register_saved_tensors_hooks
from mindspore.nn import Cell
from mindspore import dtype as mstype
from mindspore import Tensor, nn, ops, Parameter
from tests.mark_utils import arg_mark

NUMBER_2 = 2
NUMBER_3 = 3
NUMBER_4 = 4
NUMBER_5 = 5

def pack1(tensor):
    print ("pack1 ", tensor)
    return tensor + NUMBER_2 # @prefech_count: 5


def unpack1(tensor):
    print ("unpack1 ", tensor)
    return tensor + NUMBER_3


def pack2(tensor):
    print ("pack2 ", tensor)
    return tensor + NUMBER_4


def unpack2(tensor):
    print("unpack2 ", tensor)
    return tensor + NUMBER_5


def mul_power(x1, x2, p):
    x = x1 * x2
    y = ops.pow(x, p)
    return y


class MulPowNet(nn.Cell):
    def __init__(self) -> None:
        super().__init__()

    def construct(self, x1, x2, p):
        return mul_power(x1, x2, p)


np_x1 = np.float32(2)
np_x2 = np.float32(3)
np_p = np.float32(4)

x1 = ms.Tensor(np_x1, dtype=mstype.float32)
x2 = ms.Tensor(np_x2, dtype=mstype.float32)
p = ms.Tensor(np_p, dtype=mstype.float32)


@arg_mark(plat_marks=['cpu_linux'], level_mark='level0', card_mark='onecard', essential_mark='essential')
@pytest.mark.parametrize('net', [mul_power, MulPowNet()])
def test_saved_tensors_hooks_forward_only(net):
    """
    Feature: saved tensors hooks.
    Description: Test saved tensors hooks by running forward only.
    Expectation: The pack and unpack hooks are not invoked since no tensors are saved for backward.
    """
    out = ms.jit(net)(x1, x2, p)
    assert np.allclose(out.asnumpy(), np.power(np_x1 * np_x2, np_p))


@arg_mark(plat_marks=['cpu_linux'], level_mark='level0', card_mark='onecard', essential_mark='essential')
def test_saved_tensors_hooks_nothing_used():
    """
    Feature: saved tensors hooks.
    Description: Test saved tensors hooks when no inputs and out are saved for bprop.
    Expectation: The pack and unpack hooks are not invoked because no inputs and out need to be saved for bprop.
    """
    @register_saved_tensors_hooks(pack1, unpack1)
    def net(x1, x2):
        return x1 + x2
    out = ms.jit(ms.grad(net, grad_position=(0, 1)))(x1, x2)
    assert np.allclose(out[0].asnumpy(), 1.0)
    assert np.allclose(out[1].asnumpy(), 1.0)


@arg_mark(plat_marks=['cpu_linux'], level_mark='level0', card_mark='onecard', essential_mark='essential')
def test_saved_tensors_hooks_only_inputs_used():
    """
    Feature: saved tensors hooks.
    Description: Test saved tensors hooks when only inputs are saved for bprop.
    Expectation: The pack and unpack hooks are invoked for saved inputs.
    """
    @register_saved_tensors_hooks(pack1, unpack1)
    def net(x1, x2):
        return x1 * x2
    out = ms.jit(ms.grad(net, grad_position=(0, 1)))(x1, x2)
    expected_dx1 = np_x2 + NUMBER_2 + NUMBER_3
    expected_dx2 = np_x1 + NUMBER_2 + NUMBER_3
    assert np.allclose(out[0].asnumpy(), expected_dx1)
    assert np.allclose(out[1].asnumpy(), expected_dx2)


@arg_mark(plat_marks=['cpu_linux'], level_mark='level0', card_mark='onecard', essential_mark='essential')
def test_saved_tensors_hooks_only_out_used():
    """
    Feature: saved tensors hooks.
    Description: Test saved tensors hooks when only out is saved for bprop.
    Expectation: The pack and unpack hooks are invoked for saved out.
    """
    def np_sigmoid(x):
        return 1 / (1 + np.exp(-x))

    @register_saved_tensors_hooks(pack1, unpack1)
    def net(x):
        return ops.sigmoid(x)
    out = ms.jit(ms.grad(net))(x1)
    unpacked_out = np_sigmoid(np_x1) + NUMBER_2 + NUMBER_3
    expected_dx = unpacked_out * (1 - unpacked_out)
    assert np.allclose(out.asnumpy(), expected_dx)


@arg_mark(plat_marks=['cpu_linux'], level_mark='level0', card_mark='onecard', essential_mark='essential')
def test_saved_tensors_hooks_inputs_and_out_used():
    """
    Feature: saved tensors hooks.
    Description: Test saved tensors hooks when inputs and out are saved for bprop.
    Expectation: The pack and unpack hooks for all saved inputs and out.
    """
    @register_saved_tensors_hooks(pack1, unpack1)
    def net(x, p):
        return ops.pow(x, p)
    out = ms.jit(ms.grad(net, grad_position=(0, 1)))(x1, p)
    np_out = np.power(np_x1, np_p)
    unpacked_x1 = np_x1 + NUMBER_2 + NUMBER_3
    unpacked_p = np_p + NUMBER_2 + NUMBER_3
    unpacked_out = np_out + NUMBER_2 + NUMBER_3
    # Do not use `expected_dx1 = unpacked_p * unpacked_out / unpacked_x1` as a replacement here.
    expected_dx1 = unpacked_p * np.power(unpacked_x1, unpacked_p - 1)
    expected_dp = unpacked_out * np.log(unpacked_x1)
    assert np.allclose(out[0].asnumpy(), expected_dx1)
    assert np.allclose(out[1].asnumpy(), expected_dp)


@arg_mark(plat_marks=['cpu_linux'], level_mark='level0', card_mark='onecard', essential_mark='essential')
def test_saved_tensors_hooks_multi_prims():
    """
    Feature: saved tensors hooks.
    Description: Test saved tensors hooks when there are multi prims in the net.
    Expectation: The pack and unpack hooks for all saved inputs or out of each prim.
    """
    @register_saved_tensors_hooks(pack1, unpack1)
    def net(x1, x2, p):
        x = x1 * x2
        y = ops.pow(x, p)
        return y

    out = ms.jit(ms.grad(net, grad_position=(0, 1, 2)))(x1, x2, p)

    np_x = np_x1 * np_x2
    np_y = np.power(np_x, np_p)

    unpacked_x1 = np_x1 + NUMBER_2 + NUMBER_3
    unpacked_x2 = np_x2 + NUMBER_2 + NUMBER_3
    unpacked_x = np_x + NUMBER_2 + NUMBER_3
    unpacked_p = np_p + NUMBER_2 + NUMBER_3
    unpacked_y = np_y + NUMBER_2 + NUMBER_3

    expected_dx = unpacked_p * np.power(unpacked_x, unpacked_p - 1)
    expected_dx1 = unpacked_x2 * expected_dx
    expected_dx2 = unpacked_x1 * expected_dx
    expected_dp = unpacked_y * np.log(unpacked_x)

    assert np.allclose(out[0].asnumpy(), expected_dx1)
    assert np.allclose(out[1].asnumpy(), expected_dx2)
    assert np.allclose(out[2].asnumpy(), expected_dp)


@arg_mark(plat_marks=['cpu_linux'], level_mark='level0', card_mark='onecard', essential_mark='essential')
def test_saved_tensors_hooks_multiple_independent_functions():
    """
    Feature: saved tensors hooks.
    Description: Test saved tensors hooks with multiple independently decorated functions
                 in a linear computation graph. Specifically, 'foo' (decorated with pack1/unpack1)
                 computes x1 * x2, followed by an undecorated operation (x ** 2), and then 'bar'
                 (decorated with pack2/unpack2) computes pow(x_square, p). This verifies that:
                 (1) hooks are applied only to explicitly decorated functions,
                 (2) gradient computation correctly propagates through both hooked and non-hooked operations.
    Expectation: The computed gradients for x1, x2, and p match the expected values derived from
                 tensors unpacked by their respective hooks, confirming that saved tensors hooks
                 are correctly scoped to decorated functions and do not interfere with intermediate
                 undecorated computations.
    """
    @register_saved_tensors_hooks(pack2, unpack2)
    def bar(x, p):
        return ops.pow(x, p)

    @register_saved_tensors_hooks(pack1, unpack1)
    def foo(x1, x2):
        return x1 * x2

    def net(x1, x2, p):
        x = foo(x1, x2)
        x_square = x ** 2  # no hooks are applied
        y = bar(x_square, p)
        return y

    out = ms.jit(ms.grad(net, grad_position=(0, 1, 2)))(x1, x2, p)

    np_x = (np_x1 * np_x2) ** 2
    np_y = np.power(np_x, np_p)

    unpacked_x1 = np_x1 + NUMBER_2 + NUMBER_3
    unpacked_x2 = np_x2 + NUMBER_2 + NUMBER_3
    unpacked_x = np_x + NUMBER_4 + NUMBER_5
    unpacked_p = np_p + NUMBER_4 + NUMBER_5
    unpacked_y = np_y + NUMBER_4 + NUMBER_5

    expected_dx = unpacked_p * np.power(unpacked_x, unpacked_p - 1)
    expected_dx1 = unpacked_x2 * expected_dx * 2 * (np_x1 * np_x2)
    expected_dx2 = unpacked_x1 * expected_dx * 2 * (np_x1 * np_x2)
    expected_dp = unpacked_y * np.log(unpacked_x)

    print(out)
    print(expected_dx1, expected_dx2, expected_dp)

    assert np.allclose(out[0].asnumpy(), expected_dx1)
    assert np.allclose(out[1].asnumpy(), expected_dx2)
    assert np.allclose(out[2].asnumpy(), expected_dp)


@arg_mark(plat_marks=['cpu_linux'], level_mark='level0', card_mark='onecard', essential_mark='essential')
def test_saved_tensors_hooks_nested_hooks():
    """
    Feature: saved tensors hooks.
    Description: Test nested saved tensors hooks where an outer function ('net') and an inner
                 function ('bar') are both decorated with different hook pairs (pack1/unpack1
                 for 'net', pack2/unpack2 for 'bar'), while an intermediate function ('foo')
                 has no hooks. This forms a call chain: net → foo → bar, with hooks at two
                 levels. The test verifies that both hook pairs are correctly invoked during
                 backward pass and applied to their respective saved tensors.
    Expectation: The computed gradients for x1, x2, and p match the expected values derived
                 from tensors unpacked by their corresponding hooks, confirming that nested
                 saved tensors hooks operate independently and correctly in a multi-level
                 function call hierarchy.
    """
    @register_saved_tensors_hooks(pack2, unpack2)
    def bar(x, p):
        return ops.pow(x, p)

    def foo(x1, x2, p):
        return bar(x1 * x2, p)

    @register_saved_tensors_hooks(pack1, unpack1)
    def net(x1, x2, p):
        return foo(x1, x2, p)

    out = ms.jit(ms.grad(net, grad_position=(0, 1, 2)))(x1, x2, p)

    np_x = np_x1 * np_x2
    np_y = np.power(np_x, np_p)

    unpacked_x1 = np_x1 + NUMBER_2 + NUMBER_3
    unpacked_x2 = np_x2 + NUMBER_2 + NUMBER_3
    unpacked_x = np_x + NUMBER_4 + NUMBER_5
    unpacked_p = np_p + NUMBER_4 + NUMBER_5
    unpacked_y = np_y + NUMBER_4 + NUMBER_5

    expected_dx = unpacked_p * np.power(unpacked_x, unpacked_p - 1)
    expected_dx1 = unpacked_x2 * expected_dx
    expected_dx2 = unpacked_x1 * expected_dx
    expected_dp = unpacked_y * np.log(unpacked_x)

    assert np.allclose(out[0].asnumpy(), expected_dx1)
    assert np.allclose(out[1].asnumpy(), expected_dx2)
    assert np.allclose(out[2].asnumpy(), expected_dp)


class SavedTensorsHooksOnConstruct1(nn.Cell):
    def __init__(self):
        super().__init__()
        self.p = Parameter(Tensor(np_p, dtype=mstype.float32))

    def bar(self, x1, x2):
        return ops.pow(x1 * x2, self.p)
  
    def foo(self, x1, x2):
        return self.bar(x1, x2)

    @register_saved_tensors_hooks(pack1, unpack1)
    def construct(self, x1, x2):
        return self.foo(x1, x2)


class SavedTensorsHooksOnConstruct2(nn.Cell):
    def __init__(self):
        super().__init__()
        self.p = Parameter(Tensor(np_p, dtype=mstype.float32))

    def bar(self, x):
        return ops.pow(x, self.p)

    def foo(self, x1, x2):
        return self.bar(x1 * x2)

    @register_saved_tensors_hooks(pack1, unpack1)
    def construct(self, x1, x2):
        return self.foo(x1, x2)


class SavedTensorsHooksOnFoo(nn.Cell):
    def __init__(self):
        super().__init__()
        self.p = Parameter(Tensor(np_p, dtype=mstype.float32))

    def bar(self, x1, x2):
        return ops.pow(x1 * x2, self.p)

    @register_saved_tensors_hooks(pack1, unpack1)
    def foo(self, x1, x2):
        return self.bar(x1, x2)

    def construct(self, x1, x2):
        return self.foo(x1, x2)


class SavedTensorsHooksOnBar(nn.Cell):
    def __init__(self):
        super().__init__()
        self.p = Parameter(Tensor(np_p, dtype=mstype.float32))

    @register_saved_tensors_hooks(pack1, unpack1)
    def bar(self, x1, x2):
        return ops.pow(x1 * x2, self.p)

    def foo(self, x1, x2):
        return self.bar(x1, x2)

    def construct(self, x1, x2):
        return self.foo(x1, x2)


@arg_mark(plat_marks=['cpu_linux'], level_mark='level0', card_mark='onecard', essential_mark='essential')
@pytest.mark.parametrize('net_cls', [
    SavedTensorsHooksOnConstruct1,
    SavedTensorsHooksOnConstruct2,
    SavedTensorsHooksOnFoo,
    SavedTensorsHooksOnBar,
])
def test_saved_tensors_hooks_on_cell(net_cls):
    """
    Feature: saved tensors hooks.
    Description: Test saved tensors hooks applied to different methods (construct, foo, or bar)
                 of an nn.Cell. Verifies that hooks work correctly regardless of which method
                 in the call chain is decorated.
    Expectation: The computed gradients for inputs and parameters match the expected values
                 derived from unpacked tensors, confirming that hooks function properly
                 when applied to any method in a Cell.
    """
    net = net_cls()
    out = ms.jit(ms.grad(net, grad_position=(0, 1), weights=net.trainable_params()))(x1, x2)
    np_x = np_x1 * np_x2
    np_y = np.power(np_x, np_p)

    unpacked_x1 = np_x1 + NUMBER_2 + NUMBER_3
    unpacked_x2 = np_x2 + NUMBER_2 + NUMBER_3
    unpacked_x = np_x + NUMBER_2 + NUMBER_3
    unpacked_p = np_p + NUMBER_2 + NUMBER_3
    unpacked_y = np_y + NUMBER_2 + NUMBER_3

    expected_dx = unpacked_p * np.power(unpacked_x, unpacked_p - 1)
    expected_dx1 = unpacked_x2 * expected_dx
    expected_dx2 = unpacked_x1 * expected_dx
    expected_dp = unpacked_y * np.log(unpacked_x)

    assert np.allclose(out[0][0].asnumpy(), expected_dx1)
    assert np.allclose(out[0][1].asnumpy(), expected_dx2)
    assert np.allclose(out[1][0].asnumpy(), expected_dp)


@arg_mark(plat_marks=['cpu_linux'], level_mark='level0', card_mark='onecard', essential_mark='essential')
def test_saved_tensors_hooks_on_inner_method_only():
    """
    Feature: saved tensors hooks.
    Description: Test saved tensors hooks applied only to an inner method ('bar') of an nn.Cell,
                 while the 'construct' method remains undecorated and no Cell-level hook is registered.
                 The forward pass calls 'bar' indirectly through 'foo', verifying that hooks on
                 non-construct methods are still correctly invoked during gradient computation.
    Expectation: The computed gradients for inputs (x1, x2) and the trainable parameter (p) match
                 the expected values derived from tensors unpacked by the hook on 'bar',
                 confirming that saved tensors hooks work correctly on internal Cell methods.
    """
    class Net(nn.Cell):
        def __init__(self):
            super().__init__()
            self.p = Parameter(Tensor(np_p, dtype=mstype.float32))

        @register_saved_tensors_hooks(pack1, unpack1)
        def bar(self, x):
            return ops.pow(x, self.p)

        def foo(self, x1, x2):
            return self.bar(x1 * x2)

        def construct(self, x1, x2):
            return self.foo(x1, x2)

    net = Net()
    out = ms.jit(ms.grad(net, grad_position=(0, 1), weights=net.trainable_params()))(x1, x2)
    np_x = np_x1 * np_x2
    np_y = np.power(np_x, np_p)

    unpacked_x = np_x + NUMBER_2 + NUMBER_3
    unpacked_p = np_p + NUMBER_2 + NUMBER_3
    unpacked_y = np_y + NUMBER_2 + NUMBER_3

    expected_dx = unpacked_p * np.power(unpacked_x, unpacked_p - 1)
    expected_dx1 = np_x2 * expected_dx
    expected_dx2 = np_x1 * expected_dx
    expected_dp = unpacked_y * np.log(unpacked_x)

    assert np.allclose(out[0][0].asnumpy(), expected_dx1)
    assert np.allclose(out[0][1].asnumpy(), expected_dx2)
    assert np.allclose(out[1][0].asnumpy(), expected_dp)


@arg_mark(plat_marks=['cpu_linux'], level_mark='level0', card_mark='onecard', essential_mark='essential')
def test_saved_tensors_hooks_on_cell_with_multi_level_hooks():
    """
    Feature: saved tensors hooks.
    Description: Test multi-level saved tensors hooks in an nn.Cell, where both the 'construct'
                 method (with pack1/unpack1) and an inner method 'bar' (with pack2/unpack2)
                 are decorated. This verifies that hooks at different levels of the method call
                 chain are correctly applied during gradient computation.
    Expectation: The computed gradients for inputs (x1, x2) and the trainable parameter (p) match
                 the expected values derived from tensors unpacked by their respective hooks,
                 confirming that nested hook registrations work correctly in Cell-based models.
    """
    class Net(nn.Cell):
        def __init__(self):
            super().__init__()
            self.p = Parameter(Tensor(np_p, dtype=mstype.float32))

        @register_saved_tensors_hooks(pack2, unpack2)
        def bar(self, x):
            return ops.pow(x, self.p)

        def foo(self, x1, x2):
            return self.bar(x1 * x2)

        @register_saved_tensors_hooks(pack1, unpack1)
        def construct(self, x1, x2):
            return self.foo(x1, x2)

    net = Net()
    out = ms.jit(ms.grad(net, grad_position=(0, 1),  weights=net.trainable_params()))(x1, x2)

    np_x = np_x1 * np_x2
    np_y = np.power(np_x, np_p)

    unpacked_x1 = np_x1 + NUMBER_2 + NUMBER_3
    unpacked_x2 = np_x2 + NUMBER_2 + NUMBER_3
    unpacked_x = np_x + NUMBER_4 + NUMBER_5
    unpacked_p = np_p + NUMBER_4 + NUMBER_5
    unpacked_y = np_y + NUMBER_4 + NUMBER_5

    expected_dx = unpacked_p * np.power(unpacked_x, unpacked_p - 1)
    expected_dx1 = unpacked_x2 * expected_dx
    expected_dx2 = unpacked_x1 * expected_dx
    expected_dp = unpacked_y * np.log(unpacked_x)

    assert np.allclose(out[0][0].asnumpy(), expected_dx1)
    assert np.allclose(out[0][1].asnumpy(), expected_dx2)
    assert np.allclose(out[1][0].asnumpy(), expected_dp)


def grad_jit_net_reg_over_jit(x1, x2, p):
    @register_saved_tensors_hooks(pack2, unpack2)
    def bar(x, p):
        return ops.pow(x, p)

    def foo(x1, x2, p):
        return bar(x1 * x2, p)

    @register_saved_tensors_hooks(pack1, unpack1)
    @ms.jit
    def net(x1, x2, p):
        return foo(x1, x2, p)

    return net(x1, x2, p)

def grad_jit_net_jit_over_reg(x1, x2, p):
    @register_saved_tensors_hooks(pack2, unpack2)
    def bar(x, p):
        return ops.pow(x, p)

    def foo(x1, x2, p):
        return bar(x1 * x2, p)

    @ms.jit
    @register_saved_tensors_hooks(pack1, unpack1)
    def net(x1, x2, p):
        return foo(x1, x2, p)

    return net(x1, x2, p)


class GradJitNetRegOverJit(nn.Cell):
    def __init__(self) -> None:
        super().__init__()
        self.p = Parameter(Tensor(np_p, dtype=mstype.float32))

    @register_saved_tensors_hooks(pack2, unpack2)
    def bar(self, x):
        return ops.pow(x, self.p)

    def foo(self, x1, x2):
        return self.bar(x1 * x2)

    @register_saved_tensors_hooks(pack1, unpack1)
    @ms.jit
    def construct(self, x1, x2):
        return self.foo(x1, x2)

class GradJitNetRegJitOverReg(nn.Cell):
    def __init__(self) -> None:
        super().__init__()
        self.p = Parameter(Tensor(np_p, dtype=mstype.float32))

    @register_saved_tensors_hooks(pack2, unpack2)
    def bar(self, x):
        return ops.pow(x, self.p)

    def foo(self, x1, x2):
        return self.bar(x1 * x2)

    @ms.jit
    @register_saved_tensors_hooks(pack1, unpack1)
    def construct(self, x1, x2):
        return self.foo(x1, x2)


@arg_mark(plat_marks=['cpu_linux'], level_mark='level0', card_mark='onecard', essential_mark='essential')
@pytest.mark.parametrize('net', [grad_jit_net_reg_over_jit, grad_jit_net_jit_over_reg])
def test_saved_tensors_hooks_grad_jit(net):
    """
    Feature: saved tensors hooks
    Description: Test gradient computation with saved tensors hooks under two decorator orders:
                 (1) @register_saved_tensors_hooks applied before @ms.jit (reg-over-jit),
                 (2) @ms.jit applied before @register_saved_tensors_hooks (jit-over-reg).
                 Verifies that hooks are correctly preserved and invoked during backward pass
                 regardless of decorator stacking order in function-style networks.
    Exception: The computed gradients for x1, x2, and p match the expected values derived from
               unpacked tensors processed by the registered pack/unpack hooks.
    """
    out = ms.grad(net, grad_position=(0, 1, 2))(x1, x2, p)

    np_x = np_x1 * np_x2
    np_y = np.power(np_x, np_p)

    unpacked_x1 = np_x1 + NUMBER_2 + NUMBER_3
    unpacked_x2 = np_x2 + NUMBER_2 + NUMBER_3
    unpacked_x = np_x + NUMBER_4 + NUMBER_5
    unpacked_p = np_p + NUMBER_4 + NUMBER_5
    unpacked_y = np_y + NUMBER_4 + NUMBER_5

    expected_dx = unpacked_p * np.power(unpacked_x, unpacked_p - 1)
    expected_dx1 = unpacked_x2 * expected_dx
    expected_dx2 = unpacked_x1 * expected_dx
    expected_dp = unpacked_y * np.log(unpacked_x)

    print(out)

    assert np.allclose(out[0].asnumpy(), expected_dx1)
    assert np.allclose(out[1].asnumpy(), expected_dx2)
    assert np.allclose(out[2].asnumpy(), expected_dp)

@arg_mark(plat_marks=['cpu_linux'], level_mark='level0', card_mark='onecard', essential_mark='essential')
@pytest.mark.parametrize('net_cls', [GradJitNetRegOverJit, GradJitNetRegJitOverReg])
def test_saved_tensors_hooks_grad_jit_on_cell(net_cls):
    """
    Feature: saved tensors hooks
    Description: Test gradient computation with saved tensors hooks in nn.Cell under two decorator orders:
                 (1) @register_saved_tensors_hooks applied before @ms.jit on construct (reg-over-jit),
                 (2) @ms.jit applied before @register_saved_tensors_hooks on construct (jit-over-reg).
                 Validates that hooks are correctly attached to the underlying function and survive
                 JIT compilation in object-oriented networks.
    Exception: The computed gradients for inputs (x1, x2) and trainable parameter (p) match the expected
               values derived from unpacked tensors processed by the registered pack/unpack hooks.
    """
    net = net_cls()
    out = ms.grad(net, grad_position=(0, 1), weights=net.trainable_params())(x1, x2)

    np_x = np_x1 * np_x2
    np_y = np.power(np_x, np_p)

    unpacked_x1 = np_x1 + NUMBER_2 + NUMBER_3
    unpacked_x2 = np_x2 + NUMBER_2 + NUMBER_3
    unpacked_x = np_x + NUMBER_4 + NUMBER_5
    unpacked_p = np_p + NUMBER_4 + NUMBER_5
    unpacked_y = np_y + NUMBER_4 + NUMBER_5

    expected_dx = unpacked_p * np.power(unpacked_x, unpacked_p - 1)
    expected_dx1 = unpacked_x2 * expected_dx
    expected_dx2 = unpacked_x1 * expected_dx
    expected_dp = unpacked_y * np.log(unpacked_x)

    assert np.allclose(out[0][0].asnumpy(), expected_dx1)
    assert np.allclose(out[0][1].asnumpy(), expected_dx2)
    assert np.allclose(out[1][0].asnumpy(), expected_dp)


@arg_mark(plat_marks=['cpu_linux'], level_mark='level0', card_mark='onecard', essential_mark='essential')
def test_cell_register_saved_tensors_hooks_via_api():
    """
    Feature: saved tensors hooks.
    Description: Test registering saved tensors hooks on an nn.Cell using the instance method
                 `register_saved_tensors_hooks`. The hook is applied to the entire forward
                 pass (i.e., the construct method), and no per-method decorators are used.
    Expectation: The computed gradients for inputs and parameters match the expected values
                 derived from tensors unpacked by the registered hooks, confirming that
                 the Cell-level hook API works correctly.
    """
    class MulPowerNet(Cell):
        def __init__(self) -> None:
            super().__init__()
            self.p = Parameter(Tensor(np_p, dtype=mstype.float32))

        def bar(self, x):
            return ops.pow(x, self.p)

        def foo(self, x1, x2):
            return self.bar(x1 * x2)

        def construct(self, x1, x2):
            return self.foo(x1, x2)

    net = MulPowerNet()
    net.register_saved_tensors_hooks(pack1, unpack1)
    out = ms.jit(ms.grad(net, grad_position=(0, 1), weights=net.trainable_params()))(x1, x2)

    np_x = np_x1 * np_x2
    np_y = np.power(np_x, np_p)

    unpacked_x1 = np_x1 + NUMBER_2 + NUMBER_3
    unpacked_x2 = np_x2 + NUMBER_2 + NUMBER_3
    unpacked_x = np_x + NUMBER_2 + NUMBER_3
    unpacked_p = np_p + NUMBER_2 + NUMBER_3
    unpacked_y = np_y + NUMBER_2 + NUMBER_3

    expected_dx = unpacked_p * np.power(unpacked_x, unpacked_p - 1)
    expected_dx1 = unpacked_x2 * expected_dx
    expected_dx2 = unpacked_x1 * expected_dx
    expected_dp = unpacked_y * np.log(unpacked_x)

    assert np.allclose(out[0][0].asnumpy(), expected_dx1)
    assert np.allclose(out[0][1].asnumpy(), expected_dx2)
    assert np.allclose(out[1][0].asnumpy(), expected_dp)


@arg_mark(plat_marks=['cpu_linux'], level_mark='level0', card_mark='onecard', essential_mark='essential')
def test_cell_register_saved_tensors_hooks_mixed_registration():
    """
    Feature: saved tensors hooks.
    Description: Test mixed registration of saved tensors hooks: one hook is applied to the
                 'bar' method via decorator (@register_saved_tensors_hooks), and another hook
                 is applied to the entire Cell via the instance method `register_saved_tensors_hooks`.
                 This verifies that method-level and Cell-level hooks can coexist and are both
                 correctly invoked during backward computation.
    Expectation: The computed gradients match the expected values derived from tensors unpacked
                 by their respective hooks, confirming correct behavior under mixed hook registration.
    """
    class MulPowerNet(Cell):
        def __init__(self) -> None:
            super().__init__()
            self.p = Parameter(Tensor(np_p, dtype=mstype.float32))

        @register_saved_tensors_hooks(pack2, unpack2)
        def bar(self, x):
            return ops.pow(x, self.p)

        def foo(self, x1, x2):
            return self.bar(x1 * x2)

        def construct(self, x1, x2):
            return self.foo(x1, x2)

    net = MulPowerNet()
    net.register_saved_tensors_hooks(pack1, unpack1)
    out = ms.jit(ms.grad(net, grad_position=(0, 1), weights=net.trainable_params()))(x1, x2)

    np_x = np_x1 * np_x2
    np_y = np.power(np_x, np_p)

    unpacked_x1 = np_x1 + NUMBER_2 + NUMBER_3
    unpacked_x2 = np_x2 + NUMBER_2 + NUMBER_3
    unpacked_x = np_x + NUMBER_4 + NUMBER_5
    unpacked_p = np_p + NUMBER_4 + NUMBER_5
    unpacked_y = np_y + NUMBER_4 + NUMBER_5

    expected_dx = unpacked_p * np.power(unpacked_x, unpacked_p - 1)
    expected_dx1 = unpacked_x2 * expected_dx
    expected_dx2 = unpacked_x1 * expected_dx
    expected_dp = unpacked_y * np.log(unpacked_x)

    assert np.allclose(out[0][0].asnumpy(), expected_dx1)
    assert np.allclose(out[0][1].asnumpy(), expected_dx2)
    assert np.allclose(out[1][0].asnumpy(), expected_dp)
