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

import numpy as np
import pytest
from tests.mark_utils import arg_mark

import mindspore as ms
import mindspore.nn as nn
from mindspore import Tensor, mint

class Set(nn.Cell):
    def construct(self, dst):
        dst.set_()
        return dst

class SetWithTensorOrStorage(nn.Cell):
    def construct(self, dst, src):
        dst.set_(src)
        return dst

class SetWithTensorOrStorageCustom(nn.Cell):
    def construct(self, dst, src, storage_offset, shape, stride=None):
        if stride is None:
            dst.set_(src, storage_offset, shape)
        else:
            dst.set_(src, storage_offset, shape, stride)
        return dst


@arg_mark(plat_marks=['platform_ascend', 'cpu_linux'],
          level_mark='level0',
          card_mark='onecard',
          essential_mark='essential')
@pytest.mark.parametrize('mode', [ms.PYNATIVE_MODE])
def test_tensor_set_(mode):
    """
    Feature: Tensor.set_
    Description: Verify the result of Tensor.set_
    Expectation: success
    """
    ms.set_context(mode=mode)

    set_func_with_no_args = Set()
    set_func_Storage = SetWithTensorOrStorage()
    set_func_Storage_Custom = SetWithTensorOrStorageCustom()

    t1 = Tensor([])
    np_input = np.arange(3*5*7*9).reshape(3, 5, 7, 9)
    t2 = Tensor(np_input)
    t3 = Tensor(np_input)

    # test set_()
    t3 = set_func_with_no_args(t3)
    assert np.allclose(t3.numel(), 0)

    # test set_(tensor source)
    t1 = set_func_Storage(t1, t2)
    assert np.allclose(t1.data_ptr(), t2.data_ptr())

    # test set(storage source, int storage_offset, tuple shape, tuple stride=None)
    shape = (9, 5, 7, 3)
    t1 = set_func_Storage_Custom(t1, t2.storage(), 0, shape)
    assert np.allclose(t1.shape, shape)

    # test set(storage source, int storage_offset, list shape, tuple stride=None)
    shape = [9, 5, 7, 3]
    t1 = set_func_Storage_Custom(t1, t2.storage(), 0, shape)
    assert np.allclose(t1.shape, shape)

    # test stride after set_
    stride = [105, 21, 3, 1]
    assert np.allclose(t1.stride(), stride)

    # test not contiguous
    stride = [110, 25, 5, 1]
    t1 = set_func_Storage_Custom(t1, t2.storage(), 0, shape, stride)
    assert np.allclose(t1.stride(), stride)

    # test arguemnt names
    t1.set_(t2.storage(), 0, shape=shape, stride=stride)
    assert np.allclose(t1.shape, shape)
    assert np.allclose(t1.stride(), stride)

    # when source is tensor
    t1 = Tensor([]) 
    t1.set_(source=t2)
    assert np.allclose(t1.data_ptr(), t2.data_ptr())

    # when source is storage
    t1.set_(source=t2.storage())
    assert np.allclose(t1.data_ptr(), t2.data_ptr())

    # when source is storage and other args also specified
    t1.set_(source=t2.storage(), storage_offset=0, shape=shape, stride=stride)
    assert np.allclose(t1.shape, shape)
    assert np.allclose(t1.stride(), stride)

    # if size changes, set_ will resize the storage inplace
    storage_offset = 0
    shape = (2, 2)
    t1 = Tensor([1, 2, 3, 4], dtype=ms.int32)
    t1 = SetWithTensorOrStorageCustom(t1, t1.storage(), storage_offset, shape)
    assert np.allclose(t1.storage_offset(), storage_offset)
    assert np.allclose(t1.storage().nbytes(), (storage_offset + shape[0] * shape[1]) * 4)

    #test bool value
    t1 = Tensor([True, True], dtype=ms.bool)
    t2 = Tensor([False, False], dtype=ms.bool)
    t1 = set_func_Storage(t1, t2)
    assert np.allclose(t1.data_ptr(), t2.data_ptr())


@arg_mark(plat_marks=['platform_ascend'],
          level_mark='level0',
          card_mark='onecard',
          essential_mark='essential')
@pytest.mark.parametrize('mode', [ms.PYNATIVE_MODE])
def test_tensor_set_errors(mode):
    """
    Feature: Tensor.set_
    Description: Verify the result of Tensor.set_ exception
    Expectation: success
    """
    ms.set_context(mode=mode)

    set_func_Storage = SetWithTensorOrStorage()
    set_func_Storage_Custom = SetWithTensorOrStorageCustom()

    np_input = np.arange(3*5*7*9).reshape(3, 5, 7, 9)
    t1 = Tensor(np_input)
    t2 = Tensor([1, 2, 3])

    #when offer shape ande stride are same as dst shape and stride
    with pytest.raises(RuntimeError) as err:
        set_func_Storage_Custom(t1, t2, 0, t1.shape)
    assert "out of bounds for source storage" in str(err.value)

    # change dtype
    np_input = np.arange(2*3).reshape(2*3)
    f_cpu = Tensor(np_input, dtype=ms.float32, device='CPU')
    d_cpu = Tensor(np_input, dtype=ms.float64, device='CPU')

    with pytest.raises(RuntimeError) :
        _ = set_func_Storage(f_cpu, d_cpu.storage())

    with pytest.raises(RuntimeError) :
        _ = set_func_Storage(f_cpu, d_cpu)

    with pytest.raises(RuntimeError) :
        _ = set_func_Storage_Custom(f_cpu, d_cpu.storage(), 0, d_cpu.shape, d_cpu.stride())

    # test change device error
    f_ascend = Tensor(np_input, dtype=ms.float32, device='CPU')
    f_ascend = f_ascend.to('Ascend')

    # cpu -> ascend
    with pytest.raises(RuntimeError) :
        _ = set_func_Storage(f_cpu, f_ascend.storage())

    with pytest.raises(RuntimeError) :
        _ = set_func_Storage(f_cpu, f_ascend)

    with pytest.raises(RuntimeError) :
        _ = set_func_Storage_Custom(f_cpu, f_ascend.storage(), 0, f_ascend.shape, f_ascend.stride())

    # ascend -> cpu
    with pytest.raises(RuntimeError) :
        _ = set_func_Storage(f_ascend, f_cpu.storage())

    with pytest.raises(RuntimeError) :
        _ = set_func_Storage(f_ascend, f_cpu)

    with pytest.raises(RuntimeError) :
        _ = set_func_Storage_Custom(f_ascend, f_cpu.storage(), 0, f_cpu.shape, f_cpu.stride())

    #test invalid args
    with pytest.raises(TypeError) as err:
        t2.set_(t1, 0)
    assert "Failed calling set_ with" in str(err.value)

    with pytest.raises(TypeError) as err:
        t2.set_(t1, 0, 0)
    assert "Failed calling set_ with" in str(err.value)


@arg_mark(plat_marks=['cpu_linux'],
          level_mark='level0',
          card_mark='onecard',
          essential_mark='essential')
@pytest.mark.parametrize('mode', [ms.PYNATIVE_MODE])
def test_inplace_copy_after_set_(mode):
    """
    Feature: Tensor.set_
    Description: Verify the inplace copy result after Tensor.set_ 
    Expectation: success
    """

    ms.set_device('CPU')
    ms.set_context(mode=mode)

    set_func_Storage_Custom = SetWithTensorOrStorageCustom()

    t1 = Tensor([1, 2, 3, 4, 5], dtype=ms.int32)
    storage = t1.storage()
    shape = t1.shape
    stride = t1.stride
    t2 = mint.empty((0,), dtype=t1.dtype, device=t1.device)

    t2 = set_func_Storage_Custom(t2, storage, 0, shape, stride)
    assert np.allclose(t1.asnumpy(), t2.asnumpy())

    t3 = Tensor([6, 7, 8, 9, 10], dtype=ms.int32)

    # test inplace copy_ after set_
    t2.copy_(t3)
    assert np.allclose(t2.asnumpy(), t3.asnumpy())
    assert np.allclose(t1.asnumpy(), t3.asnumpy())


@arg_mark(plat_marks=['platform_ascend'],
          level_mark='level0',
          card_mark='onecard',
          essential_mark='essential')
@pytest.mark.parametrize('mode', [ms.PYNATIVE_MODE])
def test_inplace_add_after_set_(mode):
    """
    Feature: Tensor.set_
    Description: Verify the inplace add result after Tensor.set_ 
    Expectation: success
    """

    ms.set_device('Ascend')
    ms.set_context(mode=mode)

    set_func_Storage_Custom = SetWithTensorOrStorageCustom()

    t1 = Tensor([1, 2, 3, 4, 5], dtype=ms.int32)
    t1 = t1.to('Ascend')
    storage = t1.storage()
    shape = t1.shape
    stride = t1.stride
    t2 = Tensor([1], dtype=ms.int32)
    t2 = t2.to('Ascend')

    t2 = set_func_Storage_Custom(t2, storage, 0, shape, stride)
    assert np.allclose(t1.asnumpy(), t2.asnumpy())

    np_add = np.array([2, 3, 4, 5, 6])

    # test inplace add_ after set_
    t2.add_(1)

    assert np.allclose(t2.asnumpy(), np_add)
    assert np.allclose(t1.asnumpy(), np_add)
