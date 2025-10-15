/**
 * Copyright 2025 Huawei Technologies Co., Ltd
 *
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 * http://www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 */

#include "pybind_api/ir/tensor/tensor_storage_info.h"

#include <utility>
#include <algorithm>
#include <map>

#include "include/runtime/pipeline/pipeline.h"
#include "mindspore/ops/view/view_strides_calculator.h"
#include "pybind_api/ir/tensor/storage/storage_py.h"
#include "pyboost/pyboost_utils.h"
#include "pynative/utils/runtime/op_runner.h"

namespace mindspore::tensor {
TensorPtr ModifyStorageInfo::TensorSet_(tensor::TensorPy &tensor, pynative::ParserArgs &parse_args) {
  TensorPtr base_tensor = tensor.GetTensor();
  runtime::Pipeline::Get().WaitForward();
  MS_EXCEPTION_IF_NULL(base_tensor);
  base_tensor->set_need_pipeline_sync(true);
  const auto &dtype = base_tensor->data_type();
  const auto &data_item_size = base_tensor->DataItemSize();
  const auto &base_device_address = std::dynamic_pointer_cast<device::DeviceAddress>(base_tensor->device_address());
  const auto &base_device_type = base_device_address->GetDeviceType();
  const auto &device_context = runtime::OpRunner::GetDeviceContext(base_device_type);

  switch (parse_args.GetOvertLoadIndex()) {
    case 0: {
      // Set()
      auto source_device_address = device_context->device_res_manager_->CreateDeviceAddress(
        nullptr, 0, {0}, DEFAULT_FORMAT, dtype, device::GetDeviceNameByType(base_device_type),
        base_device_address->stream_id());
      MS_EXCEPTION_IF_NULL(source_device_address);
      base_tensor->set_(std::move(source_device_address), nullptr, {0});
      break;
    }
    case 1: {
      // Set(storage source)
      const Storage &source_storage = StoragePy_Unpack(parse_args.arg_list_[0]);
      const auto &source_dtype = source_storage.GetTypeId();
      if (source_dtype != dtype) {
        MS_LOG(EXCEPTION) << "Expected a Storage of type " << TypeIdToString(dtype) << "but got type "
                          << TypeIdToString(source_dtype) << "for argument 0 'storage'";
      }
      int64_t bytes_size = source_storage.NBytes();
      std::string device_name = source_storage.device();
      int64_t new_size = static_cast<int64_t>(source_storage.NBytes() / data_item_size);
      auto source_device_address = device_context->device_res_manager_->CreateDeviceAddress(
        nullptr, bytes_size, {new_size}, DEFAULT_FORMAT, source_dtype, device_name, source_storage.GetStreamId());
      MS_EXCEPTION_IF_NULL(source_device_address);
      source_device_address->set_device_pointer(source_storage.GetDevicePointer());
      auto new_storage_info =
        ops::CheckSetStorageInfo(base_device_address, 0, {new_size}, {1}, device_name, bytes_size, source_dtype);
      base_tensor->set_(std::move(source_device_address), new_storage_info, {new_size});
      break;
    }
    case 2: {
      // Set(storage source, int storage_offset, tuple[int]|list[int] size, tuple[int]|list[int] stride=None)
      int64_t storage_offset = py::cast<int64_t>(py::reinterpret_borrow<py::object>(parse_args.arg_list_[1]));
      const std::vector<int64_t> &shape =
        py::cast<std::vector<int64_t>>(py::cast<py::list>(py::reinterpret_borrow<py::object>(parse_args.arg_list_[2])));
      std::vector<int64_t> stride;
      if (parse_args.arg_list_[3] == Py_None) {
        stride = ops::GetOriStrides(shape);
      } else {
        stride = py::cast<std::vector<int64_t>>(
          py::cast<py::list>(py::reinterpret_borrow<py::object>(parse_args.arg_list_[3])));
      }
      const Storage &source_storage = StoragePy_Unpack(parse_args.arg_list_[0]);
      const auto &source_dtype = source_storage.GetTypeId();
      if (source_dtype != dtype) {
        MS_LOG(EXCEPTION) << "Expected a Storage of type " << TypeIdToString(dtype) << "but got type "
                          << TypeIdToString(source_dtype) << "for argument 0 'storage'";
      }
      int64_t bytes_size = source_storage.NBytes();
      std::string device_name = source_storage.device();
      auto source_device_address = device_context->device_res_manager_->CreateDeviceAddress(
        nullptr, bytes_size, shape, DEFAULT_FORMAT, source_dtype, device_name, source_storage.GetStreamId());
      MS_EXCEPTION_IF_NULL(source_device_address);
      source_device_address->set_device_pointer(source_storage.GetDevicePointer());
      auto new_storage_info = ops::CheckSetStorageInfo(base_device_address, storage_offset, shape, stride, device_name,
                                                       bytes_size, source_dtype);
      base_tensor->set_(std::move(source_device_address), new_storage_info, shape);
      break;
    }
    case 3: {
      // Set(tensor source)
      PyType<TensorPy> *tensor_tmp = (PyType<TensorPy> *)parse_args.arg_list_[0];
      TensorPtr source_tensor = tensor_tmp->value.GetTensor();
      const auto &source_dtype = source_tensor->data_type();
      if (source_dtype != dtype) {
        MS_LOG(EXCEPTION) << "Could not set tensor of type " << TypeIdToString(source_dtype) << "to a tensor of type "
                          << TypeIdToString(dtype);
      }
      const auto &device_address = std::dynamic_pointer_cast<device::DeviceAddress>(source_tensor->device_address());
      int64_t bytes_size = device_address->GetSize();
      const auto &device_type = device_address->GetDeviceType();
      const std::string &device_name = device::GetDeviceNameByType(device_type);
      int64_t storage_offset = source_tensor->storage_offset();
      const std::vector<int64_t> &shape = source_tensor->shape_c();
      const std::vector<int64_t> &stride = source_tensor->stride();
      auto source_device_address = device_context->device_res_manager_->CreateDeviceAddress(
        nullptr, device_address->GetSize(), shape, DEFAULT_FORMAT, source_dtype, device_name,
        device_address->stream_id());
      MS_EXCEPTION_IF_NULL(source_device_address);
      source_device_address->set_device_pointer(device_address->device_pointer());
      auto new_storage_info = ops::CheckSetStorageInfo(base_device_address, storage_offset, shape, stride, device_name,
                                                       bytes_size, source_dtype);
      base_tensor->set_(std::move(source_device_address), new_storage_info, shape);
      break;
    }
    case 4: {
      // Set(tensor source, int storage_offset, tuple[int]|list[int] size, tuple[int]|list[int] stride=None)
      int64_t storage_offset = py::cast<int64_t>(py::reinterpret_borrow<py::object>(parse_args.arg_list_[1]));
      const std::vector<int64_t> &shape =
        py::cast<std::vector<int64_t>>(py::cast<py::list>(py::reinterpret_borrow<py::object>(parse_args.arg_list_[2])));
      std::vector<int64_t> stride;
      if (parse_args.arg_list_[3] == Py_None) {
        stride = ops::GetOriStrides(shape);
      } else {
        stride = py::cast<std::vector<int64_t>>(
          py::cast<py::list>(py::reinterpret_borrow<py::object>(parse_args.arg_list_[3])));
      }
      PyType<TensorPy> *tensor_tmp = (PyType<TensorPy> *)parse_args.arg_list_[0];
      TensorPtr source_tensor = tensor_tmp->value.GetTensor();
      bool is_contiguous = source_tensor->is_contiguous();
      if (!is_contiguous) {
        MS_LOG(EXCEPTION) << "passed in tensor to be used as storage must ben contigous";
      }
      const auto &source_dtype = source_tensor->data_type();
      if (source_dtype != dtype) {
        MS_LOG(WARNING) << "set tensor of type " << TypeIdToString(source_dtype) << "to a tensor of type "
                        << TypeIdToString(dtype);
      }
      const auto &device_address = std::dynamic_pointer_cast<device::DeviceAddress>(source_tensor->device_address());
      int64_t bytes_size = device_address->GetSize();
      const auto &device_type = device_address->GetDeviceType();
      const std::string &device_name = device::GetDeviceNameByType(device_type);
      int64_t ori_offset = source_tensor->storage_offset();
      storage_offset += ori_offset;
      auto source_device_address = device_context->device_res_manager_->CreateDeviceAddress(
        nullptr, device_address->GetSize(), shape, DEFAULT_FORMAT, source_dtype, device_name,
        device_address->stream_id());
      MS_EXCEPTION_IF_NULL(source_device_address);
      source_device_address->set_device_pointer(device_address->device_pointer());
      auto new_storage_info = ops::CheckSetStorageInfo(base_device_address, storage_offset, shape, stride, device_name,
                                                       bytes_size, source_dtype);
      base_tensor->set_(std::move(source_device_address), new_storage_info, shape);
      break;
    }
    default:
      MS_LOG(EXCEPTION) << "Parse function signture error";
      break;
  }
  base_tensor->set_need_pipeline_sync(true);
  base_tensor->set_contiguous_callback([](const DeviceAddressPtr &source_device_address) -> DeviceAddressPtr {
    return kernel::pyboost::PyBoostUtils::ContiguousByDeviceAddress(source_device_address);
  });
  return base_tensor;
}
}  // namespace mindspore::tensor
