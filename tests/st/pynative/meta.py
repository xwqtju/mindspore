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
"""meta factory"""
import os
from mindspore import log as logger
from mindspore.communication.management import init
from mindspore.communication.management import release
from mindspore import context
from mindspore.communication.management import get_rank


class MetaFactory:
    def __init__(self):
        self._default_context()
        if 'ENABLE_SSL' in os.environ:
            if os.environ['ENABLE_SSL'].lower() == "true":
                self._default_ps_context(True)
            elif os.environ['ENABLE_SSL'].lower() == "false":
                self._default_ps_context(False)
            else:
                logger.info("unset ENABLE_SSL env.")
        else:
            self._default_ps_context(False)
        self._set_context_from_env()
        self.device_target = context.get_context('device_target')
        self.rank_size = None
        self.device_id = os.environ.get('DEVICE_ID')
        if self.device_id is not None:
            self.device_id = int(self.device_id)
        self.global_rank_id = None
        self._init_parallel()
        self._set_parallel_env()

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        return

    def __del__(self):
        self._release_parallel()

    @staticmethod
    def _default_context():
        context.set_context(mode=context.GRAPH_MODE)
        if 'CONTEXT_DEVICE_TARGET' in os.environ:
            context.set_context(device_target=os.environ['CONTEXT_DEVICE_TARGET'])
        else:
            raise RuntimeError

    @staticmethod
    def _default_ps_context(enable_ssl):
        security_ctx = {
            "config_file_path": os.path.join(os.path.dirname(__file__), "config.json"),
            "enable_ssl": enable_ssl,
            "client_password": "",
            "server_password": ""
        }
        context.set_ps_context(**security_ctx)

    @staticmethod
    def _set_context_from_env():
        mode_dict = {
            'GRAPH': context.GRAPH_MODE,
            'GRAPH_MODE': context.GRAPH_MODE,
            'CONTEXT.GRAPH_MODE': context.GRAPH_MODE,
            'PYNATIVE': context.PYNATIVE_MODE,
            'PYNATIVE_MODE': context.PYNATIVE_MODE,
            'CONTEXT.PYNATIVE_MODE': context.PYNATIVE_MODE
        }
        if 'CONTEXT_MODE' in os.environ:
            mode_key = os.environ['CONTEXT_MODE'].upper()
            context.set_context(mode=mode_dict[mode_key])
        if 'CONTEXT_DEVICE_TARGET' in os.environ:
            context.set_context(device_target=os.environ['CONTEXT_DEVICE_TARGET'])
        if 'CONTEXT_ENABLE_SPARSE' in os.environ:
            context.set_context(enable_sparse=True)
        # CONTEXT_JIT_LEVEL is only for jenkeins
        # export CONTEXT_JIT_LEVEL=O0 --> KBK: jit_level=O0
        # export CONTEXT_JIT_LEVEL=O1      : jit_level=O1
        # export CONTEXT_JIT_LEVEL=O2 --> GE : jit_level=O2
        # unset  CONTEXT_JIT_LEVEL default  :
        if "CONTEXT_JIT_LEVEL" not in os.environ:
            # not set default GE
            logger.info("910a:GE 910b:kbk dynamic_shape:kbk")
        elif os.environ.get("CONTEXT_JIT_LEVEL") == "O0":
            context.set_context(jit_config={"jit_level": "O0"})
        elif os.environ.get("CONTEXT_JIT_LEVEL") == "O1":
            context.set_context(jit_config={"jit_level": "O1"})
        elif os.environ.get("CONTEXT_JIT_LEVEL") == "O2":
            context.set_context(jit_config={"jit_level": "O2"})
        else:
            msg = "CONTEXT_JIT_LEVEL=O0/O1/O2 but get " + os.environ.get("CONTEXT_JIT_LEVEL")
            raise ValueError(msg)

    def _set_parallel_env(self):
        if 'RANK_SIZE' in os.environ:
            self.rank_size = int(os.environ['RANK_SIZE'])
            self.global_rank_id = get_rank()
            self.device_id = get_rank()

    def _init_parallel(self):
        self._init_parallel_flag = False
        if 'RANK_SIZE' in os.environ:
            init()
            self._init_parallel_flag = True

    def _release_parallel(self):
        if self._init_parallel_flag:
            release()

    @staticmethod
    def _save_graphs(save_graph_flag=0, save_graph_path="."):
        os.environ['MS_DEV_SAVE_GRAPHS'] = str(save_graph_flag)
        os.environ['MS_DEV_SAVE_GRAPHS_PATH'] = save_graph_path
