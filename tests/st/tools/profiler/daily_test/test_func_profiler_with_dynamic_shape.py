import os
import tempfile

from mindspre import context

from tests.mark_utils import arg_mark
from tests.st.tools.profiler.daily_test.profiler_check import MSProfilerChecker


@arg_mark(plat_marks=['platform_ascend910b'], level_mark='level0', card_mark='onecard', essential_mark='essential')
def test_func_profiler_host_ops_dynamic_data_01():
    with tempfile.TemporaryDirectory() as tmpdir:
        context.set_context(mode=context.GRAPH_MODE, device_target="Ascend")
        context.set_context(jit_level="O0")
        ret = os.system(f"python ./run_net_with_dynamic.py --output_path {tmpdir}")
        assert ret == 0
        prof_config = {"output_path": tmpdir, "profiler_memory": True, "profiler_level": 2, "hbm": True, "pcie": True,
                       "minddata": False}
        prof_check = MSProfilerChecker(prof_config, 1)
        prof_check()
