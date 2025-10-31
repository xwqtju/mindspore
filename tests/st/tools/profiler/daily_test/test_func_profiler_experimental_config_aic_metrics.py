import os
import tempfile

import mindspore as ms
from mindspore import context
from mindspore.profiler import ProfilerLevel, AicoreMetrics

from tests.mark_utils import arg_mark
from tests.st.tools.profiler.model_zoo import TinyTransformer
from tests.st.tools.profiler.fake_dataset import FakeDataset
from tests.st.tools.profiler.daily_test.profiler_check import MSProfilerChecker


def collect_profiler_data(tmpdir):
    """
    Collect profiler data.
    """
    experimental_config = ms.profiler._ExperimentalConfig(
        profiler_level=ProfilerLevel.Level2,
        aic_metrics=AicoreMetrics.MemoryAccess,
    )
    schedule = ms.profiler.schedule(wait=0, warmup=0, active=4, repeat=1, skip_first=0)
    profile = ms.profiler.profile(schedule=schedule,
                                  on_trace_ready=ms.profiler.tensorboard_trace_handler(dir_name=tmpdir),
                                  experimental_config=experimental_config)
    net = TinyTransformer(d_model=2, nhead=1, num_encoder_layers=1, num_decoder_layers=1, dim_feedforward=4)
    nlp_dataset = FakeDataset.create_fake_nlp_dataset(seq_len=1, batch_size=1, d_model=2, tgt_len=1, num_samples=4)
    profile.start()
    for src, tgt in nlp_dataset:
        net(src, tgt)
        profile.step()
    profile.stop()


@arg_mark(plat_marks=['platform_ascend910b'], level_mark='level0', card_mark='onecard', essential_mark='essential')
def test_func_profiler_resnet50_aic_metrics_memory_access_l2():
    with tempfile.TemporaryDirectory() as tmpdir:
        collect_profiler_data(tmpdir)
        prof_config = {"output_path": tmpdir, "pynative_step": True}
        prof_check = MSProfilerChecker(prof_config, 1, check_step_id=[0, 1, 2, 3])
        prof_check()
