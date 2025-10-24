mindspore.mint.histc
====================

.. py:function:: mindspore.mint.histc(input, bins=100, min=0, max=0)

    计算输入tensor的直方图。

    元素被分类到 `min` 和 `max` 之间的等宽箱中。
    如果 `min` 和 `max` 均为0，则使用数据的最小值和最大值。

    低于最小值和高于最大值的元素将被忽略。

    .. warning::
        如果 `input` 是mindspore.int64，有效取值在mindspore.int32范围内，超出范围可能产生精度误差。

    参数：
        - **input** (Tensor) - 输入tensor。
        - **bins** (int, 可选) - 直方图箱的数量，可选。默认 ``100`` 。若指定，则必须为正数。
        - **min** (int, float, 可选) - 范围下限（含），可选。默认 ``0`` 。
        - **max** (int, float, 可选) - 范围上限（含），可选。默认 ``0`` 。

    返回：
        一维 Tensor，shape 为 :math:`(bins, )`，数据类型与 `input` 相同。

    异常：
        - **ValueError** - 如果属性 `min` > `max` 。
        - **ValueError** - 如果属性 `bins` <= 0。
