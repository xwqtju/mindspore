mindspore.mint.argmin
=====================

.. py:function:: mindspore.mint.argmin(input, dim=None, keepdim=False)

    返回输入tensor在指定维度上的最小值索引。

    参数：
        - **input** (Tensor) - 输入tensor。
        - **dim** (Union[int, None]，可选) - 指定计算维度。如果为 ``None`` ，则返回扁平化input的最小值索引。默认 ``None`` 。
        - **keepdim** (bool，可选) - 输出tensor是否保留维度。如果 `dim` 为 ``None`` ，忽略该选项。默认 ``False`` 。

    返回：
        Tensor，指定维度上输入tensor最小值的索引。

    异常：
        - **ValueError** - 如果 `dim` 的设定值超出了范围。
