mindspore.mint.argmax
=====================

.. py:function:: mindspore.mint.argmax(input) -> Tensor

    返回输入Tensor最大值索引。

    参数：
        - **input** (Tensor) - 输入tensor。

    返回：
        Tensor。

    .. py:function:: mindspore.mint.argmax(input, dim, keepdim=False) -> Tensor
        :noindex:

    返回输入tensor在指定轴上的最大值索引。

    参数：
        - **input** (Tensor) - 输入tensor。
        - **dim** (int) - 指定计算轴。
        - **keepdim** (bool，可选) - 输出tensor是否保留指定轴。默认 ``False`` 。

    返回：
        Tensor，输出为指定轴上输入tensor最大值的索引。

    异常：
        - **ValueError** - 如果 `dim` 的设定值超出了范围。
