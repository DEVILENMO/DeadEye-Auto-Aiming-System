# coding: utf-8
# cython: language_level=3
"""
占位鼠标控制模块。

框架只规定接口（``move_mouse`` 是**相对**位移，``click_left_button`` 是左键按下），
具体怎么把动作送进系统输入栈由使用者自己实现——这个占位实现只打印提示，不真的动鼠标。

想接自己的实现：继承 :class:`MouseControlModule` 放进 ``deadeye/execution_module/``
（或其子包），界面在「控制」段扫描到它就会自动列出来。
"""
from pynput import mouse

from deadeye.base.modules import MouseControlModule


class SimpleMouseController(MouseControlModule):
    """占位实现：把 move_mouse / click_left_button 的调用打印出来。"""

    def __init__(self):
        super(SimpleMouseController).__init__()
        self.mc = mouse.Controller()

    def click_left_button(self):
        print('You are required to implement a mouse click function yourself')

    def move_mouse(self, x: int, y: int):
        print('You are required to implement a mouse move function yourself')
