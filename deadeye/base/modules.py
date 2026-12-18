# coding: utf-8
# cython: language_level=3
import pyautogui

from deadeye.utils.math_tools import BoxKalmanFilter


class Target:
    """
    追踪目标：检测框由 BoxKalmanFilter 维护（等速模型，中心+尺寸）。

    生命周期字段由 TargetTracker 维护：
    - hits: 连续命中次数（达到 min_hits_to_confirm 后确认）
    - missed_frames: 连续漏检帧数（漏检期间由 KF 预测推进，超过上限删除）
    """

    def __init__(self, label, index, left_top, right_bottom):
        self.label = label
        self.index = index
        x1, y1 = left_top
        x2, y2 = right_bottom
        self.kf = BoxKalmanFilter((x1 + x2) * 0.5, (y1 + y2) * 0.5, x2 - x1, y2 - y1)
        self.left_top = left_top
        self.right_bottom = right_bottom
        self.raw_left_top = left_top
        self.raw_right_bottom = right_bottom
        self.hits = 1
        self.missed_frames = 0
        self.update_time = 0

    def predict(self):
        """漏检帧：KF 先验推进，missed_frames +1。"""
        cx, cy, w, h = self.kf.predict()
        self._sync_box(cx, cy, w, h)
        self.missed_frames += 1

    def update_position(self, left_top, right_bottom):
        """命中帧：KF 修正，missed_frames 清零、hits +1。"""
        x1, y1 = left_top
        x2, y2 = right_bottom
        self.raw_left_top = left_top
        self.raw_right_bottom = right_bottom
        cx, cy, w, h = self.kf.update((x1 + x2) * 0.5, (y1 + y2) * 0.5, x2 - x1, y2 - y1)
        self._sync_box(cx, cy, w, h)
        self.missed_frames = 0
        self.hits += 1
        self.update_time = 0

    def _sync_box(self, cx, cy, w, h):
        self.left_top = (int(round(cx - w * 0.5)), int(round(cy - h * 0.5)))
        self.right_bottom = (int(round(cx + w * 0.5)), int(round(cy + h * 0.5)))

    def __repr__(self):
        return f'label: {self.label}, id: {self.index}, box: {self.left_top}, {self.right_bottom}'


class DetectModule:
    def __init__(self):
        raise NotImplementedError('Subclass must implement this method.')

    def target_detect(self, img) -> list:
        raise NotImplementedError('Subclass must implement this method.')

    def on_exit(self):
        pass


class ExecutionModule:
    """
    执行模块：检测+追踪完成后，对当前帧与目标列表做后续动作（鼠标、写视频、电压输出等）。
    """
    def update_targets(self, image, target_list: list[Target]) -> None:
        raise NotImplementedError('Subclass must implement this method.')

    @staticmethod
    def calculate_view_range_start_pos(view_range, monitor_origin=(0, 0),
                                       monitor_size=None) -> tuple[int, int]:
        """视图左上角在虚拟屏幕坐标的位置（默认主屏中心）。

        monitor_origin: 所选显示器左上角；monitor_size: 其宽高（缺省取主屏）。
        """
        if monitor_size is not None:
            screen_width, screen_height = monitor_size
        else:
            screen_width, screen_height = pyautogui.size()
        origin_x, origin_y = monitor_origin
        left_top_x = int(origin_x + screen_width / 2 - view_range[0] / 2)
        left_top_y = int(origin_y + screen_height / 2 - view_range[1] / 2)
        return left_top_x, left_top_y

    def on_exit(self):
        pass


class MouseControlModule:
    def __init__(self):
        raise NotImplementedError('Subclass must implement this method.')

    def click_left_button(self):
        raise NotImplementedError('Subclass must implement this method.')

    def move_mouse(self, x: int, y: int):
        raise NotImplementedError('Subclass must implement this method.')

    # ------------------------------------------------ 同刻合并输出
    #
    # 多个输出源（瞄准环 / 压枪回放线程 / 自动扳机……）各自按自己的节奏调
    # move_mouse；开启合并后，同一时间窗（默认 1ms）内到达的所有相对位移
    # 会被累加成**一次**底层调用下发——输出源的节奏彼此完全解耦，
    # 底层驱动/系统输入栈每窗口只收到一条合并指令。

    def enable_output_merging(self, window_ms: float = 1.0) -> None:
        """开启同刻合并输出（幂等）。window_ms 为合并窗口，默认 1ms。"""
        if getattr(self, '_merge_on', False):
            return
        import threading
        self._merge_on = True
        self._merge_lock = threading.Lock()
        self._merge_acc_x = 0
        self._merge_acc_y = 0
        self._merge_wake = threading.Event()
        self._merge_window_s = max(0.0005, float(window_ms) / 1000.0)
        self._merge_stop = threading.Event()
        # 实例级拦截：move_mouse 变成累积入口，原实现作为底层发射器
        self._merge_emit = self.move_mouse
        self.move_mouse = self._merged_move_mouse
        self._merge_thread = threading.Thread(
            target=self._merge_loop, name='mouse-output-merge', daemon=True)
        self._merge_thread.start()

    def disable_output_merging(self) -> None:
        """关闭合并（排空并还原直发）。"""
        if not getattr(self, '_merge_on', False):
            return
        self._merge_stop.set()
        self._merge_wake.set()
        if getattr(self, '_merge_thread', None) is not None:
            self._merge_thread.join(timeout=1.0)
        self._flush_merge()
        self.move_mouse = self._merge_emit
        self._merge_on = False

    def _merged_move_mouse(self, x: int, y: int) -> None:
        if not x and not y:
            return
        with self._merge_lock:
            self._merge_acc_x += int(x)
            self._merge_acc_y += int(y)
        self._merge_wake.set()

    def _merge_loop(self) -> None:
        import time as _time
        while not self._merge_stop.is_set():
            # 事件驱动：有位移进来（set）立刻醒，再等一个合并窗收同刻到达的位移；
            # 没位移就长睡（50ms 定期兜底排空），不做 1kHz 空转轮询
            self._merge_wake.wait(0.05)
            if self._merge_stop.is_set():
                break
            self._merge_wake.clear()
            if self._merge_window_s > 0:
                _time.sleep(self._merge_window_s)
            self._flush_merge()

    def _flush_merge(self) -> None:
        with self._merge_lock:
            dx, dy = self._merge_acc_x, self._merge_acc_y
            self._merge_acc_x = 0
            self._merge_acc_y = 0
        if dx or dy:
            try:
                self._merge_emit(dx, dy)
            except Exception:
                pass


    def on_exit(self):
        pass


class BaseCamera:
    def get_image(self):
        raise NotImplementedError('Subclass must implement this method.')
