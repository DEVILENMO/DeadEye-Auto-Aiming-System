# coding: utf-8
# cython: language_level=3
"""
DeadEye 核心流水线：相机线程 -> 检测线程 -> 追踪/执行线程。

追踪逻辑（匹配 + 卡尔曼 + 目标生命周期）委托给 TargetTracker，
参数（匹配 IoU 门控 / 漏检保留帧数 / 确认命中帧数）可通过构造函数或
ConfigurableMixin 表单配置。
"""
import threading
import time

from deadeye.base.configurable import ConfigurableMixin
from deadeye.base.modules import BaseCamera, DetectModule, ExecutionModule
from deadeye.core.target_tracker import TargetTracker

try:
    import ctypes
    _user32 = ctypes.windll.user32

    def _mouse_buttons_down() -> tuple[bool, bool]:
        """(左键按住, 右键按住)：检测分档用；取不到时保守返回全速。"""
        try:
            return (bool(_user32.GetAsyncKeyState(0x01) & 0x8000),
                    bool(_user32.GetAsyncKeyState(0x02) & 0x8000))
        except Exception:
            return True, True
except Exception:  # 非 Windows：恒为全速档
    def _mouse_buttons_down() -> tuple[bool, bool]:
        return True, True


class DeadEyeCore(ConfigurableMixin):
    @classmethod
    def declare_config(cls) -> None:
        cls.register_float('match_iou_threshold', 0.3, label='匹配 IoU 门控', min_value=0.05, max_value=0.95, step=0.05)
        cls.register_int('max_missed_frames', 5, label='漏检保留帧数', min_value=0, max_value=60, step=1)
        cls.register_int('min_hits_to_confirm', 1, label='确认命中帧数', min_value=1, max_value=10, step=1)
        cls.register_int('inference_fps_limit', 120, label='AI帧率上限(0=不限)', min_value=0, max_value=600, step=10)
        cls.register_float('aim_idle_fps', 5.0, label='空闲检测帧率(无按键时)', min_value=0.0, max_value=60.0, step=1.0)
        cls.register_bool('verbose', False, label='逐帧检测调试打印')

    def __init__(
        self,
        camera: BaseCamera,
        detect_module: DetectModule,
        execution_modules: list[ExecutionModule] | None = None,
        *,
        tracker: TargetTracker | None = None,
        match_iou_threshold: float = 0.3,
        max_missed_frames: int = 5,
        min_hits_to_confirm: int = 1,
        inference_fps_limit: int = 120,
        aim_idle_fps: float = 5.0,
        verbose: bool = False,
    ):
        print('Initing DeadEye core system...')
        self.if_paused = True
        print('System is set to paused state while initing.')

        self.verbose = verbose  # 逐帧调试打印开关（高帧率下建议关闭）
        self.detect_module = detect_module
        self.execution_modules = execution_modules or []

        # AI 帧率上限：0 = 不限速；限速在推理前 sleep 剩余间隔，
        # 借助相机线程的 update_image 背压同时节流采集，把 GPU 空闲还给游戏
        self.inference_fps_limit = max(0, int(inference_fps_limit))
        self._min_infer_interval = (1.0 / self.inference_fps_limit) if self.inference_fps_limit > 0 else 0.0
        self._last_infer_t = 0.0

        # 空闲分档：无左/右键时检测降到低速（帧率 0 = 关闭分档恒全速）。
        # 按住左键（开火）或右键（ADS 预瞄）立即回全速——按下瞬间手里已有
        # 最近一次低速档的观测，速度估计连续，无启动延迟。
        self.aim_idle_fps = max(0.0, float(aim_idle_fps))
        self._min_idle_interval = (1.0 / self.aim_idle_fps) if self.aim_idle_fps > 0 else 0.0

        self.tracker = tracker or TargetTracker(
            match_iou_threshold=match_iou_threshold,
            max_missed_frames=max_missed_frames,
            min_hits_to_confirm=min_hits_to_confirm,
        )
        self.target_list = self.tracker.targets
        self.new_target_list = []

        self.image_update_time = None
        self.fps_timer = time.time()
        self.fps_counter = 0
        self.fps_displayer = None

        self._last_frame_for_output = None

        self.program_continued = threading.Semaphore(0)
        self.update_image = threading.Semaphore(0)
        self.image_updated = threading.Semaphore(0)
        self.target_updated = threading.Semaphore(0)

        self.camera = camera
        self.image = None
        self.image_expired = True

        camera_thread = threading.Thread(target=self.camera_thread, args=())
        camera_thread.daemon = True
        camera_thread.start()
        print('Camera thread started.')
        target_detecting_therad = threading.Thread(target=self.target_detector, args=())
        target_detecting_therad.daemon = True
        target_detecting_therad.start()
        print('Target detecting thread started.')
        target_update_thread = threading.Thread(target=self.target_update_thread, args=())
        target_update_thread.daemon = True
        target_update_thread.start()
        print('Target update thread started.')

    def on_exit(self):
        if not self.if_paused:
            self.switch_pause_state()
        time.sleep(1)
        if hasattr(self.camera, 'on_exit'):
            self.camera.on_exit()
        for m in self.execution_modules:
            try:
                m.on_exit()
            except Exception:
                pass

    def switch_pause_state(self):
        self.if_paused = not self.if_paused
        if not self.if_paused:
            self.program_continued.release(2)
        return self.if_paused

    def camera_thread(self):
        while 1:
            self.program_continued.acquire()
            self.fps_timer = time.time()
            while 1:
                if not self.if_paused:
                    t0 = time.time()
                    image = self.camera.get_image()
                    if image is None:
                        if getattr(self.camera, 'stream_exhausted', False):
                            print('输入流已结束，自动暂停。')
                            self.if_paused = True
                            break
                        # 无新帧时短暂让出 CPU，避免忙等抢占 GIL 饿死截屏回调线程
                        time.sleep(0.001)
                        continue

                    self.image = image
                    self.image_updated.release()
                    self.image_update_time = time.time()
                    if self.verbose:
                        print(f'Screen shot time cost: {self.image_update_time - t0}s.')
                    self.update_image.acquire()
                else:
                    break

    def target_detector(self):
        while 1:
            self.image_updated.acquire()
            t0 = time.time()
            image_update_time = self.image_update_time
            image = self.image
            self.image = None
            self.update_image.release()

            if self.execution_modules and image is not None:
                self._last_frame_for_output = image.copy()
            else:
                self._last_frame_for_output = None

            # 空闲分档：无左/右键且距上次检测不足空闲间隔 → 跳过本帧推理
            # （帧已消费，相机继续推流；执行线程本 tick 不推进，无瞄准时无副作用）
            if self._min_idle_interval > 0:
                lmb, rmb = _mouse_buttons_down()
                if not (lmb or rmb) and \
                        time.perf_counter() - self._last_infer_t < self._min_idle_interval:
                    continue

            # 帧率限速：距上次推理不足一个间隔时 sleep 剩余时间（相机线程
            # 此时阻塞在 update_image 上，采集被一并节流，GPU 得到空闲窗口）
            if self._min_infer_interval > 0:
                wait = self._min_infer_interval - (time.perf_counter() - self._last_infer_t)
                if wait > 0:
                    time.sleep(wait)
            self._last_infer_t = time.perf_counter()

            self.new_target_list = self.detect_module.target_detect(image)
            self.target_updated.release()

            if self.verbose:
                preview = '; '.join(f'{d[0]} {d[1]}-{d[2]}' for d in self.new_target_list[:6])
                tracked = '; '.join(
                    f'ID{t.index} {t.left_top}-{t.right_bottom}{"*" if t.missed_frames else ""}'
                    for t in self.tracker.targets[:6])
                print(f'[detect {time.time()-t0*1:.4f}s] {len(self.new_target_list)} dets: {preview}'
                      f' | tracked: {tracked}')
            current_time = time.time()
            if current_time - self.fps_timer >= 1:
                fps = self.fps_counter / (current_time - self.fps_timer)
                if self.fps_displayer:
                    self.fps_displayer.set(f"{round(fps)}")
                else:
                    print('FPS:', fps)
                self.fps_counter = 0
                self.fps_timer = current_time
            else:
                self.fps_counter += 1

    def target_update_thread(self):
        while 1:
            self.target_updated.acquire()
            frame_for_output = self._last_frame_for_output

            # 空检测帧也走 update：目标由 KF 预测推进并在 max_missed_frames 内保留
            self.target_list = self.tracker.update(self.new_target_list)

            if frame_for_output is not None:
                for m in self.execution_modules:
                    try:
                        m.update_targets(frame_for_output, list(self.target_list))
                    except Exception:
                        continue
