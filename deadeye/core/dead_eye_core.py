# coding: utf-8
# cython: language_level=3
"""
DeadEye 核心流水线：相机线程 -> 检测线程 -> 追踪/执行线程。

追踪逻辑（匹配 + 卡尔曼 + 目标生命周期）委托给 TargetTracker，
参数（匹配 IoU 门控 / 漏检保留帧数 / 确认命中帧数）可通过构造函数或
ConfigurableMixin 表单配置。
"""
import ctypes
import threading
import time

from deadeye.base.configurable import ConfigurableMixin
from deadeye.base.modules import BaseCamera, DetectModule, ExecutionModule
from deadeye.core.target_tracker import TargetTracker


class DeadEyeCore(ConfigurableMixin):
    @classmethod
    def declare_config(cls) -> None:
        cls.register_float('match_iou_threshold', 0.3, label='匹配 IoU 门控', min_value=0.05, max_value=0.95, step=0.05)
        cls.register_int('max_missed_frames', 5, label='漏检保留帧数', min_value=0, max_value=60, step=1)
        cls.register_int('min_hits_to_confirm', 1, label='确认命中帧数', min_value=1, max_value=10, step=1)
        cls.register_int('inference_fps_limit', 100, label='AI帧率上限(0=不限)', min_value=0, max_value=600, step=10)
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
        inference_fps_limit: int = 100,
        verbose: bool = False,
    ):
        print('Initing DeadEye core system...')
        # 启动即全速运行（旧版默认暂停，而界面已移除全局暂停入口，
        # 相机线程会永远阻塞在 program_continued 上 → FPS 恒为 0）
        self.if_paused = False

        self.verbose = verbose  # 逐帧调试打印开关（高帧率下建议关闭）
        self.detect_module = detect_module
        self.execution_modules = execution_modules or []

        # AI 帧率上限：0 = 不限速；限速在推理前 sleep 剩余间隔，
        # 借助相机线程的 update_image 背压同时节流采集，把 GPU 空闲还给游戏
        self.inference_fps_limit = max(0, int(inference_fps_limit))
        self._min_infer_interval = (1.0 / self.inference_fps_limit) if self.inference_fps_limit > 0 else 0.0
        self._last_infer_t = 0.0
        self._timer_period_set = False
        try:
            if hasattr(ctypes, 'windll') and hasattr(ctypes.windll, 'winmm'):
                if ctypes.windll.winmm.timeBeginPeriod(1) == 0:
                    self._timer_period_set = True
        except Exception:
            pass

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

        # 预放 2 个令牌：相机线程 + 一次冗余，保证 acquire 立即通过
        self.program_continued = threading.Semaphore(2)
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
        if self._timer_period_set:
            try:
                ctypes.windll.winmm.timeEndPeriod(1)
            except Exception:
                pass
            self._timer_period_set = False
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

    def _wait_for_infer_slot(self) -> None:
        """先限速等待下一个推理节拍，再请求抓图，确保拿到最新画面。"""
        if self._min_infer_interval <= 0 or self._last_infer_t <= 0:
            return
        deadline = self._last_infer_t + self._min_infer_interval
        rem = deadline - time.perf_counter()
        if rem > 0.002:
            time.sleep(rem - 0.0015)
        while not self.if_paused and time.perf_counter() < deadline:
            pass

    def camera_thread(self):
        while 1:
            self.program_continued.acquire()
            self.fps_timer = time.time()
            while not self.if_paused:
                self.update_image.acquire()
                if self.if_paused:
                    self.update_image.release()  # 暂停时归还取帧令牌，恢复后无缝续跑
                    break
                t0 = time.time()
                image = None
                while not self.if_paused:
                    image = self.camera.get_image()
                    if image is not None:
                        break
                    if getattr(self.camera, 'stream_exhausted', False):
                        print('输入流已结束，自动暂停。')
                        self.if_paused = True
                        break
                    # 无新帧时短暂让出 CPU，避免忙等抢占 GIL 饿死截屏回调线程
                    time.sleep(0.001)
                if image is None:
                    if self.if_paused:
                        self.update_image.release()
                    break
                self.image = image
                self.image_update_time = time.time()
                self.image_updated.release()
                if self.verbose:
                    print(f'Screen shot time cost: {self.image_update_time - t0}s.')

    def target_detector(self):
        while 1:
            self._wait_for_infer_slot()
            self.update_image.release()      # 通知相机线程：现在抓最新一帧
            self.image_updated.acquire()     # 等待最新帧送达
            self._last_infer_t = time.perf_counter()
            t0 = time.time()
            image = self.image
            self.image = None

            if self.execution_modules and image is not None:
                self._last_frame_for_output = image.copy()
            else:
                self._last_frame_for_output = None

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
