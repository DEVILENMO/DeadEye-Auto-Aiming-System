# coding: utf-8
"""逐帧调试录像：逐帧写入、状态叠加、退出时落盘。"""
import numpy as np
import pytest  # noqa: E402

from deadeye.base.modules import Target  # noqa: E402
from deadeye.execution_module.aim_debug_video import AimDebugRecorder  # noqa: E402


def _frame(w: int = 320, h: int = 320) -> np.ndarray:
    return np.zeros((h, w, 3), dtype=np.uint8)


def _state(**over) -> dict:
    state = {
        'aim_on': True,
        'has_target': True,
        'target_id': 0,
        'mode': 'assist',
        'mouse_rel': (160.0, 160.0),
        'dbg': {
            'e_raw': (-50.0, 20.0),
            'e_shaped': (-46.0, 16.0),
            'p': (-0.8, 0.2),
            'i': (0.0, 0.0),
            'd': (0.0, 0.0),
            'ff': (0.0, 0.0),
            'out': (-1.0, 0.0),
            'dt': 0.004,
        },
        'gain': 0.9,
        'frame': 1,
    }
    state.update(over)
    return state


def test_recorder_writes_a_playable_video(tmp_path):
    import cv2

    path = str(tmp_path / 'aim_debug.mp4')
    rec = AimDebugRecorder(path, fps=60.0)
    target = Target('aimlab', 0, (80, 60), (170, 150))
    for i in range(10):
        rec.record(_frame(), [target], _state(frame=i + 1))
    out = rec.close()

    assert out == path
    assert rec.frame_count() == 10
    cap = cv2.VideoCapture(path)
    try:
        assert cap.isOpened()
        assert int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) == 10
    finally:
        cap.release()


def test_recorder_handles_frames_without_target(tmp_path):
    """没有目标 / 没开开关的帧也要写进去（那正是要看的情况）。"""
    path = str(tmp_path / 'no_target.mp4')
    rec = AimDebugRecorder(path, fps=60.0)
    for i in range(3):
        rec.record(_frame(), [], _state(aim_on=False, has_target=False, target_id=None,
                                        dbg={}, frame=i + 1))
    rec.close()
    assert rec.frame_count() == 3


def test_recorder_skips_none_frames(tmp_path):
    path = str(tmp_path / 'none.mp4')
    rec = AimDebugRecorder(path, fps=60.0)
    rec.record(None, [], _state())
    assert rec.frame_count() == 0
    assert rec.close() is None


def test_exec_module_records_when_debug_video_on(tmp_path, monkeypatch):
    """执行模块开着 debug_video 时，每帧都要落进录像。"""
    from deadeye.execution_module import auto_aim

    video = str(tmp_path / 'exec.mp4')
    monkeypatch.setattr(auto_aim.paths, 'output_path',
                        lambda name: video if name == 'aim_debug.mp4'
                        else str(tmp_path / name))
    monkeypatch.setattr(auto_aim.pyautogui, 'position', lambda: (100, 100))

    module = auto_aim.DeadEyeAutoAimingModule((320, 320), debug_video=True)
    target = Target('aimlab', 0, (80, 60), (170, 150))
    try:
        for _ in range(4):
            module.update_targets(_frame(), [target])
        assert module._debug_recorder is not None
        assert module._debug_recorder.frame_count() == 4
        module.on_exit()
        assert module._debug_recorder is None
    finally:
        module.mouse_controller = None
