# coding: utf-8
# cython: language_level=3
"""
仓库内默认路径约定（与运行时 CWD 无关，统一锚定仓库根目录）：

- ``res/``     静态资源：封面图 / 演示动图 / 示例图片与视频
- ``weights/`` 模型权重（.pt / .onnx / .engine）
- ``output/``  运行生成物（带标注的视频等，不入库）
- ``config/``  **用户配置**：真正生效的目录在系统标准配置目录
  （Windows: ``%APPDATA%\\DeadEye``；其余平台 ``~/.config/deadeye``），
  可用 ``DEADEYE_CONFIG_DIR`` 环境变量覆盖。仓库内 ``config/`` 只作为
  出厂默认与历史遗留，import 时会自动**单向**迁移到用户目录
  （只补缺，绝不覆盖用户已有文件），这样改代码/重装/换版本不会丢配置。
"""
import os
import shutil

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

# 仓库内旧的 config/ 目录（迁移来源，只读）
LEGACY_CONFIG_DIR = os.path.join(REPO_ROOT, 'config')


def _user_config_root() -> str:
    override = os.environ.get('DEADEYE_CONFIG_DIR')
    if override:
        return override
    if os.name == 'nt':
        base = os.environ.get('APPDATA') or os.path.expanduser('~')
        return os.path.join(base, 'DeadEye')
    base = os.environ.get('XDG_CONFIG_HOME') or os.path.expanduser('~/.config')
    return os.path.join(base, 'deadeye')


# import 时定一次（与 REPO_ROOT 同理）；环境变量变化需要重启进程才生效，
# 测试想隔离配置目录时设 DEADEYE_CONFIG_DIR 再启动子进程，或直接 monkeypatch。
CONFIG_DIR = _user_config_root()


def _migrate_legacy_config() -> None:
    """把仓库内 config/ 的遗留配置单向迁移到用户配置目录。

    只补缺：用户目录里已有的文件一律不动（保住用户真实设置）。
    任何失败都静默忽略——迁移失败不该阻断程序启动，只是退回用旧目录。
    """
    if not os.path.isdir(LEGACY_CONFIG_DIR):
        return
    if os.path.abspath(CONFIG_DIR) == os.path.abspath(LEGACY_CONFIG_DIR):
        return
    try:
        for dirpath, _dirnames, filenames in os.walk(LEGACY_CONFIG_DIR):
            rel = os.path.relpath(dirpath, LEGACY_CONFIG_DIR)
            dst_dir = CONFIG_DIR if rel == '.' else os.path.join(CONFIG_DIR, rel)
            os.makedirs(dst_dir, exist_ok=True)
            for name in filenames:
                dst = os.path.join(dst_dir, name)
                if not os.path.exists(dst):
                    shutil.copy2(os.path.join(dirpath, name), dst)
    except OSError:
        pass


_migrate_legacy_config()


def repo_path(*parts: str) -> str:
    """仓库根下的绝对路径。"""
    return os.path.join(REPO_ROOT, *parts)


def res_path(*parts: str) -> str:
    """res/ 资源目录下的绝对路径。"""
    return repo_path('res', *parts)


def weights_path(*parts: str) -> str:
    """weights/ 权重目录下的绝对路径。"""
    return repo_path('weights', *parts)


def output_path(*parts: str) -> str:
    """output/ 生成物目录下的绝对路径。"""
    return repo_path('output', *parts)


def config_path(*parts: str) -> str:
    """用户配置目录下的绝对路径（系统配置目录，不入库）。"""
    return os.path.join(CONFIG_DIR, *parts)
