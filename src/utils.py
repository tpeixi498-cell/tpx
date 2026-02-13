"""
工具函数模块
"""

import os
import soundfile as sf


def ensure_dir(directory):
    """确保目录存在"""
    if not os.path.exists(directory):
        os.makedirs(directory)


def validate_audio_file(audio_path):
    """验证音频文件是否有效"""
    if not os.path.exists(audio_path):
        raise FileNotFoundError(f"音频文件不存在: {audio_path}")

    try:
        info = sf.info(audio_path)
        return True
    except Exception as e:
        raise ValueError(f"无法加载音频文件: {e}")


def get_audio_duration(audio_path):
    """获取音频时长（秒）"""
    info = sf.info(audio_path)
    return info.duration
