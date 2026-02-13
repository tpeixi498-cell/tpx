"""
简单的录音工具 - 用于录制测试音频
"""

import soundfile as sf
import numpy as np

try:
    import sounddevice as sd
    HAS_SOUNDDEVICE = True
except ImportError:
    HAS_SOUNDDEVICE = False
    print("提示: sounddevice 未安装，将使用备用方案")


def record_audio(duration=5, sample_rate=16000, output_file="test_audio.wav"):
    """
    录制音频

    Args:
        duration: 录制时长（秒）
        sample_rate: 采样率
        output_file: 输出文件路径
    """
    if not HAS_SOUNDDEVICE:
        print("\n错误: 需要安装 sounddevice 库")
        print("请运行: pip install sounddevice")
        return False

    print(f"\n准备录音...")
    print(f"录制时长: {duration} 秒")
    print(f"采样率: {sample_rate} Hz")
    print(f"输出文件: {output_file}")

    input("\n按 Enter 键开始录音...")

    print("\n录音中... 请说话")

    # 录制音频
    audio_data = sd.rec(
        int(duration * sample_rate),
        samplerate=sample_rate,
        channels=1,
        dtype='float32'
    )
    sd.wait()  # 等待录音完成

    print("录音完成！")

    # 保存音频
    sf.write(output_file, audio_data, sample_rate)
    print(f"音频已保存到: {output_file}")

    return True


def generate_test_audio(output_file="test_audio.wav", duration=3):
    """
    生成测试音频（正弦波）
    注意: 这只是用于测试系统是否能处理音频文件，不适合语音识别测试
    """
    sample_rate = 16000
    t = np.linspace(0, duration, int(sample_rate * duration))

    # 生成 440Hz 的正弦波（A4 音符）
    audio_data = 0.5 * np.sin(2 * np.pi * 440 * t)

    # 保存音频
    sf.write(output_file, audio_data, sample_rate)
    print(f"测试音频已生成: {output_file}")
    print("注意: 这是正弦波音频，不适合语音识别测试")

    return True


if __name__ == "__main__":
    print("="*60)
    print("录音工具")
    print("="*60)

    print("\n选择操作:")
    print("1. 录制音频（需要麦克风）")
    print("2. 生成测试音频（正弦波，仅用于系统测试）")

    choice = input("\n请选择 (1/2): ").strip()

    if choice == "1":
        duration = input("录制时长（秒，默认5）: ").strip()
        duration = int(duration) if duration else 5

        output_file = input("输出文件名（默认 test_audio.wav）: ").strip()
        output_file = output_file if output_file else "test_audio.wav"

        if record_audio(duration=duration, output_file=output_file):
            print("\n下一步:")
            print(f"python main.py --mode asr --input {output_file}")

    elif choice == "2":
        output_file = input("输出文件名（默认 test_audio.wav）: ").strip()
        output_file = output_file if output_file else "test_audio.wav"

        generate_test_audio(output_file=output_file)
        print("\n下一步:")
        print(f"python main.py --mode asr --input {output_file}")

    else:
        print("无效选择")
