"""
示例代码 - 展示如何使用 ASR 和 TTS 模块
"""

import sys
import os

# 添加项目根目录到路径
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

from src.asr import DysarthriaASR
from src.tts import PersonalizedTTS


def example_asr():
    """ASR 示例"""
    print("="*50)
    print("示例 1: 语音识别")
    print("="*50)

    # 初始化 ASR
    asr = DysarthriaASR()

    # 识别单个音频文件
    audio_path = "path/to/your/audio.wav"  # 替换为实际路径

    try:
        text = asr.transcribe(audio_path)
        print(f"识别结果: {text}")
    except Exception as e:
        print(f"识别失败: {e}")


def example_tts():
    """TTS 示例"""
    print("\n" + "="*50)
    print("示例 2: 语音合成")
    print("="*50)

    # 初始化 TTS
    tts = PersonalizedTTS()

    # 合成语音
    text = "你好，这是一个测试。"
    output_path = "output/test_output.wav"

    try:
        result = tts.synthesize(text, output_path=output_path)
        print(f"合成完成: {result}")
    except Exception as e:
        print(f"合成失败: {e}")


def example_full_pipeline():
    """完整流程示例"""
    print("\n" + "="*50)
    print("示例 3: 完整流程（识别 + 合成）")
    print("="*50)

    # 初始化模块
    asr = DysarthriaASR()
    tts = PersonalizedTTS()

    # 步骤 1: 识别构音障碍语音
    input_audio = "path/to/dysarthric_audio.wav"  # 替换为实际路径

    try:
        print("正在识别语音...")
        recognized_text = asr.transcribe(input_audio)
        print(f"识别结果: {recognized_text}")

        # 步骤 2: 将识别的文本合成为正常语音
        print("\n正在合成语音...")
        output_audio = "output/synthesized_speech.wav"
        tts.synthesize(recognized_text, output_path=output_audio)
        print(f"合成完成: {output_audio}")

    except Exception as e:
        print(f"处理失败: {e}")


def example_with_voice_cloning():
    """带声纹克隆的示例"""
    print("\n" + "="*50)
    print("示例 4: 使用声纹克隆")
    print("="*50)

    tts = PersonalizedTTS()

    # 使用参考音频进行声纹克隆
    reference_audio = "path/to/reference_voice.wav"  # 用户的正常语音样本
    text = "这是使用我的声音合成的语音。"
    output_path = "output/cloned_voice.wav"

    try:
        result = tts.synthesize(
            text=text,
            reference_audio=reference_audio,
            output_path=output_path
        )
        print(f"声纹克隆合成完成: {result}")
    except Exception as e:
        print(f"合成失败: {e}")


if __name__ == "__main__":
    print("构音障碍语音识别和转换系统 - 示例代码\n")

    # 运行示例（取消注释想要运行的示例）

    # example_asr()
    # example_tts()
    # example_full_pipeline()
    # example_with_voice_cloning()

    print("\n提示: 请修改音频文件路径后运行相应的示例函数")
