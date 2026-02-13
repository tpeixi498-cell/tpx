"""
主应用程序 - 构音障碍语音识别和转换系统
"""

import argparse
import os
from src.whisper_asr import WhisperASR
from src.utils import validate_audio_file, ensure_dir


def main():
    parser = argparse.ArgumentParser(description="构音障碍语音识别和转换系统")
    parser.add_argument("--mode", type=str, required=True, choices=["asr", "tts", "full"],
                        help="运行模式: asr(仅识别), tts(仅合成), full(识别+合成)")
    parser.add_argument("--input", type=str, required=True,
                        help="输入音频文件路径")
    parser.add_argument("--output", type=str, default="output.wav",
                        help="输出音频文件路径（TTS 模式）")
    parser.add_argument("--reference", type=str, default=None,
                        help="参考音频路径（用于声纹克隆）")
    parser.add_argument("--device", type=str, default=None,
                        help="运行设备: cuda 或 cpu（默认自动检测）")

    args = parser.parse_args()

    # 验证输入文件
    validate_audio_file(args.input)

    # 确保输出目录存在
    output_dir = os.path.dirname(args.output)
    if output_dir:
        ensure_dir(output_dir)

    # ASR 模式
    if args.mode in ["asr", "full"]:
        print("\n" + "="*50)
        print("步骤 1: 语音识别")
        print("="*50)

        asr = WhisperASR(device=args.device, language="zh")
        text = asr.transcribe(args.input)

        # 先保存到文件（UTF-8 编码）
        result_file = "recognition_result.txt"
        with open(result_file, "w", encoding="utf-8") as f:
            f.write(text)

        print(f"\n识别完成！结果已保存到: {result_file}")

        # 尝试打印结果（可能因编码问题失败）
        try:
            print(f"识别结果: {text}")
        except UnicodeEncodeError:
            print("（由于控制台编码限制，无法直接显示结果，请查看文件）")

        if args.mode == "asr":
            return

    # TTS 模式
    if args.mode in ["tts", "full"]:
        print("\n" + "="*50)
        print("步骤 2: 语音合成")
        print("="*50)

        # 延迟导入 TTS 模块，避免不必要的依赖加载
        from src.tts import PersonalizedTTS
        tts = PersonalizedTTS(device=args.device)

        # 如果是 full 模式，使用识别出的文本
        if args.mode == "full":
            synthesis_text = text
        else:
            # TTS 单独模式需要提供文本
            synthesis_text = input("请输入要合成的文本: ")

        output_path = tts.synthesize(
            text=synthesis_text,
            reference_audio=args.reference,
            output_path=args.output
        )

        if output_path:
            print(f"\n语音合成完成！输出文件: {output_path}")
        else:
            print("\n语音合成失败！")


if __name__ == "__main__":
    main()
