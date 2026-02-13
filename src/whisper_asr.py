"""
Whisper ASR 模块 - 中文语音识别
使用 OpenAI Whisper 模型
"""

import torch
import soundfile as sf
import numpy as np
import warnings
warnings.filterwarnings('ignore')

def simple_resample(audio, orig_sr, target_sr):
    """使用线性插值进行简单重采样，避免兼容性问题"""
    duration = len(audio) / orig_sr
    target_length = int(duration * target_sr)

    # 创建原始和目标时间轴
    orig_time = np.linspace(0, duration, len(audio))
    target_time = np.linspace(0, duration, target_length)

    # 线性插值
    resampled = np.interp(target_time, orig_time, audio)
    return resampled


class WhisperASR:
    """Whisper 中文语音识别器"""

    def __init__(self, model_name="./models/whisper-base", device=None, language="zh"):
        """
        初始化 Whisper 模型

        Args:
            model_name: 模型路径（本地路径或 Hugging Face 模型名称）
            device: 运行设备 ('cuda', 'cpu' 或 None 自动检测)
            language: 识别语言 ('zh' 中文, 'en' 英文等)
        """
        self.model_name = model_name
        self.language = language

        # 自动检测设备
        if device is None:
            self.device = "cuda" if torch.cuda.is_available() else "cpu"
        else:
            self.device = device

        print(f"正在加载 Whisper 模型: {model_name}")
        print(f"使用设备: {self.device}")
        print(f"识别语言: {language}")

        # 延迟导入，避免在模块加载时触发兼容性问题
        try:
            from transformers import pipeline

            # 使用 pipeline 接口，更简单且更稳定
            self.pipe = pipeline(
                "automatic-speech-recognition",
                model=model_name,
                device=0 if self.device == "cuda" else -1
            )

            print("Whisper 模型加载完成！")
        except Exception as e:
            print(f"模型加载失败: {e}")
            print("尝试使用备用加载方法...")

            # 备用方法：直接加载模型
            from transformers import WhisperProcessor, WhisperForConditionalGeneration

            self.processor = WhisperProcessor.from_pretrained(model_name)
            self.model = WhisperForConditionalGeneration.from_pretrained(model_name)
            self.model.to(self.device)
            self.model.eval()
            self.pipe = None

            print("Whisper 模型加载完成（备用方法）！")

    def transcribe(self, audio_path):
        """
        识别音频文件中的语音

        Args:
            audio_path: 音频文件路径

        Returns:
            str: 识别出的文本
        """
        # 加载音频
        audio_input, sample_rate = sf.read(audio_path)

        # 如果是立体声，转换为单声道
        if len(audio_input.shape) > 1:
            audio_input = audio_input.mean(axis=1)

        # Whisper 需要 16kHz 采样率
        if sample_rate != 16000:
            audio_input = simple_resample(audio_input, sample_rate, 16000)

        # 使用 pipeline 接口
        if self.pipe is not None:
            result = self.pipe(
                audio_input,
                return_timestamps=True,  # 支持长音频（>30秒）
                generate_kwargs={
                    "language": self.language,
                    "task": "transcribe"
                }
            )
            # 如果返回的是带时间戳的结果，提取文本
            if isinstance(result, dict) and "text" in result:
                return result["text"]
            elif isinstance(result, dict) and "chunks" in result:
                # 合并所有文本块
                return " ".join([chunk["text"] for chunk in result["chunks"]])
            return str(result)

        # 使用备用方法
        input_features = self.processor(
            audio_input,
            sampling_rate=16000,
            return_tensors="pt"
        ).input_features

        input_features = input_features.to(self.device)

        # 生成转录
        with torch.no_grad():
            predicted_ids = self.model.generate(
                input_features,
                language=self.language,
                task="transcribe"
            )

        # 解码
        transcription = self.processor.batch_decode(
            predicted_ids,
            skip_special_tokens=True
        )[0]

        return transcription
