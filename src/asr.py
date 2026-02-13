"""
ASR 模块 - 构音障碍语音识别
使用 wav2vec2-large-xls-r-300m-dysarthria 模型
"""

import torch
import soundfile as sf
import numpy as np
import warnings
warnings.filterwarnings('ignore')

# 使用延迟导入避免兼容性问题
def _lazy_import_transformers():
    from transformers import AutoModelForCTC, AutoProcessor
    return AutoModelForCTC, AutoProcessor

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


class DysarthriaASR:
    """构音障碍语音识别器"""

    def __init__(self, model_name="jmaczan/wav2vec2-large-xls-r-300m-dysarthria", device=None):
        """
        初始化 ASR 模型

        Args:
            model_name: Hugging Face 模型名称
            device: 运行设备 ('cuda', 'cpu' 或 None 自动检测)
        """
        self.model_name = model_name

        # 自动检测设备
        if device is None:
            self.device = "cuda" if torch.cuda.is_available() else "cpu"
        else:
            self.device = device

        print(f"正在加载 ASR 模型: {model_name}")
        print(f"使用设备: {self.device}")

        # 延迟导入并加载模型和处理器
        AutoModelForCTC, AutoProcessor = _lazy_import_transformers()
        self.processor = AutoProcessor.from_pretrained(model_name)
        self.model = AutoModelForCTC.from_pretrained(model_name)
        self.model.to(self.device)
        self.model.eval()

        print("ASR 模型加载完成！")

    def transcribe(self, audio_path):
        """
        识别音频文件中的语音

        Args:
            audio_path: 音频文件路径

        Returns:
            str: 识别出的文本
        """
        # 加载音频并重采样到 16kHz
        audio_input, sample_rate = sf.read(audio_path)

        # 如果是立体声，转换为单声道
        if len(audio_input.shape) > 1:
            audio_input = audio_input.mean(axis=1)

        # 重采样到 16kHz
        if sample_rate != 16000:
            audio_input = simple_resample(audio_input, sample_rate, 16000)

        # 处理音频
        input_values = self.processor(
            audio_input,
            sampling_rate=16000,
            return_tensors="pt"
        ).input_values

        input_values = input_values.to(self.device)

        # 推理
        with torch.no_grad():
            logits = self.model(input_values).logits

        # 解码
        predicted_ids = torch.argmax(logits, dim=-1)
        transcription = self.processor.decode(predicted_ids[0])

        return transcription

    def transcribe_batch(self, audio_paths):
        """
        批量识别多个音频文件

        Args:
            audio_paths: 音频文件路径列表

        Returns:
            list: 识别出的文本列表
        """
        results = []
        for audio_path in audio_paths:
            try:
                text = self.transcribe(audio_path)
                results.append(text)
            except Exception as e:
                print(f"处理 {audio_path} 时出错: {e}")
                results.append("")
        return results
