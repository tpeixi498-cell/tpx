"""
TTS 模块 - 个性化语音合成
使用 Qwen3-TTS 进行自定义语音生成
"""

import torch
import torchaudio
from transformers import AutoModelForCausalLM, AutoTokenizer
import warnings
warnings.filterwarnings('ignore')


class PersonalizedTTS:
    """个性化语音合成器"""

    def __init__(self, model_name="Qwen/Qwen3-TTS-12Hz-1.7B-CustomVoice", device=None):
        """
        初始化 TTS 模型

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

        print(f"正在加载 TTS 模型: {model_name}")
        print(f"使用设备: {self.device}")

        try:
            # 加载模型和分词器
            self.tokenizer = AutoTokenizer.from_pretrained(model_name, trust_remote_code=True)
            self.model = AutoModelForCausalLM.from_pretrained(
                model_name,
                trust_remote_code=True,
                torch_dtype=torch.float16 if self.device == "cuda" else torch.float32
            )
            self.model.to(self.device)
            self.model.eval()
            print("TTS 模型加载完成！")
        except Exception as e:
            print(f"加载 Qwen3-TTS 失败: {e}")
            print("将使用备用方案...")
            self._use_fallback()

    def _use_fallback(self):
        """使用备用 TTS 方案（SpeechT5）"""
        from transformers import SpeechT5Processor, SpeechT5ForTextToSpeech, SpeechT5HifiGan

        print("正在加载备用 TTS 模型: SpeechT5")
        self.processor = SpeechT5Processor.from_pretrained("microsoft/speecht5_tts")
        self.model = SpeechT5ForTextToSpeech.from_pretrained("microsoft/speecht5_tts")
        self.vocoder = SpeechT5HifiGan.from_pretrained("microsoft/speecht5_hifigan")

        self.model.to(self.device)
        self.vocoder.to(self.device)
        self.model.eval()
        self.vocoder.eval()

        self.is_fallback = True
        print("备用 TTS 模型加载完成！")

    def synthesize(self, text, reference_audio=None, output_path="output.wav"):
        """
        将文本合成为语音

        Args:
            text: 要合成的文本
            reference_audio: 参考音频路径（用于声纹克隆）
            output_path: 输出音频文件路径

        Returns:
            str: 输出文件路径
        """
        if hasattr(self, 'is_fallback') and self.is_fallback:
            return self._synthesize_fallback(text, reference_audio, output_path)

        # 使用 Qwen3-TTS 合成
        try:
            inputs = self.tokenizer(text, return_tensors="pt").to(self.device)

            with torch.no_grad():
                # 如果有参考音频，加载并使用
                if reference_audio:
                    ref_audio, sr = torchaudio.load(reference_audio)
                    # 这里需要根据具体模型 API 调整
                    outputs = self.model.generate(**inputs, reference_audio=ref_audio)
                else:
                    outputs = self.model.generate(**inputs)

            # 保存音频
            torchaudio.save(output_path, outputs.cpu(), 16000)
            return output_path

        except Exception as e:
            print(f"合成失败: {e}")
            return None

    def _synthesize_fallback(self, text, reference_audio, output_path):
        """使用备用方案合成语音"""
        from datasets import load_dataset

        # 准备输入
        inputs = self.processor(text=text, return_tensors="pt").to(self.device)

        # 加载说话人嵌入（如果有参考音频，这里需要提取嵌入）
        # 简化版本：使用预设的说话人嵌入
        embeddings_dataset = load_dataset("Matthijs/cmu-arctic-xvectors", split="validation")
        speaker_embeddings = torch.tensor(embeddings_dataset[7306]["xvector"]).unsqueeze(0).to(self.device)

        # 生成语音
        with torch.no_grad():
            speech = self.model.generate_speech(
                inputs["input_ids"],
                speaker_embeddings,
                vocoder=self.vocoder
            )

        # 保存音频
        torchaudio.save(output_path, speech.cpu().unsqueeze(0), 16000)
        return output_path

    def clone_voice(self, reference_audio_path):
        """
        从参考音频中提取声纹特征

        Args:
            reference_audio_path: 参考音频路径

        Returns:
            声纹特征（用于后续合成）
        """
        # 加载参考音频
        audio, sr = torchaudio.load(reference_audio_path)

        # 转换为单声道
        if audio.shape[0] > 1:
            audio = torch.mean(audio, dim=0, keepdim=True)

        # 重采样到 16kHz
        if sr != 16000:
            resampler = torchaudio.transforms.Resample(sr, 16000)
            audio = resampler(audio)

        # 提取声纹特征（这里需要根据具体模型实现）
        # 简化版本：返回音频本身
        return audio
