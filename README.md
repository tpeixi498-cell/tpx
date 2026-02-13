# 构音障碍语音识别和转换系统

为构音障碍者设计的语音识别和转换应用，能够识别构音障碍语音并将其转换为自然流畅的语音。

## 功能特点

- **语音识别（ASR）**: 使用专门为构音障碍优化的 Wav2Vec2 模型
- **语音合成（TTS）**: 支持个性化声纹克隆，保持用户的声音特征
- **本地部署**: 完全免费，无需 API key
- **灵活使用**: 支持 CPU 和 GPU 运行

## 系统要求

### 最低配置
- Python 3.8+
- 8GB RAM
- 10GB 磁盘空间

### 推荐配置
- Python 3.9+
- 16GB RAM
- NVIDIA GPU（4GB+ 显存）
- 20GB 磁盘空间

## 安装步骤

### 1. 克隆或下载项目

```bash
cd yuanyin
```

### 2. 创建虚拟环境（推荐）

```bash
# Windows
python -m venv venv
venv\Scripts\activate

# Linux/Mac
python3 -m venv venv
source venv/bin/activate
```

### 3. 安装依赖

```bash
pip install -r requirements.txt
```

**注意**: 首次运行时，模型会自动从 Hugging Face 下载（约 1-2GB），请确保网络连接稳定。

## 使用方法

### 方式 1: 命令行使用

#### 仅语音识别
```bash
python main.py --mode asr --input path/to/audio.wav
```

#### 仅语音合成
```bash
python main.py --mode tts --input path/to/audio.wav --output output.wav
```

#### 完整流程（识别 + 合成）
```bash
python main.py --mode full --input path/to/dysarthric_audio.wav --output output.wav
```

#### 使用声纹克隆
```bash
python main.py --mode full --input input.wav --output output.wav --reference reference_voice.wav
```

### 方式 2: Python 代码使用

```python
from src.asr import DysarthriaASR
from src.tts import PersonalizedTTS

# 初始化模块
asr = DysarthriaASR()
tts = PersonalizedTTS()

# 识别语音
text = asr.transcribe("input_audio.wav")
print(f"识别结果: {text}")

# 合成语音
tts.synthesize(text, output_path="output.wav")
```

更多示例请查看 [examples/demo.py](examples/demo.py)

## 项目结构

```
yuanyin/
├── src/
│   ├── __init__.py
│   ├── asr.py          # 语音识别模块
│   ├── tts.py          # 语音合成模块
│   └── utils.py        # 工具函数
├── examples/
│   └── demo.py         # 示例代码
├── docs/
│   └── PRD.md          # 产品需求文档
├── requirements.txt    # 依赖列表
├── main.py            # 主程序
└── README.md          # 本文件
```

## 参数说明

### main.py 参数

| 参数 | 说明 | 必需 | 默认值 |
|------|------|------|--------|
| `--mode` | 运行模式: asr/tts/full | 是 | - |
| `--input` | 输入音频文件路径 | 是 | - |
| `--output` | 输出音频文件路径 | 否 | output.wav |
| `--reference` | 参考音频路径（声纹克隆） | 否 | None |
| `--device` | 运行设备: cuda/cpu | 否 | 自动检测 |

## 性能优化

### 使用 GPU 加速

如果有 NVIDIA GPU，安装 CUDA 版本的 PyTorch：

```bash
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu118
```

### CPU 优化

如果只有 CPU，可以通过以下方式提升性能：
- 使用较小的批处理大小
- 处理较短的音频片段
- 考虑使用量化模型

## 常见问题

### Q1: 模型下载失败怎么办？

**A**: 可能是网络问题。解决方案：
1. 使用代理或 VPN
2. 手动下载模型文件到 `~/.cache/huggingface/`
3. 使用国内镜像源

### Q2: 识别准确率不高怎么办？

**A**:
- 确保音频质量良好（无噪音、清晰）
- 对于严重构音障碍，可能需要微调模型
- 可以尝试多次识别取最佳结果

### Q3: 内存不足怎么办？

**A**:
- 处理较短的音频片段
- 使用 CPU 模式（`--device cpu`）
- 关闭其他占用内存的程序

### Q4: 如何获得更好的声纹克隆效果？

**A**:
- 提供高质量的参考音频（清晰、无噪音）
- 参考音频时长建议 10-30 秒
- 参考音频应包含多样的语音内容

### Q5: 可以实时处理吗？

**A**:
- GPU 模式下可以接近实时
- CPU 模式下会有延迟
- 可以考虑使用流式处理优化

## 技术细节

### ASR 模型
- 模型: `jmaczan/wav2vec2-large-xls-r-300m-dysarthria`
- 基于: Facebook Wav2Vec2 XLS-R 300M
- 训练数据: TORGO 等构音障碍语音数据集
- WER: ~17.64%

### TTS 模型
- 主模型: `Qwen/Qwen3-TTS-12Hz-1.7B-CustomVoice`
- 备用模型: `microsoft/speecht5_tts`
- 支持零样本声纹克隆

## 数据隐私

- 所有处理均在本地完成
- 不会上传任何音频数据
- 模型缓存在本地

## 后续优化方向

1. **模型微调**: 使用用户自己的数据微调模型
2. **实时处理**: 优化推理速度，支持实时转换
3. **移动端支持**: 开发 iOS/Android 应用
4. **多语言支持**: 扩展到其他语言
5. **情感保持**: 在转换时保持原始情感

## 参考资源

- [Wav2Vec2 论文](https://arxiv.org/abs/2006.11477)
- [TORGO 数据集](http://www.cs.toronto.edu/~complingweb/data/TORGO/torgo.html)
- [Hugging Face 模型库](https://huggingface.co/jmaczan/wav2vec2-large-xls-r-300m-dysarthria)

## 许可证

本项目仅供学习和研究使用。

## 贡献

欢迎提交 Issue 和 Pull Request！

## 联系方式

如有问题或建议，请通过 Issue 联系。
