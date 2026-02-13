"""
快速测试脚本 - 验证系统是否正常工作
"""

import sys
import os

# 添加项目根目录到路径
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

print("="*60)
print("构音障碍语音识别和转换系统 - 环境测试")
print("="*60)

# 测试 1: 检查依赖包
print("\n[1/3] 检查依赖包...")
try:
    import torch
    import torchaudio
    import transformers
    import librosa
    import soundfile
    print("[OK] 所有依赖包已安装")
    print(f"  - PyTorch 版本: {torch.__version__}")
    print(f"  - Transformers 版本: {transformers.__version__}")
except ImportError as e:
    print(f"[ERROR] 依赖包缺失: {e}")
    sys.exit(1)

# 测试 2: 检查 GPU
print("\n[2/3] 检查硬件...")
if torch.cuda.is_available():
    print(f"[OK] 检测到 GPU: {torch.cuda.get_device_name(0)}")
    print(f"  - CUDA 版本: {torch.version.cuda}")
    print(f"  - 显存: {torch.cuda.get_device_properties(0).total_memory / 1024**3:.1f} GB")
else:
    print("[WARNING] 未检测到 GPU，将使用 CPU 模式")
    print("  提示: CPU 模式速度较慢，但完全可用")

# 测试 3: 测试模型加载
print("\n[3/3] 测试模型加载...")
print("提示: 首次运行会下载模型（约 1-2GB），请耐心等待...")

try:
    from src.asr import DysarthriaASR

    print("\n正在加载 ASR 模型...")
    asr = DysarthriaASR()
    print("[OK] ASR 模型加载成功！")

except Exception as e:
    print(f"[ERROR] 模型加载失败: {e}")
    print("\n可能的原因:")
    print("1. 网络连接问题（首次需要下载模型）")
    print("2. 磁盘空间不足")
    print("3. 内存不足")
    sys.exit(1)

print("\n" + "="*60)
print("[OK] 系统测试通过！")
print("="*60)
print("\n下一步:")
print("1. 准备一个音频文件（.wav 格式）")
print("2. 运行: python main.py --mode asr --input your_audio.wav")
print("\n或者查看示例代码: examples/demo.py")
