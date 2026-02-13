"""
简单的模型下载脚本
"""
import os
from huggingface_hub import snapshot_download

def download_model(model_name, local_dir):
    """下载模型到本地目录"""
    print(f"正在下载模型: {model_name}")
    print(f"保存到: {local_dir}")

    try:
        snapshot_download(
            repo_id=model_name,
            local_dir=local_dir,
            local_dir_use_symlinks=False
        )
        print("下载完成！")
        return True
    except Exception as e:
        print(f"下载失败: {e}")
        return False

if __name__ == "__main__":
    # 下载 Whisper base 模型
    model_name = "openai/whisper-base"
    local_dir = "./models/whisper-base"

    os.makedirs(local_dir, exist_ok=True)
    download_model(model_name, local_dir)
