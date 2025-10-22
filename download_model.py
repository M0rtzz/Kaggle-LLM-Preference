#!/usr/bin/env python3
"""
下载 Qwen3-Embedding-0.6B 模型到当前目录
"""

from transformers import AutoTokenizer, AutoModel
import os

def download_model():
    """下载 Qwen3-Embedding-0.6B 模型到当前目录"""

    model_name = "Qwen/Qwen3-Embedding-4B"
    # 创建 models 目录来保存模型
    model_save_path = os.path.join(os.getcwd(), "models", model_name.split("/")[1])
    os.makedirs(model_save_path, exist_ok=True)

    print(f"开始下载模型: {model_name}")
    print(f"保存位置: {model_save_path}")
    print("-" * 50)

    try:
        # 下载 tokenizer
        print("下载 tokenizer...")
        tokenizer = AutoTokenizer.from_pretrained(
            model_name,
            trust_remote_code=True,  # 信任远程代码
            cache_dir=model_save_path  # 指定缓存目录
        )
        print("✓ Tokenizer 下载成功")

        # 下载模型
        print("下载模型权重（这可能需要一些时间）...")
        model = AutoModel.from_pretrained(
            model_name,
            trust_remote_code=True,  # 信任远程代码
            cache_dir=model_save_path  # 指定缓存目录
        )
        print("✓ 模型下载成功")

        # 保存到本地（可选，但更清晰）
        print("\n保存模型到本地...")
        tokenizer.save_pretrained(model_save_path)
        model.save_pretrained(model_save_path)
        print("✓ 模型已保存到本地")

        print("-" * 50)
        print(f"✓ 模型已成功保存")
        print(f"  保存位置: {model_save_path}")

        # 列出保存的文件
        print("\n  保存的文件:")
        for item in os.listdir(model_save_path):
            item_path = os.path.join(model_save_path, item)
            if os.path.isdir(item_path):
                print(f"    📁 {item}/")
            else:
                size = os.path.getsize(item_path) / (1024 * 1024)  # 转换为 MB
                print(f"    📄 {item} ({size:.2f} MB)")

        return True

    except Exception as e:
        print(f"✗ 下载失败: {e}")
        print("\n故障排除建议:")
        print("1. 更新 transformers 库: pip install --upgrade transformers")
        print("2. 清除缓存: rm -rf ~/.cache/huggingface/hub")
        print("3. 检查网络连接")
        return False

if __name__ == "__main__":
    success = download_model()
    exit(0 if success else 1)
