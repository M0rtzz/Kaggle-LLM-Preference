#!/usr/bin/env python3
"""
测试 Qwen3-Embedding-0.6B 模型（从本地加载）
"""

from transformers import AutoTokenizer, AutoModel
import torch
import os

def test_model():
    """测试模型是否正常工作"""

    # 使用本地路径
    model_path = os.path.join(os.getcwd(), "models", "Qwen3-Embedding-0.6B")

    print("=" * 60)
    print("Qwen3-Embedding-0.6B 模型测试")
    print("=" * 60)
    print(f"\n模型路径: {model_path}")

    # 检查模型是否存在
    if not os.path.exists(model_path):
        print(f"\n✗ 错误: 本地模型不存在")
        print(f"  预期路径: {model_path}")
        print(f"\n请先运行 download_model.py 下载模型")
        return False

    try:
        # 加载模型
        print("\n1. 加载 tokenizer...")
        tokenizer = AutoTokenizer.from_pretrained(
            model_path,
            trust_remote_code=True,
            local_files_only=True
        )
        print("   ✓ Tokenizer 加载成功")

        print("2. 加载模型...")
        model = AutoModel.from_pretrained(
            model_path,
            trust_remote_code=True,
            local_files_only=True
        )
        print("   ✓ 模型加载成功")

        # 检查设备
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        model = model.to(device)
        print(f"   设备: {device}")

        # 测试文本
        test_texts = [
            "这是一个测试句子。",
            "The quick brown fox jumps over the lazy dog.",
            "机器学习是人工智能的一个重要分支。"
        ]

        print("\n3. 测试编码和生成嵌入...")
        print("-" * 60)

        with torch.no_grad():
            for text in test_texts:
                # Tokenize
                inputs = tokenizer(text, return_tensors="pt", padding=True).to(device)

                # Generate embeddings
                outputs = model(**inputs)
                embeddings = outputs.last_hidden_state

                print(f"\n输入文本: {text}")
                print(f"Token 数量: {inputs['input_ids'].shape[1]}")
                print(f"嵌入维度: {embeddings.shape}")
                print(f"嵌入向量 (前5个值): {embeddings[0, 0, :5].cpu().numpy()}")

        print("\n" + "=" * 60)
        print("✓ 所有测试通过！模型正常工作")
        print("=" * 60)

        return True

    except Exception as e:
        print(f"\n✗ 测试失败: {e}")
        import traceback
        traceback.print_exc()
        print("\n故障排除建议:")
        print("1. 确保已运行 download_model.py 下载模型到本地")
        print("2. 检查模型路径是否正确")
        print("3. 尝试重新下载模型")
        return False

if __name__ == "__main__":
    success = test_model()
    exit(0 if success else 1)
