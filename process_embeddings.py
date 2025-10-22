#!/usr/bin/env python3
"""
处理 train.csv 数据集，提取 embedding 向量
"""

import pandas as pd
import torch
from transformers import AutoTokenizer, AutoModel
import os
import json
import numpy as np
from tqdm import tqdm
import argparse


def load_model():
    """加载 Qwen3-Embedding-0.6B 模型"""
    model_path = os.path.join(os.getcwd(), "models", "Qwen3-Embedding-0.6B")

    if not os.path.exists(model_path):
        raise FileNotFoundError(f"模型不存在: {model_path}\n请先运行 download_model.py 下载模型")

    print("加载模型...")
    tokenizer = AutoTokenizer.from_pretrained(
        model_path,
        trust_remote_code=True,
        local_files_only=True
    )

    model = AutoModel.from_pretrained(
        model_path,
        trust_remote_code=True,
        local_files_only=True
    )

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = model.to(device)
    model.eval()

    print(f"✓ 模型加载成功，设备: {device}")
    return tokenizer, model, device


def parse_prompt(prompt_str):
    """解析 prompt 字段（JSON 数组）并拼接成字符串"""
    try:
        prompt_list = json.loads(prompt_str)
        if isinstance(prompt_list, list):
            return " ".join(prompt_list)
        return str(prompt_list)
    except:
        return str(prompt_str)


def get_embedding(text, tokenizer, model, device):
    """获取文本的 embedding 向量"""
    with torch.no_grad():
        inputs = tokenizer(text, return_tensors="pt", padding=True, truncation=True, max_length=512).to(device)
        outputs = model(**inputs)
        # 使用 [CLS] token 的 embedding 或平均池化
        embeddings = outputs.last_hidden_state[:, 0, :].cpu().numpy()  # [CLS] token
        return embeddings[0]  # 返回一维向量


def load_checkpoint(output_file):
    """加载已处理的数据，返回已处理的 ID 集合"""
    if not os.path.exists(output_file):
        # 预期输出列：新增 winner 三列
        return set(), pd.DataFrame(columns=['id', 'embedding_a', 'embedding_b',
                                            'winner_model_a', 'winner_model_b', 'winner_tie'])

    df = pd.read_csv(output_file)
    processed_ids = set(df['id'].values)
    print(f"✓ 已加载断点，已处理 {len(processed_ids)} 条数据")
    return processed_ids, df


def embedding_to_string(embedding):
    """将 embedding 向量转换为字符串（空格分隔）"""
    return ' '.join(map(str, embedding))


def string_to_embedding(embedding_str):
    """将字符串转换回 embedding 向量"""
    return np.array([float(x) for x in embedding_str.split()])


def process_embeddings(input_file, output_file, batch_size=100, test_mode=False, test_rows=3):
    """
    处理数据集并生成 embeddings

    Args:
        input_file: 输入的 CSV 文件路径
        output_file: 输出的 CSV 文件路径
        batch_size: 每处理多少条数据保存一次
        test_mode: 是否为测试模式
        test_rows: 测试模式下处理的行数
    """

    # 加载模型
    tokenizer, model, device = load_model()

    # 读取数据
    print(f"\n读取数据集: {input_file}")
    df_input = pd.read_csv(input_file)

    if test_mode:
        print(f"⚠️  测试模式：仅处理前 {test_rows} 行数据")
        df_input = df_input.head(test_rows)

    print(f"总数据量: {len(df_input)} 条")

    # 加载断点
    processed_ids, df_output = load_checkpoint(output_file)

    # 筛选出未处理的数据
    df_todo = df_input[~df_input['id'].isin(processed_ids)]
    print(f"待处理数据: {len(df_todo)} 条\n")

    if len(df_todo) == 0:
        print("✓ 所有数据已处理完成！")
        return

    # 准备临时存储
    temp_results = []

    # 开始处理
    print("=" * 60)
    print("开始处理数据...")
    print("=" * 60)

    # 使用 tqdm 包装索引范围，并创建进度条对象
    pbar = tqdm(range(len(df_todo)), desc="处理进度")
    for i in pbar:
        idx = df_todo.index[i]
        row = df_todo.iloc[i]
        try:
            # 解析 prompt
            prompt = parse_prompt(row['prompt'])
            response_a = str(row['response_a'])
            response_b = str(row['response_b'])

            # 拼接文本
            text_a = prompt + " " + response_a
            text_b = prompt + " " + response_b

            # 生成 embeddings
            embedding_a = get_embedding(text_a, tokenizer, model, device)
            embedding_b = get_embedding(text_b, tokenizer, model, device)

            # 转换为字符串
            embedding_a_str = embedding_to_string(embedding_a)
            embedding_b_str = embedding_to_string(embedding_b)

            # 添加到临时结果（包含标签列）
            temp_results.append({
                'id': row['id'],
                'embedding_a': embedding_a_str,
                'embedding_b': embedding_b_str,
                'winner_model_a': row.get('winner_model_a', None),
                'winner_model_b': row.get('winner_model_b', None),
                'winner_tie': row.get('winner_tie', None)
            })

            # 每处理 batch_size 条数据保存一次
            if len(temp_results) >= batch_size:
                df_temp = pd.DataFrame(temp_results)
                # 若目标文件已存在，按其列顺序追加，避免列不一致
                if os.path.exists(output_file):
                    try:
                        existing_cols = pd.read_csv(output_file, nrows=0).columns.tolist()
                        # 仅当现有列是临时结果子集时进行重排
                        if all(col in df_temp.columns for col in existing_cols):
                            df_temp = df_temp[existing_cols]
                    except Exception:
                        pass
                    df_temp.to_csv(output_file, mode='a', header=False, index=False)
                else:
                    df_temp.to_csv(output_file, mode='w', header=True, index=False)

                tqdm.write(f"✓ 已保存 {len(temp_results)} 条数据到 {output_file}")
                temp_results = []

        except Exception as e:
            tqdm.write(f"✗ 处理 ID {row['id']} 时出错: {e}")
            continue

    # 保存剩余数据
    if len(temp_results) > 0:
        df_temp = pd.DataFrame(temp_results)
        if os.path.exists(output_file):
            try:
                existing_cols = pd.read_csv(output_file, nrows=0).columns.tolist()
                if all(col in df_temp.columns for col in existing_cols):
                    df_temp = df_temp[existing_cols]
            except Exception:
                pass
            df_temp.to_csv(output_file, mode='a', header=False, index=False)
        else:
            df_temp.to_csv(output_file, mode='w', header=True, index=False)
        print(f"\n✓ 已保存最后 {len(temp_results)} 条数据")

    print("\n" + "=" * 60)
    print("✓ 处理完成！")
    print("=" * 60)
    print(f"输出文件: {output_file}")

    # 显示最终统计
    df_final = pd.read_csv(output_file)
    print(f"总共处理: {len(df_final)} 条数据")
    print(f"Embedding 维度: {len(string_to_embedding(df_final.iloc[0]['embedding_a']))}")


def main():
    parser = argparse.ArgumentParser(description='处理 LLM Preference 数据集并生成 embeddings')
    parser.add_argument('--input', type=str, default='dataset/train.csv', help='输入 CSV 文件路径')
    parser.add_argument('--output', type=str, default='dataset/train_embeddings.csv', help='输出 CSV 文件路径')
    parser.add_argument('--batch-size', type=int, default=100, help='每处理多少条数据保存一次')
    parser.add_argument('--test', action='store_true', help='测试模式（仅处理前3行）')
    parser.add_argument('--test-rows', type=int, default=3, help='测试模式下处理的行数')

    args = parser.parse_args()

    # 处理数据
    process_embeddings(
        input_file=args.input,
        output_file=args.output,
        batch_size=args.batch_size,
        test_mode=args.test,
        test_rows=args.test_rows
    )


if __name__ == "__main__":
    main()
