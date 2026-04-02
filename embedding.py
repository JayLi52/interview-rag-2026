"""
阿里云百炼 Embedding 封装
"""
import os
import requests
from typing import List
import numpy as np

# 加载 .env 文件
try:
    from dotenv import load_dotenv
    load_dotenv()
except ImportError:
    pass


class BailianEmbedding:
    """阿里云百炼 Embedding"""
    
    def __init__(self, api_key: str = None):
        self.api_key = api_key or os.getenv("DASHSCOPE_API_KEY")
        if not self.api_key or self.api_key == "sk-demo-key-placeholder":
            raise ValueError("请设置 DASHSCOPE_API_KEY 环境变量，或修改 .env 文件")
        
        # 使用 OpenAI 兼容模式
        self.url = "https://dashscope.aliyuncs.com/compatible-mode/v1/embeddings"
        self.model = "text-embedding-v3"
    
    def embed(self, texts: List[str]) -> List[List[float]]:
        """
        批量获取文本的embedding向量
        使用 OpenAI 兼容模式
        """
        headers = {
            "Authorization": f"Bearer {self.api_key}",
            "Content-Type": "application/json"
        }
        
        # OpenAI 兼容模式：input 直接是字符串列表
        batch_size = 10
        all_embeddings = []
        
        for i in range(0, len(texts), batch_size):
            batch = texts[i:i + batch_size]
            
            payload = {
                "model": self.model,
                "input": batch  # OpenAI 格式：字符串列表
            }
            
            response = requests.post(self.url, headers=headers, json=payload)
            response.raise_for_status()
            
            data = response.json()
            # OpenAI 兼容格式：data[i].embedding
            for item in data["data"]:
                all_embeddings.append(item["embedding"])
        
        return all_embeddings
    
    def embed_single(self, text: str) -> List[float]:
        """单文本embedding"""
        return self.embed([text])[0]
