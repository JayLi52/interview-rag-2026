"""
知识库管理 - 向量存储与检索
"""
import chromadb
from chromadb.config import Settings
from typing import List, Dict, Optional
try:
    from embedding import BailianEmbedding
    from parsers import registry, DocumentChunk
except ImportError:
    from interview_rag.embedding import BailianEmbedding
    from interview_rag.parsers import registry, DocumentChunk
import json


class KnowledgeBase:
    """面试知识库"""
    
    def __init__(self, db_path: str = "./chroma_db", collection_name: str = "interview"):
        self.client = chromadb.PersistentClient(
            path=db_path,
            settings=Settings(anonymized_telemetry=False)
        )
        self.collection = self.client.get_or_create_collection(
            name=collection_name,
            metadata={"hnsw:space": "cosine"}
        )
        self.embedding = BailianEmbedding()
    
    def add_document(self, file_path: str) -> int:
        """
        添加文档到知识库
        返回添加的块数
        """
        # 解析文档
        chunks = registry.parse(file_path)
        if not chunks:
            return 0
        
        # 生成embedding
        texts = [c.content for c in chunks]
        embeddings = self.embedding.embed(texts)
        
        # 准备数据
        ids = [f"{file_path}_{i}" for i in range(len(chunks))]
        documents = [c.content for c in chunks]
        metadatas = [
            {
                "source": c.source,
                "page": c.page or 0,
                "keywords": json.dumps(c.keywords),
                **c.metadata
            }
            for c in chunks
        ]
        
        # 存入向量DB
        self.collection.add(
            ids=ids,
            embeddings=embeddings,
            documents=documents,
            metadatas=metadatas
        )
        
        return len(chunks)
    
    def search(self, query: str, top_k: int = 5) -> List[Dict]:
        """
        检索相关知识
        返回: [{content, keywords, source, distance}]
        """
        # 向量化查询
        query_emb = self.embedding.embed_single(query)
        
        # 向量检索
        results = self.collection.query(
            query_embeddings=[query_emb],
            n_results=top_k,
            include=["documents", "metadatas", "distances"]
        )
        
        # 格式化结果
        hits = []
        for i in range(len(results["documents"][0])):
            meta = results["metadatas"][0][i]
            hits.append({
                "content": results["documents"][0][i][:300] + "...",  # 摘要
                "keywords": json.loads(meta.get("keywords", "[]")),
                "source": meta.get("source", ""),
                "page": meta.get("page", 0),
                "distance": results["distances"][0][i]
            })
        
        return hits
    
    def keyword_search(self, keywords: List[str], top_k: int = 10) -> List[Dict]:
        """
        关键词检索（备用）
        """
        # 从所有文档中筛选包含关键词的
        all_docs = self.collection.get()
        
        hits = []
        for i, doc in enumerate(all_docs["documents"]):
            meta = all_docs["metadatas"][i]
            doc_keywords = json.loads(meta.get("keywords", "[]"))
            
            # 计算匹配度
            match_count = sum(1 for k in keywords if k.lower() in doc.lower() or k in doc_keywords)
            if match_count > 0:
                hits.append({
                    "content": doc[:300] + "...",
                    "keywords": doc_keywords,
                    "source": meta.get("source", ""),
                    "match_score": match_count
                })
        
        # 按匹配度排序
        hits.sort(key=lambda x: x["match_score"], reverse=True)
        return hits[:top_k]
    
    def list_documents(self) -> List[str]:
        """列出所有文档源"""
        all_meta = self.collection.get()["metadatas"]
        sources = set(m.get("source", "") for m in all_meta)
        return list(sources)
    
    def delete_document(self, source: str):
        """删除指定源的所有文档"""
        # 获取该源的所有ID
        all_data = self.collection.get()
        ids_to_delete = [
            all_data["ids"][i]
            for i, meta in enumerate(all_data["metadatas"])
            if meta.get("source") == source
        ]
        if ids_to_delete:
            self.collection.delete(ids=ids_to_delete)
