"""
Parser 插件基类
"""
from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import List, Optional


@dataclass
class DocumentChunk:
    """文档块"""
    content: str
    source: str
    page: Optional[int] = None
    metadata: dict = None
    keywords: List[str] = None  # 记忆钩子
    
    def __post_init__(self):
        if self.metadata is None:
            self.metadata = {}
        if self.keywords is None:
            self.keywords = []


class BaseParser(ABC):
    """解析器基类"""
    
    @property
    @abstractmethod
    def supported_extensions(self) -> List[str]:
        """支持的文件扩展名"""
        pass
    
    @abstractmethod
    def parse(self, file_path: str) -> List[DocumentChunk]:
        """
        解析文件返回文档块列表
        """
        pass
    
    def extract_keywords(self, content: str) -> List[str]:
        """
        提取记忆钩子关键词
        子类可覆盖，默认使用简单规则
        """
        # 基础实现：提取技术术语、专有名词
        import re
        # 驼峰命名、全大写缩写、技术词汇
        patterns = [
            r'\b[A-Z][a-z]+[A-Z][a-zA-Z]*\b',  # CamelCase
            r'\b[A-Z]{2,}\b',  # 全大写缩写
            r'\b[a-z]+-[a-z]+\b',  # kebab-case
        ]
        keywords = set()
        for p in patterns:
            keywords.update(re.findall(p, content))
        return list(keywords)[:5]  # 最多5个
