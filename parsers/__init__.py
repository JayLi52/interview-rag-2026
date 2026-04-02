"""
Parser 插件注册中心
"""
try:
    from .base import BaseParser, DocumentChunk
    from .markdown import MarkdownParser
    from .pdf import PDFParser
except ImportError:
    # 直接运行时相对导入失败，用绝对导入
    import sys
    import os
    sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))
    from parsers.base import BaseParser, DocumentChunk
    from parsers.markdown import MarkdownParser
    from parsers.pdf import PDFParser
from typing import Dict, List
import os


class ParserRegistry:
    """解析器注册表"""
    
    def __init__(self):
        self._parsers: Dict[str, BaseParser] = {}
        self._register_builtin()
    
    def _register_builtin(self):
        """注册内置解析器"""
        self.register(MarkdownParser())
        self.register(PDFParser())
    
    def register(self, parser: BaseParser):
        """注册解析器"""
        for ext in parser.supported_extensions:
            self._parsers[ext.lower()] = parser
    
    def get_parser(self, file_path: str) -> BaseParser:
        """根据文件路径获取解析器"""
        ext = os.path.splitext(file_path)[1].lower()
        if ext not in self._parsers:
            raise ValueError(f"不支持的文件类型: {ext}")
        return self._parsers[ext]
    
    def parse(self, file_path: str) -> List[DocumentChunk]:
        """解析文件"""
        parser = self.get_parser(file_path)
        return parser.parse(file_path)
    
    def supported_extensions(self) -> List[str]:
        """获取支持的扩展名列表"""
        return list(self._parsers.keys())


# 全局注册表
registry = ParserRegistry()
