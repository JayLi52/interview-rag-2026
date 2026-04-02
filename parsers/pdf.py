"""
PDF 解析器
"""
from typing import List
try:
    from .base import BaseParser, DocumentChunk
except ImportError:
    from parsers.base import BaseParser, DocumentChunk


class PDFParser(BaseParser):
    """PDF文档解析器"""
    
    @property
    def supported_extensions(self) -> List[str]:
        return ['.pdf']
    
    def parse(self, file_path: str) -> List[DocumentChunk]:
        try:
            import PyPDF2
        except ImportError:
            raise ImportError("请安装 PyPDF2: pip install PyPDF2")
        
        chunks = []
        with open(file_path, 'rb') as f:
            reader = PyPDF2.PdfReader(f)
            
            for page_num, page in enumerate(reader.pages):
                text = page.extract_text()
                if not text or len(text) < 50:
                    continue
                
                # 按段落分块
                paragraphs = self._split_paragraphs(text)
                
                for para in paragraphs:
                    if len(para) < 50:
                        continue
                    
                    chunk = DocumentChunk(
                        content=para,
                        source=file_path,
                        page=page_num + 1,
                        metadata={'total_pages': len(reader.pages)}
                    )
                    chunk.keywords = self._extract_pdf_keywords(para)
                    chunks.append(chunk)
        
        return chunks
    
    def _split_paragraphs(self, text: str) -> List[str]:
        """按段落分割"""
        # 多个换行视为段落分隔
        import re
        paragraphs = re.split(r'\n\s*\n', text)
        return [p.strip() for p in paragraphs if p.strip()]
    
    def _extract_pdf_keywords(self, text: str) -> List[str]:
        """从PDF文本提取关键词"""
        import re
        keywords = []
        
        # 技术术语模式
        patterns = [
            r'\b[A-Z][a-z]+[A-Z][a-zA-Z]*\b',  # CamelCase
            r'\b[A-Z]{2,}\b',  # 缩写
            r'\b[a-z]+-[a-z]+-[a-z]+\b',  # 多段kebab
            r'\d+\.?\d*\s*(ms|s|MB|GB|TPS|QPS)',  # 性能指标
        ]
        
        for p in patterns:
            keywords.extend(re.findall(p, text))
        
        # 去重
        seen = set()
        result = []
        for k in keywords:
            k_lower = k.lower()
            if k_lower not in seen:
                seen.add(k_lower)
                result.append(k)
        return result[:8]
