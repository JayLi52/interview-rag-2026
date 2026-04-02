"""
Markdown 解析器
"""
import re
from typing import List
try:
    from .base import BaseParser, DocumentChunk
except ImportError:
    from parsers.base import BaseParser, DocumentChunk


class MarkdownParser(BaseParser):
    """Markdown文档解析器"""
    
    @property
    def supported_extensions(self) -> List[str]:
        return ['.md', '.markdown']
    
    def parse(self, file_path: str) -> List[DocumentChunk]:
        with open(file_path, 'r', encoding='utf-8') as f:
            content = f.read()
        
        chunks = []
        # 按标题分块
        sections = self._split_by_headers(content)
        
        for section in sections:
            if len(section['content']) < 50:  # 跳过太短的内容
                continue
                
            chunk = DocumentChunk(
                content=section['content'],
                source=file_path,
                metadata={
                    'title': section['title'],
                    'level': section['level']
                }
            )
            chunk.keywords = self._extract_smart_keywords(section)
            chunks.append(chunk)
        
        return chunks
    
    def _split_by_headers(self, content: str) -> List[dict]:
        """按Markdown标题分块"""
        lines = content.split('\n')
        sections = []
        current = {'title': 'Root', 'level': 0, 'content': []}
        
        for line in lines:
            header_match = re.match(r'^(#{1,6})\s+(.+)$', line)
            if header_match:
                if current['content']:
                    sections.append({
                        'title': current['title'],
                        'level': current['level'],
                        'content': '\n'.join(current['content']).strip()
                    })
                current = {
                    'title': header_match.group(2),
                    'level': len(header_match.group(1)),
                    'content': []
                }
            else:
                current['content'].append(line)
        
        if current['content']:
            sections.append({
                'title': current['title'],
                'level': current['level'],
                'content': '\n'.join(current['content']).strip()
            })
        
        return sections
    
    def _extract_smart_keywords(self, section: dict) -> List[str]:
        """智能提取关键词"""
        text = section['title'] + ' ' + section['content'][:500]
        keywords = []
        
        # 代码块中的技术术语
        code_blocks = re.findall(r'```\w*\n(.*?)```', section['content'], re.DOTALL)
        for block in code_blocks:
            keywords.extend(re.findall(r'\b[A-Z][a-zA-Z]*\b', block))
        
        # 粗体强调
        bold = re.findall(r'\*\*(.+?)\*\*', text)
        keywords.extend(bold)
        
        # 基础技术词汇
        keywords.extend(self.extract_keywords(text))
        
        # 去重并限制
        seen = set()
        result = []
        for k in keywords:
            k_lower = k.lower()
            if k_lower not in seen and len(k) > 2:
                seen.add(k_lower)
                result.append(k)
        return result[:8]
