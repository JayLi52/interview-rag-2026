# 面试RAG助手

基于认知科学原理的面试记忆辅助工具。语音输入、关键词触发、不直接给答案——只给你需要的线索。

## 核心特性

- 🎙️ **语音实时转录** - VAD检测说话，Whisper转文字
- 🎭 **声纹分离** - 自动区分面试官和你的声音
- 🔑 **关键词触发** - 基于线索的记忆唤起，而非直接给答案
- 📚 **插件化解析** - 支持Markdown、PDF，易于扩展
- ⚡ **阿里云百炼Embedding** - 中文优化，效果稳定

## 快速开始

### 1. 安装依赖

```bash
cd interview-rag
python -m venv venv
source venv/bin/activate  # Windows: venv\Scripts\activate
pip install -r requirements.txt
```

### 2. 配置环境变量

```bash
export DASHSCOPE_API_KEY="your-key-here"
```

### 3. 添加知识文档

```bash
python main.py --add docs/微服务设计.md
python main.py --add docs/系统设计.pdf
```

### 4. 启动面试助手

**语音模式（推荐）:**
```bash
python main.py --voice
```

**文本模式（测试）:**
```bash
python main.py
```

## 使用流程

```
面试场景:
面试官: "你们服务熔断是怎么做的?"
        ↓
[系统自动检测语音 → 转录 → 识别面试官]
        ↓
💡 关键词提示:
   1. 熔断器 | 舱壁 | 雪崩
   2. Hystrix | 线程池隔离
   3. 美团 | 故障演练
        ↓
🔑 核心线索: 熔断器 | 舱壁 | Hystrix | 故障演练
📚 来源: 微服务设计.md
        ↓
你: "我们用了Hystrix做熔断器，配合舱壁模式..."
```

## 架构设计

```
interview-rag/
├── parsers/           # 文档解析插件
│   ├── base.py       # 解析器基类
│   ├── markdown.py   # Markdown解析
│   └── pdf.py        # PDF解析
├── audio/            # 语音处理
│   ├── vad_recorder.py   # VAD录音
│   └── transcriber.py    # 转录+声纹分离
├── embedding.py      # 百炼Embedding封装
├── knowledge_base.py # 向量存储与检索
├── main.py          # 主程序
└── config.py        # 配置
```

## 扩展解析器

```python
from parsers.base import BaseParser, DocumentChunk

class MyParser(BaseParser):
    @property
    def supported_extensions(self):
        return ['.txt']
    
    def parse(self, file_path: str) -> List[DocumentChunk]:
        # 实现解析逻辑
        pass

# 注册
from parsers import registry
registry.register(MyParser())
```

## 记忆科学原理

- **线索触发回忆**: 关键词作为记忆钩子，激活大脑联想
- **编码特异性**: 检索线索与编码上下文匹配
- **主动回忆**: 不给完整答案，强制大脑主动提取

## 注意事项

- 首次运行会下载Whisper模型（约150MB）
- pyannote模型需要HuggingFace token（可选，失败会降级到能量特征）
- 面试前建议校准声纹，标记面试官和自己的声音

## License

MIT
