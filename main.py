"""
面试RAG助手 - 主程序
语音输入 -> 智能检索 -> 关键词提示
"""
import os
import sys
import argparse
from typing import Optional
from knowledge_base import KnowledgeBase
from audio import AudioPipeline, TranscriptionResult


class InterviewRAG:
    """面试RAG助手主类"""
    
    def __init__(self, db_path: str = "./chroma_db"):
        self.kb = KnowledgeBase(db_path=db_path)
        self.audio_pipeline: Optional[AudioPipeline] = None
        self.last_keywords = []
        
    def add_document(self, file_path: str):
        """添加文档到知识库"""
        print(f"⏳ 正在处理: {file_path}")
        count = self.kb.add_document(file_path)
        print(f"✅ 已添加 {count} 个知识片段")
    
    def search(self, query: str):
        """搜索并显示关键词提示"""
        results = self.kb.search(query, top_k=3)
        
        if not results:
            print("❌ 未找到相关知识")
            return
        
        print("\n" + "="*50)
        print("💡 关键词提示:")
        
        all_keywords = []
        for i, r in enumerate(results, 1):
            keywords = r.get('keywords', [])
            all_keywords.extend(keywords)
            print(f"  {i}. {' | '.join(keywords[:3])}")
        
        # 去重显示
        unique_keywords = list(dict.fromkeys(all_keywords))[:5]
        print(f"\n🔑 核心线索: {' | '.join(unique_keywords)}")
        
        # 来源提示
        sources = list(dict.fromkeys([r['source'].split('/')[-1] for r in results]))
        print(f"📚 来源: {', '.join(sources[:2])}")
        print("="*50 + "\n")
        
        self.last_keywords = unique_keywords
    
    def on_transcription(self, result: TranscriptionResult):
        """转录回调 - 只处理面试官的话"""
        label = self.audio_pipeline.diarizer.get_speaker_label(result.speaker_id)
        
        if label == "面试官":
            print(f"\n🎯 检测到面试官提问: {result.text}")
            self.search(result.text)
        else:
            print(f"[{label}] {result.text}")
    
    def start_voice_mode(self):
        """启动语音模式"""
        print("\n🎙️ 启动语音面试助手")
        print("="*50)
        
        self.audio_pipeline = AudioPipeline(
            whisper_model="base",
            on_transcription=self.on_transcription
        )
        
        # 校准说话人
        self.audio_pipeline.calibrate_speakers()
        
        # 启动
        self.audio_pipeline.start()
    
    def interactive_mode(self):
        """交互模式 - 文本输入"""
        print("\n💬 交互模式 (输入 'quit' 退出)")
        print("="*50)
        
        while True:
            try:
                query = input("\n面试官的问题: ").strip()
                if query.lower() in ['quit', 'exit', 'q']:
                    break
                if not query:
                    continue
                
                self.search(query)
                
            except KeyboardInterrupt:
                break
            except Exception as e:
                print(f"❌ 错误: {e}")
        
        print("\n👋 再见!")


def main():
    parser = argparse.ArgumentParser(description="面试RAG助手")
    parser.add_argument("--db", default="./chroma_db", help="向量数据库路径")
    parser.add_argument("--add", metavar="FILE", help="添加文档到知识库")
    parser.add_argument("--voice", action="store_true", help="启动语音模式")
    
    args = parser.parse_args()
    
    rag = InterviewRAG(db_path=args.db)
    
    if args.add:
        rag.add_document(args.add)
    elif args.voice:
        rag.start_voice_mode()
    else:
        rag.interactive_mode()


if __name__ == "__main__":
    main()
