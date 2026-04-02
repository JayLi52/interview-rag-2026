# 阿里云百炼 Embedding 配置
BAILIAN_EMBEDDING_URL = "https://dashscope.aliyuncs.com/api/v1/embeddings"
BAILIAN_API_KEY = ""  # 从环境变量读取

# 向量DB配置
CHROMA_PATH = "./chroma_db"
COLLECTION_NAME = "interview_knowledge"

# 语音配置
SAMPLE_RATE = 16000
VAD_AGGRESSIVENESS = 2  # 0-3, 越高越敏感
SPEAKER_MIN_DURATION = 2.0  # 最小说话片段秒数

# 模型配置
EMBEDDING_MODEL = "text-embedding-v3"
EMBEDDING_DIM = 1024

# 检索配置
TOP_K = 5
KEYWORD_TOP_K = 10
