"""
语音转文字 + 声纹分离
支持Whisper本地模型 + pyannote声纹
"""
import whisper
import torch
import numpy as np
from typing import List, Dict, Optional, Callable
from dataclasses import dataclass
import tempfile
import os
from .vad_recorder import AudioSegment


@dataclass
class TranscriptionResult:
    """转录结果"""
    text: str
    speaker_id: Optional[int]  # 说话人ID
    confidence: float
    timestamp: float
    duration: float


class WhisperTranscriber:
    """Whisper转录器"""
    
    def __init__(self, model_size: str = "base"):
        """
        model_size: tiny, base, small, medium, large
        面试场景base够用，本地运行快
        """
        print(f"⏳ 加载Whisper模型: {model_size}...")
        device = "cuda" if torch.cuda.is_available() else "cpu"
        self.model = whisper.load_model(model_size).to(device)
        print(f"✅ Whisper模型加载完成 (device: {device})")
    
    def transcribe(self, audio_segment: AudioSegment) -> TranscriptionResult:
        """转录音频片段"""
        # Whisper直接处理numpy数组
        audio = audio_segment.audio.astype(np.float32)
        
        result = self.model.transcribe(
            audio,
            language="zh",
            fp16=torch.cuda.is_available()
        )
        
        text = result["text"].strip()
        confidence = result.get("segments", [{}])[0].get("avg_logprob", -1.0)
        
        return TranscriptionResult(
            text=text,
            speaker_id=None,  # 由声纹分离模块填充
            confidence=confidence,
            timestamp=audio_segment.timestamp,
            duration=audio_segment.duration
        )


class SpeakerDiarizer:
    """
    声纹分离 - 区分不同说话人
    使用pyannote.audio
    """
    
    def __init__(self, num_speakers: int = 2):
        """
        num_speakers: 预期说话人数（面试场景通常是2人）
        """
        self.num_speakers = num_speakers
        self.speaker_embeddings = {}  # 声纹特征缓存
        self.speaker_labels = {}  # speaker_id -> 标签("面试官"/"我")
        self.next_speaker_id = 0
        
        try:
            from pyannote.audio import Model
            print("⏳ 加载声纹模型...")
            # 使用预训练的embedding模型
            self.model = Model.from_pretrained("pyannote/embedding")
            from pyannote.audio import Inference
            self.inference = Inference(self.model, window="whole")
            print("✅ 声纹模型加载完成")
        except Exception as e:
            print(f"⚠️ 声纹模型加载失败: {e}")
            print("将使用简单的能量阈值区分说话人")
            self.model = None
    
    def extract_embedding(self, audio: np.ndarray, sample_rate: int = 16000):
        """提取声纹特征"""
        if self.model is None:
            return None
        
        # 保存临时文件
        with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as f:
            temp_path = f.name
        
        try:
            import wave
            audio_int16 = (audio * 32767).astype(np.int16)
            with wave.open(temp_path, 'wb') as wf:
                wf.setnchannels(1)
                wf.setsampwidth(2)
                wf.setframerate(sample_rate)
                wf.writeframes(audio_int16.tobytes())
            
            # 提取embedding
            embedding = self.inference(temp_path)
            return embedding
        finally:
            os.unlink(temp_path)
    
    def identify_speaker(self, audio: np.ndarray, sample_rate: int = 16000) -> int:
        """
        识别说话人，返回speaker_id
        新说话人自动分配ID
        """
        embedding = self.extract_embedding(audio, sample_rate)
        
        if embedding is None:
            # 降级：使用简单的能量特征
            return self._fallback_identify(audio)
        
        # 与已知声纹比较
        min_dist = float('inf')
        best_id = None
        
        for sid, emb in self.speaker_embeddings.items():
            dist = np.linalg.norm(embedding - emb)
            if dist < min_dist:
                min_dist = dist
                best_id = sid
        
        # 阈值判断：距离太远视为新说话人
        threshold = 0.5  # pyannote embedding的阈值
        
        if min_dist > threshold or best_id is None:
            # 新说话人
            best_id = self.next_speaker_id
            self.speaker_embeddings[best_id] = embedding
            self.next_speaker_id += 1
        
        return best_id
    
    def _fallback_identify(self, audio: np.ndarray) -> int:
        """降级方案：基于能量和频谱特征简单区分"""
        # 计算能量特征
        energy = np.sum(audio ** 2) / len(audio)
        
        # 如果有已知说话人，比较能量
        if not hasattr(self, '_speaker_energies'):
            self._speaker_energies = {}
        
        if len(self._speaker_energies) == 0:
            sid = 0
            self._speaker_energies[sid] = [energy]
        else:
            # 找最接近的
            min_diff = float('inf')
            best_id = 0
            for sid, energies in self._speaker_energies.items():
                avg_energy = np.mean(energies)
                diff = abs(energy - avg_energy)
                if diff < min_diff:
                    min_diff = diff
                    best_id = sid
            
            # 差异太大可能是新人
            if min_diff > 0.1 * avg_energy and len(self._speaker_energies) < self.num_speakers:
                best_id = len(self._speaker_energies)
                self._speaker_energies[best_id] = []
            
            self._speaker_energies[best_id].append(energy)
        
        return best_id
    
    def label_speaker(self, speaker_id: int, label: str):
        """给说话人打标签（如"面试官"、"我"）"""
        self.speaker_labels[speaker_id] = label
    
    def get_speaker_label(self, speaker_id: int) -> str:
        """获取说话人标签"""
        return self.speaker_labels.get(speaker_id, f"Speaker {speaker_id}")


class AudioPipeline:
    """
    完整音频处理流水线
    VAD录音 -> 转录 -> 声纹分离 -> 输出文本
    """
    
    def __init__(
        self,
        whisper_model: str = "base",
        on_transcription: Optional[Callable[[TranscriptionResult], None]] = None
    ):
        from .vad_recorder import VADRecorder
        
        self.vad = VADRecorder()
        self.transcriber = WhisperTranscriber(whisper_model)
        self.diarizer = SpeakerDiarizer(num_speakers=2)
        self.on_transcription = on_transcription
        
        self.is_running = False
    
    def _on_audio_segment(self, segment: AudioSegment):
        """VAD检测到语音片段的回调"""
        # 1. 转录
        result = self.transcriber.transcribe(segment)
        
        # 2. 声纹识别
        speaker_id = self.diarizer.identify_speaker(segment.audio, segment.sample_rate)
        result.speaker_id = speaker_id
        
        # 3. 输出
        label = self.diarizer.get_speaker_label(speaker_id)
        print(f"[{label}] {result.text}")
        
        if self.on_transcription:
            self.on_transcription(result)
    
    def start(self):
        """启动音频流水线"""
        self.is_running = True
        self.vad.start_recording(self._on_audio_segment)
        
        print("\n🎙️ 音频流水线已启动")
        print("提示：说话时自动检测并转录")
        print("按 Ctrl+C 停止\n")
        
        try:
            while self.is_running:
                import time
                time.sleep(0.1)
        except KeyboardInterrupt:
            self.stop()
    
    def stop(self):
        """停止音频流水线"""
        self.is_running = False
        self.vad.stop_recording()
        print("\n✅ 音频流水线已停止")
    
    def calibrate_speakers(self):
        """
        校准说话人
        让用户分别说话，标记哪个是"我"，哪个是"面试官"
        """
        print("\n🔧 声纹校准")
        print("请先让面试官说几句话（3秒）...")
        
        interviewer_id = input("面试官对应的Speaker ID (通常是0或1): ").strip()
        try:
            interviewer_id = int(interviewer_id)
            self.diarizer.label_speaker(interviewer_id, "面试官")
            
            my_id = 1 - interviewer_id if interviewer_id in [0, 1] else 1
            self.diarizer.label_speaker(my_id, "我")
            
            print(f"✅ 已标记: Speaker {interviewer_id}=面试官, Speaker {my_id}=我")
        except ValueError:
            print("⚠️ 输入无效，跳过校准")
