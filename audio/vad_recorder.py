"""
语音活动检测(VAD)录音器
支持实时检测说话片段
"""
import collections
import sys
import numpy as np
import sounddevice as sd
import webrtcvad
import wave
import tempfile
import os
from typing import Callable, Optional
from dataclasses import dataclass
import threading
import queue


@dataclass
class AudioSegment:
    """音频片段"""
    audio: np.ndarray
    sample_rate: int
    duration: float
    timestamp: float


class VADRecorder:
    """VAD录音器 - 检测说话并分段"""
    
    def __init__(
        self,
        sample_rate: int = 16000,
        vad_aggressiveness: int = 2,
        frame_duration_ms: int = 30,
        padding_duration_ms: int = 300,
        min_speech_duration: float = 1.0
    ):
        self.sample_rate = sample_rate
        self.vad = webrtcvad.Vad(vad_aggressiveness)
        self.frame_duration_ms = frame_duration_ms
        self.padding_duration_ms = padding_duration_ms
        self.min_speech_duration = min_speech_duration
        
        self.frame_size = int(sample_rate * frame_duration_ms / 1000)
        self.padding_frames = int(padding_duration_ms / frame_duration_ms)
        
        self.is_recording = False
        self.audio_queue = queue.Queue()
        self.segment_callback: Optional[Callable[[AudioSegment], None]] = None
        
    def _frame_generator(self, audio: np.ndarray):
        """生成音频帧"""
        n = len(audio)
        offset = 0
        while offset + self.frame_size < n:
            yield audio[offset:offset + self.frame_size]
            offset += self.frame_size
    
    def _is_speech(self, frame: np.ndarray) -> bool:
        """检测是否为语音"""
        # 转换为16位PCM
        pcm = (frame * 32767).astype(np.int16).tobytes()
        return self.vad.is_speech(pcm, self.sample_rate)
    
    def start_recording(self, callback: Callable[[AudioSegment], None]):
        """开始录音，检测到语音片段时调用callback"""
        self.segment_callback = callback
        self.is_recording = True
        
        def audio_callback(indata, frames, time_info, status):
            """音频流回调"""
            if status:
                print(f"Audio status: {status}", file=sys.stderr)
            self.audio_queue.put(indata.copy())
        
        # 启动录音线程
        self.record_thread = threading.Thread(target=self._process_audio)
        self.record_thread.start()
        
        # 启动音频流
        self.stream = sd.InputStream(
            samplerate=self.sample_rate,
            channels=1,
            dtype=np.float32,
            blocksize=self.frame_size,
            callback=audio_callback
        )
        self.stream.start()
        print(f"🎙️ 开始录音... (采样率: {self.sample_rate}Hz)")
    
    def _process_audio(self):
        """处理音频流，检测语音片段"""
        ring_buffer = collections.deque(maxlen=self.padding_frames)
        triggered = False
        voiced_frames = []
        start_time = None
        
        while self.is_recording:
            try:
                indata = self.audio_queue.get(timeout=0.1)
            except queue.Empty:
                continue
            
            # 展平为一维
            audio = indata.flatten()
            
            for frame in self._frame_generator(audio):
                is_speech = self._is_speech(frame)
                
                if not triggered:
                    ring_buffer.append(frame)
                    num_voiced = sum(1 for f in ring_buffer if self._is_speech(f))
                    
                    if num_voiced > 0.9 * ring_buffer.maxlen:
                        triggered = True
                        voiced_frames.extend(ring_buffer)
                        ring_buffer.clear()
                        start_time = sd.get_stream().time if hasattr(sd, 'get_stream') else 0
                else:
                    voiced_frames.append(frame)
                    ring_buffer.append(frame)
                    num_unvoiced = sum(1 for f in ring_buffer if not self._is_speech(f))
                    
                    if num_unvoiced > 0.9 * ring_buffer.maxlen:
                        triggered = False
                        
                        # 处理语音片段
                        if len(voiced_frames) > 0:
                            segment_audio = np.concatenate(voiced_frames)
                            duration = len(segment_audio) / self.sample_rate
                            
                            if duration >= self.min_speech_duration:
                                segment = AudioSegment(
                                    audio=segment_audio,
                                    sample_rate=self.sample_rate,
                                    duration=duration,
                                    timestamp=start_time or 0
                                )
                                if self.segment_callback:
                                    self.segment_callback(segment)
                        
                        ring_buffer.clear()
                        voiced_frames = []
        
        # 处理最后可能剩余的语音
        if triggered and len(voiced_frames) > 0:
            segment_audio = np.concatenate(voiced_frames)
            duration = len(segment_audio) / self.sample_rate
            if duration >= self.min_speech_duration:
                segment = AudioSegment(
                    audio=segment_audio,
                    sample_rate=self.sample_rate,
                    duration=duration,
                    timestamp=start_time or 0
                )
                if self.segment_callback:
                    self.segment_callback(segment)
    
    def stop_recording(self):
        """停止录音"""
        self.is_recording = False
        if hasattr(self, 'stream'):
            self.stream.stop()
            self.stream.close()
        if hasattr(self, 'record_thread'):
            self.record_thread.join(timeout=2)
        print("🛑 录音已停止")
    
    def save_segment(self, segment: AudioSegment, path: str):
        """保存音频片段到文件"""
        audio_int16 = (segment.audio * 32767).astype(np.int16)
        with wave.open(path, 'wb') as wf:
            wf.setnchannels(1)
            wf.setsampwidth(2)
            wf.setframerate(segment.sample_rate)
            wf.writeframes(audio_int16.tobytes())
