"""
音频处理模块
"""
try:
    from .vad_recorder import VADRecorder, AudioSegment
    from .transcriber import (
        WhisperTranscriber,
        SpeakerDiarizer,
        AudioPipeline,
        TranscriptionResult
    )
except ImportError:
    from audio.vad_recorder import VADRecorder, AudioSegment
    from audio.transcriber import (
        WhisperTranscriber,
        SpeakerDiarizer,
        AudioPipeline,
        TranscriptionResult
    )

__all__ = [
    'VADRecorder',
    'AudioSegment',
    'WhisperTranscriber',
    'SpeakerDiarizer',
    'AudioPipeline',
    'TranscriptionResult'
]
