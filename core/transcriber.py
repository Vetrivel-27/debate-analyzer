# core/transcriber.py
import os
import io
import numpy as np
from groq import Groq


class Transcriber:
    """
    Transcribes audio to text using Groq Whisper API.

    Input : raw audio bytes (webm or wav format)
    Output: transcribed text string

    Uses the same GROQ_API_KEY as the LLM client.
    No additional setup required.
    """

    WHISPER_MODEL = "whisper-large-v3-turbo"

    def __init__(self):
        self._client = Groq(api_key=os.getenv("GROQ_API_KEY"))

    def transcribe(self, audio_bytes: bytes, audio_format: str = "webm") -> str:
        """
        Transcribe audio bytes to text.

        audio_bytes : raw audio bytes from microphone
        audio_format: file format hint ("webm", "wav", "mp3", "m4a")
        Returns     : transcribed text, or empty string if transcription fails
        """
        if not audio_bytes or len(audio_bytes) < 1000:
            # Too short to be meaningful speech
            return ""

        try:
            filename = f"audio.{audio_format}"
            transcription = self._client.audio.transcriptions.create(
                model=self.WHISPER_MODEL,
                file=(filename, io.BytesIO(audio_bytes)),
                response_format="text",
                language="en",
            )
            return transcription.strip() if transcription else ""
        except Exception as e:
            # Never crash the UI -- return empty and let caller handle it
            print(f"[Transcriber] Error: {e}")
            return ""


class PauseDetector:
    """
    Detects natural pauses in streaming audio frames.

    Collects audio frames and signals when a pause (silence) has been
    detected that exceeds the threshold duration.

    Usage:
        detector = PauseDetector(silence_threshold=0.01, pause_duration=1.2)
        for frame in audio_frames:
            if detector.add_frame(frame):
                audio = detector.get_audio()
                detector.reset()
                # transcribe audio
    """

    def __init__(
        self,
        silence_threshold: float = 0.01,   # RMS below this = silence
        pause_duration:    float = 1.2,    # seconds of silence = end of utterance
        sample_rate:       int   = 48000,  # Hz, standard WebRTC rate
    ):
        self._threshold    = silence_threshold
        self._pause_frames = int(pause_duration * sample_rate)
        self._frames       = []
        self._silent_count = 0
        self._has_speech   = False

    def add_frame(self, frame_array: np.ndarray) -> bool:
        """
        Add an audio frame. Returns True when a pause is detected
        and audio is ready for transcription.
        """
        self._frames.append(frame_array)

        rms = float(np.sqrt(np.mean(frame_array.astype(np.float32) ** 2)))

        if rms < self._threshold:
            self._silent_count += len(frame_array)
        else:
            self._silent_count = 0
            self._has_speech   = True

        # Trigger when: we've heard speech AND silence exceeds threshold
        if self._has_speech and self._silent_count >= self._pause_frames:
            return True

        return False

    def get_audio(self) -> np.ndarray:
        """Return all collected frames as a single numpy array."""
        if not self._frames:
            return np.array([], dtype=np.int16)
        return np.concatenate(self._frames)

    def reset(self):
        """Reset after transcription. Ready for next utterance."""
        self._frames       = []
        self._silent_count = 0
        self._has_speech   = False

    @property
    def has_speech(self) -> bool:
        return self._has_speech
