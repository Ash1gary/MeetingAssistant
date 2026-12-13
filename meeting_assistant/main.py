import os
import sys
import threading
import tempfile
import wave
import numpy as np
import sounddevice as sd
from PySide6.QtCore import Qt, Signal, QObject
from PySide6.QtWidgets import (
    QApplication, QWidget, QVBoxLayout, QHBoxLayout, QLabel, QPushButton,
    QTextEdit, QComboBox, QMessageBox, QLineEdit
)
from openai import OpenAI

APP_NAME = "Meeting Assistant"
SAMPLE_RATE = 16000

class WorkerSignals(QObject):
    status = Signal(str)
    transcript = Signal(str)
    answer = Signal(str)
    error = Signal(str)
    finished = Signal()

class Recorder:
    """Records the default microphone and a Windows WASAPI loopback input."""
    def __init__(self):
        self.mic_stream = None
        self.loop_stream = None
        self.mic_chunks = []
        self.loop_chunks = []
        self.lock = threading.Lock()
        self.recording = False
        self.mic_rate = SAMPLE_RATE
        self.loop_rate = SAMPLE_RATE

    def _callback(self, target):
        def callback(indata, frames, time_info, status):
            with self.lock:
                target.append(indata.copy())
        return callback

    @staticmethod
    def _mono_resample(chunks, source_rate):
        if not chunks:
            return np.zeros(0, dtype=np.float32)
        audio = np.concatenate(chunks, axis=0)
        if audio.ndim == 2 and audio.shape[1] > 1:
            audio = audio.mean(axis=1)
        else:
            audio = audio.reshape(-1)
        if source_rate != SAMPLE_RATE and len(audio):
            new_len = max(1, int(len(audio) * SAMPLE_RATE / source_rate))
            old_x = np.linspace(0, 1, num=len(audio), endpoint=False)
            new_x = np.linspace(0, 1, num=new_len, endpoint=False)
            audio = np.interp(new_x, old_x, audio).astype(np.float32)
        return audio.astype(np.float32)

    def start(self):
        if self.recording:
            return
        self.mic_chunks, self.loop_chunks = [], []
        devices = sd.query_devices()
        hostapis = sd.query_hostapis()
        wasapi_index = next(
            (i for i, h in enumerate(hostapis) if "WASAPI" in h["name"].upper()),
            None
        )
        if wasapi_index is None:
            raise RuntimeError("Windows WASAPI не найден. Проверьте аудиодрайверы.")

        default_input = sd.default.device[0]
        if default_input is None or default_input < 0:
            raise RuntimeError("Не найден микрофон Windows по умолчанию.")
        mic_info = devices[int(default_input)]
        self.mic_rate = int(mic_info["default_samplerate"])
        mic_channels = max(1, min(2, int(mic_info["max_input_channels"])))
        if mic_channels < 1:
            raise RuntimeError("У выбранного устройства нет входных каналов.")

        # PortAudio/sounddevice exposes WASAPI loopback endpoints as input devices.
        loop_candidates = [
            (i, d) for i, d in enumerate(devices)
            if d["hostapi"] == wasapi_index
            and d["max_input_channels"] > 0
            and ("loopback" in d["name"].lower() or "what u hear" in d["name"].lower())
        ]
        if not loop_candidates:
            # Some Windows/driver combinations expose the render endpoint as a
            # loopback-capable input without the word "loopback" in its name.
            loop_candidates = [
                (i, d) for i, d in enumerate(devices)
                if d["hostapi"] == wasapi_index
                and d["max_input_channels"] > 0
                and d["name"] != mic_info["name"]
            ]
        if not loop_candidates:
            raise RuntimeError(
                "Не найден WASAPI loopback-вход. Проверьте, что устройство вывода "
                "Windows включено, и перезапустите программу."
            )

        loop_id, loop_info = loop_candidates[0]
        self.loop_rate = int(loop_info["default_samplerate"])
        loop_channels = max(1, min(2, int(loop_info["max_input_channels"])))

        self.mic_stream = sd.InputStream(
            device=int(default_input),
            samplerate=self.mic_rate,
            channels=mic_channels,
            dtype="float32",
            callback=self._callback(self.mic_chunks),
        )
        self.loop_stream = sd.InputStream(
            device=loop_id,
            samplerate=self.loop_rate,
            channels=loop_channels,
            dtype="float32",
            callback=self._callback(self.loop_chunks),
        )
        try:
            self.mic_stream.start()
            self.loop_stream.start()
            self.recording = True
        except Exception:
            for stream in (self.mic_stream, self.loop_stream):
                if stream:
                    try:
                        stream.close()
                    except Exception:
                        pass
            raise

    def stop(self):
        if not self.recording:
            return None
        self.recording = False
        for stream in (self.mic_stream, self.loop_stream):
            if stream:
                stream.stop()
                stream.close()
        with self.lock:
            mic_chunks = list(self.mic_chunks)
            loop_chunks = list(self.loop_chunks)

        mic = self._mono_resample(mic_chunks, self.mic_rate)
        loop = self._mono_resample(loop_chunks, self.loop_rate)
        if len(mic) == 0 and len(loop) == 0:
            raise RuntimeError("Не удалось записать звук. Проверьте устройства и разрешения.")
        # Align tracks by duration and mix both at equal level.
        length = max(len(mic), len(loop))
        if len(mic) < length:
            mic = np.pad(mic, (0, length - len(mic)))
        if len(loop) < length:
            loop = np.pad(loop, (0, length - len(loop)))
        mixed = np.clip((mic * 0.5) + (loop * 0.5), -1.0, 1.0)
        return (mixed * 32767).astype(np.int16)

def save_wav(samples):
    fd, path = tempfile.mkstemp(suffix=".wav")
    os.close(fd)
    with wave.open(path, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(SAMPLE_RATE)
        wf.writeframes(samples.tobytes())
    return path

class MainWindow(QWidget):
    def __init__(self):
        super().__init__()
        self.setWindowTitle(APP_NAME)
        self.setMinimumSize(580, 540)
        self.recorder = Recorder()
        self.signals = WorkerSignals()
        self.recording = False
        self.processing = False
        self._build_ui()
        self.signals.status.connect(self.status_label.setText)
        self.signals.transcript.connect(self.transcript_box.setPlainText)
        self.signals.answer.connect(self.answer_box.setPlainText)
        self.signals.error.connect(self.show_error)
        self.signals.finished.connect(self.processing_finished)

    def _build_ui(self):
        self.setStyleSheet("""
            QWidget { background: #17191e; color: #e8eaf0; font-size: 10pt; }
            QLineEdit, QTextEdit, QComboBox {
                background: #222630; border: 1px solid #3a4050;
                border-radius: 7px; padding: 8px; color: #f3f4f6;
            }
            QPushButton {
                background: #315bd6; border: 0; border-radius: 8px;
                padding: 11px; color: white; font-weight: 600;
            }
            QPushButton:hover { background: #416ce8; }
            QLabel#muted { color: #a4aaba; }
        """)
        layout = QVBoxLayout(self)
        title = QLabel("Meeting Assistant")
        title.setStyleSheet("font-size: 20px; font-weight: 700;")
        layout.addWidget(title)

        note = QLabel(
            "Запись микрофона и системного звука. Сообщайте участникам о записи "
            "и соблюдайте правила вашей платформы."
        )
        note.setObjectName("muted")
        note.setWordWrap(True)
        layout.addWidget(note)

        self.api_key = QLineEdit()
        self.api_key.setPlaceholderText("OpenAI API key")
        self.api_key.setEchoMode(QLineEdit.Password)
        layout.addWidget(self.api_key)

        layout.addWidget(QLabel("Модель для ответа"))
        self.model_box = QComboBox()
        self.model_box.addItems(["gpt-4.1-mini", "gpt-4.1"])
        layout.addWidget(self.model_box)

        self.record_button = QPushButton("Начать запись (F8)")
        self.record_button.clicked.connect(self.toggle_recording)
        layout.addWidget(self.record_button)

        self.status_label = QLabel("Готово")
        layout.addWidget(self.status_label)

        layout.addWidget(QLabel("Распознанный текст"))
        self.transcript_box = QTextEdit()
        self.transcript_box.setReadOnly(True)
        self.transcript_box.setMaximumHeight(125)
        layout.addWidget(self.transcript_box)

        layout.addWidget(QLabel("Ответ ИИ"))
        self.answer_box = QTextEdit()
        self.answer_box.setReadOnly(True)
        layout.addWidget(self.answer_box)

        self.copy_button = QPushButton("Скопировать ответ")
        self.copy_button.clicked.connect(
            lambda: QApplication.clipboard().setText(self.answer_box.toPlainText())
        )
        layout.addWidget(self.copy_button)

    def keyPressEvent(self, event):
        if event.key() == Qt.Key_F8 and not event.isAutoRepeat():
            self.toggle_recording()
        else:
            super().keyPressEvent(event)

    def toggle_recording(self):
        if self.processing:
            return
        if not self.recording:
            try:
                self.recorder.start()
                self.recording = True
                self.record_button.setText("Остановить и обработать (F8)")
                self.status_label.setText("Идёт запись…")
            except Exception as exc:
                self.show_error(str(exc))
        else:
            try:
                audio = self.recorder.stop()
                self.recording = False
                self.record_button.setText("Начать запись (F8)")
                self.processing = True
                self.record_button.setEnabled(False)
                self.status_label.setText("Распознавание речи…")
                api_key = self.api_key.text().strip()
                answer_model = self.model_box.currentText()
                threading.Thread(
                    target=self.process_audio,
                    args=(audio, api_key, answer_model),
                    daemon=True
                ).start()
            except Exception as exc:
                self.recording = False
                self.record_button.setText("Начать запись (F8)")
                self.show_error(str(exc))

    def process_audio(self, audio, key, answer_model):
        path = None
        try:
            if not key:
                raise RuntimeError("Сначала вставьте OpenAI API key.")
            path = save_wav(audio)
            client = OpenAI(api_key=key)
            with open(path, "rb") as f:
                result = client.audio.transcriptions.create(
                    model="gpt-transcribe",
                    file=f
                )
            transcript = result.text.strip()
            if not transcript:
                raise RuntimeError("Не удалось распознать речь.")
            self.signals.transcript.emit(transcript)
            self.signals.status.emit("Подготовка ответа…")
            prompt = (
                "Ответь на вопрос по существу. Определи язык вопроса и отвечай на нём. "
                "Сам выбери длину: простой вопрос — кратко, сложный — с пояснением. "
                "Если контекста недостаточно или вопрос неясен, прямо скажи об этом. "
                "Не выдумывай факты.\n\nРаспознанная речь:\n" + transcript
            )
            response = client.responses.create(model=answer_model, input=prompt)
            self.signals.answer.emit(response.output_text.strip())
            self.signals.status.emit("Готово")
        except Exception as exc:
            self.signals.error.emit(str(exc))
        finally:
            if path and os.path.exists(path):
                try:
                    os.remove(path)
                except OSError:
                    pass
            self.signals.finished.emit()

    def processing_finished(self):
        self.processing = False
        self.record_button.setEnabled(True)

    def show_error(self, message):
        self.status_label.setText("Ошибка")
        QMessageBox.warning(self, "Meeting Assistant", message)

def main():
    app = QApplication(sys.argv)
    app.setStyle("Fusion")
    window = MainWindow()
    window.show()
    sys.exit(app.exec())

if __name__ == "__main__":
    main()