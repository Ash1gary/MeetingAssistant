@echo off
setlocal
py -3.11 -m pip install --upgrade pip
py -3.11 -m pip install -r requirements.txt
py -3.11 -pyinstaller --noconfirm --clean --onefile --windowed --name MeetingAssistant --collect-all sounddevice --collect-all PySide6 meeting_assistant/main.py
echo.
echo EXE: dist\MeetingAssistant.exe
pause
