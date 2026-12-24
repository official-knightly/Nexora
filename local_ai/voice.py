"""Offline Windows speech input and output through the built-in System.Speech APIs."""

import base64
import os
import shutil
import subprocess


class VoiceError(RuntimeError):
    """Raised when Windows speech input or output is unavailable."""


def _powershell_executable():
    if os.name != "nt":
        raise VoiceError("Offline voice mode currently requires Windows.")
    executable = shutil.which("powershell.exe") or shutil.which("powershell")
    if not executable:
        raise VoiceError("Windows PowerShell was not found.")
    return executable


def _run_powershell(script, timeout=30):
    encoded = base64.b64encode(script.encode("utf-16le")).decode("ascii")
    try:
        result = subprocess.run(
            [
                _powershell_executable(),
                "-NoLogo",
                "-NoProfile",
                "-NonInteractive",
                "-EncodedCommand",
                encoded,
            ],
            capture_output=True,
            encoding="utf-8",
            errors="replace",
            timeout=timeout,
            check=False,
        )
    except subprocess.TimeoutExpired as error:
        raise VoiceError("Windows speech operation timed out.") from error
    except OSError as error:
        raise VoiceError(f"Could not start Windows speech support: {error}") from error
    if result.returncode:
        detail = result.stderr.strip() or result.stdout.strip()
        raise VoiceError(detail or "Windows speech operation failed.")
    return result.stdout.strip()


def listen_once():
    script = r"""
$ErrorActionPreference = 'Stop'
Add-Type -AssemblyName System.Speech
$engine = New-Object System.Speech.Recognition.SpeechRecognitionEngine
try {
    $engine.LoadGrammar((New-Object System.Speech.Recognition.DictationGrammar))
    $engine.SetInputToDefaultAudioDevice()
    $engine.InitialSilenceTimeout = [TimeSpan]::FromSeconds(7)
    $engine.BabbleTimeout = [TimeSpan]::FromSeconds(5)
    $result = $engine.Recognize([TimeSpan]::FromSeconds(20))
    if ($null -ne $result -and $result.Text) {
        $bytes = [System.Text.Encoding]::UTF8.GetBytes($result.Text)
        [Console]::Out.WriteLine([Convert]::ToBase64String($bytes))
    }
}
finally {
    $engine.Dispose()
}
"""
    encoded_result = _run_powershell(script, timeout=30)
    if not encoded_result:
        raise VoiceError("No speech was recognized. Try again.")
    try:
        return base64.b64decode(encoded_result, validate=True).decode("utf-8").strip()
    except (ValueError, UnicodeDecodeError) as error:
        raise VoiceError("Windows returned an invalid speech result.") from error


def speak(text):
    if not text.strip():
        return
    text_data = base64.b64encode(text.encode("utf-8")).decode("ascii")
    script = f"""
$ErrorActionPreference = 'Stop'
Add-Type -AssemblyName System.Speech
$bytes = [Convert]::FromBase64String('{text_data}')
$text = [System.Text.Encoding]::UTF8.GetString($bytes)
$synth = New-Object System.Speech.Synthesis.SpeechSynthesizer
try {{
    $synth.Speak($text)
}}
finally {{
    $synth.Dispose()
}}
"""
    _run_powershell(script)
