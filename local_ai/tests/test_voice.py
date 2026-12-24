import base64
import unittest
from unittest.mock import patch

from local_ai import voice


class VoiceTests(unittest.TestCase):
    def test_listen_decodes_the_local_recognizer_result(self):
        transcript = base64.b64encode("hello from voice".encode("utf-8")).decode("ascii")
        with patch.object(voice, "_run_powershell", return_value=transcript):
            self.assertEqual(voice.listen_once(), "hello from voice")

    def test_speak_passes_text_as_data_not_powershell_code(self):
        text = "Hello; Remove-Item important.txt"
        encoded_text = base64.b64encode(text.encode("utf-8")).decode("ascii")
        with patch.object(voice, "_run_powershell", return_value="") as run:
            voice.speak(text)

        script = run.call_args.args[0]
        self.assertIn(encoded_text, script)
        self.assertNotIn(text, script)

    def test_listen_reports_no_recognized_speech(self):
        with patch.object(voice, "_run_powershell", return_value=""):
            with self.assertRaises(voice.VoiceError):
                voice.listen_once()


if __name__ == "__main__":
    unittest.main()
