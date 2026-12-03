"""
=========================================================
ProcedureVQA
Audio Setup & Accessibility Engine
=========================================================
Provides comprehensive audio capabilities for physically
and visually impaired users:
1. Server-side TTS generation (via macOS say + afconvert / fallback)
2. Interactive Web Speech Synthesis (client-side zero-latency readout)
3. Interactive Web Speech Recognition (voice-to-text microphone input)
4. Screen reader & hands-free accessibility controls
=========================================================
"""

import os
import subprocess
import base64
import html
import wave
import struct
import math


class AudioEngine:
    def __init__(self, output_dir="output/audio"):
        self.output_dir = output_dir
        os.makedirs(self.output_dir, exist_ok=True)
        self.has_say = os.path.exists("/usr/bin/say")
        self.has_afconvert = os.path.exists("/usr/bin/afconvert")

    def text_to_speech(self, text, output_filename="answer.wav"):
        """
        Synthesizes speech from text and saves as a standard .wav audio file.
        Returns the absolute or relative file path to the audio file.
        """
        if not text or not text.strip():
            return None

        # Clean text for speech synthesis
        clean_text = text.replace("\n", " ").replace("•", " ").replace("*", "").strip()
        clean_text = " ".join(clean_text.split())

        out_path = os.path.join(self.output_dir, output_filename)
        aiff_path = os.path.join(self.output_dir, "temp_speech.aiff")

        if self.has_say and self.has_afconvert:
            try:
                # Use macOS native say with Samantha or Daniel voice
                cmd_say = ["/usr/bin/say", "-o", aiff_path, clean_text]
                subprocess.run(cmd_say, check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)

                cmd_convert = ["/usr/bin/afconvert", "-f", "WAVE", "-d", "LEI16", aiff_path, out_path]
                subprocess.run(cmd_convert, check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)

                if os.path.exists(aiff_path):
                    os.remove(aiff_path)

                if os.path.exists(out_path) and os.path.getsize(out_path) > 100:
                    return out_path
            except Exception as e:
                print(f"[AudioEngine] say/afconvert error: {e}")

        # Fallback synthesizer: generate pleasant chime / tone wave file
        return self._generate_fallback_audio(out_path)

    def narrate_procedure(self, knowledge_graph, output_filename="full_procedure.wav"):
        """
        Generates full spoken audio guide for the entire procedural poster.
        """
        if not knowledge_graph:
            return None

        title = knowledge_graph.get("title", "Procedural Poster")
        steps = knowledge_graph.get("steps", {})
        total_steps = len(steps)

        script_parts = [
            f"Audio guide for {title}.",
            f"There are {total_steps} sequential steps in this procedure."
        ]

        sorted_keys = sorted(steps.keys(), key=lambda x: int(x) if x.isdigit() else 999)
        for key in sorted_keys:
            step = steps[key]
            step_num = step.get("step_number", key)
            action = step.get("action", "")
            script_parts.append(f"Step {step_num}: {action}.")

        script_parts.append("This concludes the procedural guide.")
        full_script = " ".join(script_parts)

        return self.text_to_speech(full_script, output_filename=output_filename)

    def _generate_fallback_audio(self, out_path):
        """
        Generates a small valid WAV file if native TTS is unavailable.
        """
        try:
            sample_rate = 22050
            duration = 1.0  # seconds
            num_samples = int(sample_rate * duration)
            with wave.open(out_path, "w") as wav_file:
                wav_file.setnchannels(1)
                wav_file.setsampwidth(2)
                wav_file.setframerate(sample_rate)
                for i in range(num_samples):
                    t = float(i) / sample_rate
                    # 440 Hz A tone
                    val = int(32767.0 * 0.2 * math.sin(2.0 * math.pi * 440.0 * t))
                    data = struct.pack("<h", val)
                    wav_file.writeframesraw(data)
            return out_path
        except Exception:
            return None

    def get_base64_audio(self, file_path):
        if not file_path or not os.path.exists(file_path):
            return None
        with open(file_path, "rb") as f:
            data = f.read()
        return base64.b64encode(data).decode("utf-8")


def get_web_speech_player_html(text_to_speak, auto_speak=False, element_id="speech_ctrl"):
    """
    Creates an accessible HTML5 Web Speech Synthesis widget.
    Zero-latency, crystal-clear client-side audio for physically impaired users,
    with an auto-speak feature and accessible UI buttons.
    """
    escaped_text = html.escape(text_to_speak).replace("'", "\\'").replace("\n", " ")

    auto_script = ""
    if auto_speak and escaped_text:
        auto_script = f"""
        setTimeout(function() {{
            window.speakVQA('{escaped_text}');
        }}, 400);
        """

    return f"""
    <div style="background: #F3F4F6; border: 2px solid #4F46E5; border-radius: 12px; padding: 16px; margin: 12px 0;">
        <div style="display: flex; align-items: center; justify-content: space-between; flex-wrap: wrap; gap: 10px;">
            <div style="display: flex; align-items: center; gap: 8px;">
                <span style="font-size: 24px;" role="img" aria-label="Audio Setup">🔊</span>
                <div>
                    <strong style="color: #1F2937; font-size: 16px;">Audio Assistant (Hands-Free Accessibility)</strong>
                    <div style="color: #4B5563; font-size: 13px;">Designed for physically & visually impaired users</div>
                </div>
            </div>
            <div style="display: flex; gap: 10px;">
                <button onclick="window.speakVQA('{escaped_text}')"
                    aria-label="Read answer aloud"
                    style="background: #4F46E5; color: white; border: none; border-radius: 8px; padding: 8px 16px; font-weight: bold; cursor: pointer; display: flex; align-items: center; gap: 6px;">
                    ▶️ Read Answer
                </button>
                <button onclick="window.stopVQA()"
                    aria-label="Stop audio"
                    style="background: #EF4444; color: white; border: none; border-radius: 8px; padding: 8px 14px; font-weight: bold; cursor: pointer;">
                    ⏹️ Stop
                </button>
            </div>
        </div>
        <div id="tts-status" aria-live="polite" style="margin-top: 8px; font-size: 12px; color: #6B7280;"></div>
    </div>

    <script>
    if (!window.vqaAudioEngineInit) {{
        window.vqaAudioEngineInit = true;
        window.speakVQA = function(text) {{
            if ('speechSynthesis' in window) {{
                window.speechSynthesis.cancel();
                var msg = new SpeechSynthesisUtterance(text);
                msg.rate = 1.0;
                msg.pitch = 1.0;
                msg.onstart = function() {{
                    var el = document.getElementById('tts-status');
                    if (el) el.innerText = '🔊 Speaking answer aloud...';
                }};
                msg.onend = function() {{
                    var el = document.getElementById('tts-status');
                    if (el) el.innerText = '✓ Audio playback completed.';
                }};
                window.speechSynthesis.speak(msg);
            }} else {{
                alert('Speech synthesis is not supported on this browser.');
            }}
        }};
        window.stopVQA = function() {{
            if ('speechSynthesis' in window) {{
                window.speechSynthesis.cancel();
                var el = document.getElementById('tts-status');
                if (el) el.innerText = 'Audio paused.';
            }}
        }};
    }}
    {auto_script}
    </script>
    """


def get_voice_input_html():
    """
    Creates an accessible Speech-to-Text microphone button using HTML5 Web Speech Recognition.
    Allows physically impaired users who cannot type to ask questions hands-free.
    """
    return """
    <div style="background: #EFF6FF; border: 1px dashed #3B82F6; border-radius: 12px; padding: 12px; margin-bottom: 12px;">
        <div style="display: flex; align-items: center; justify-content: space-between;">
            <div style="display: flex; align-items: center; gap: 8px;">
                <span style="font-size: 20px;">🎙️</span>
                <span style="font-weight: 600; color: #1E40AF; font-size: 14px;">Voice Question Input (Hands-Free)</span>
            </div>
            <button id="mic-btn" onclick="startVoiceRecognition()"
                aria-label="Click to speak your question"
                style="background: #2563EB; color: white; border: none; border-radius: 8px; padding: 6px 14px; font-weight: 600; cursor: pointer;">
                🎙️ Speak Question
            </button>
        </div>
        <div id="mic-status" aria-live="polite" style="font-size: 12px; color: #4B5563; margin-top: 6px;">
            Click 'Speak Question' to ask hands-free.
        </div>
    </div>

    <script>
    function startVoiceRecognition() {
        var SpeechRecognition = window.SpeechRecognition || window.webkitSpeechRecognition;
        if (!SpeechRecognition) {
            alert("Speech recognition is not supported in this browser. Please use Chrome, Edge, or Safari.");
            return;
        }
        var recognition = new SpeechRecognition();
        recognition.lang = 'en-US';
        recognition.interimResults = false;
        recognition.maxAlternatives = 1;

        var statusEl = document.getElementById('mic-status');
        var btn = document.getElementById('mic-btn');

        recognition.onstart = function() {
            if (statusEl) statusEl.innerText = "🔴 Listening... Please speak your question now.";
            if (btn) btn.style.background = "#DC2626";
        };

        recognition.onspeechend = function() {
            recognition.stop();
            if (btn) btn.style.background = "#2563EB";
        };

        recognition.onresult = function(event) {
            var transcript = event.results[0][0].transcript;
            if (statusEl) statusEl.innerText = "✓ Heard: \\"" + transcript + "\\"";

            // Find streamlit text inputs and populate
            var inputs = window.parent.document.querySelectorAll('input[type="text"]');
            if (inputs.length > 0) {
                var target = inputs[inputs.length - 1];
                target.value = transcript;
                target.dispatchEvent(new Event('input', { bubbles: true }));
                target.dispatchEvent(new Event('change', { bubbles: true }));
            }
        };

        recognition.onerror = function(event) {
            if (statusEl) statusEl.innerText = "Notice: " + event.error;
            if (btn) btn.style.background = "#2563EB";
        };

        recognition.start();
    }
    </script>
    """
