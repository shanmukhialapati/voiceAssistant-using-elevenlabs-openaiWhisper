from langchain_core.messages import HumanMessage, SystemMessage
from langchain_core.callbacks import BaseCallbackHandler
from elevenlabs import ElevenLabs, stream
from langchain_groq import ChatGroq
import sounddevice as sd
from queue import Queue
import numpy as np
import threading
import tempfile
import whisper
import wavio
import os
import re


class VoiceStreamCallback(BaseCallbackHandler):
    def __init__(self, eleven_client, voice_id, merge_count=2):
        self.eleven = eleven_client
        self.voice_id = voice_id
        self.buffer = ""
        self.queue = Queue()
        self.stop_signal = False
        self.merge_count = merge_count
        threading.Thread(target=self._speak_loop, daemon=True).start()

    def on_llm_new_token(self, token: str, **kwargs):
        print(token, end="", flush=True)
        self.buffer += token
        sentences = re.findall(r"^.*?[.!?,](?=\s|$)", self.buffer)
        if len(sentences) < self.merge_count:
            return
        chunk = " ".join(s.strip() for s in sentences[: self.merge_count])
        self.queue.put(chunk)
        remaining = self.buffer
        for s in sentences[: self.merge_count]:
            remaining = remaining.replace(s, "", 1)
        self.buffer = remaining.strip()

    def _speak_loop(self):
        while not self.stop_signal:
            chunk = self.queue.get()
            if chunk is None:
                break

            try:
                audio_stream = self.eleven.text_to_speech.convert(
                    text=chunk,
                    voice_id=self.voice_id,
                )
                stream(audio_stream)
            except Exception as e:
                print(f"\nSpeech error: {e}")

    def finish(self):
        """Send leftover text on completion."""
        if self.buffer.strip():
            self.queue.put(self.buffer.strip())
        self.queue.put(None)
        self.stop_signal = True


class VoiceAssistant:
    def __init__(self):
        # Load API keys
        self.groq_api_key = os.getenv("GROQ_API_KEY")
        self.eleven_api_key = os.getenv("ELEVEN_API_KEY")

        if not self.groq_api_key:
            raise ValueError("GROQ_API_KEY not set in environment variables.")
        if not self.eleven_api_key:
            raise ValueError("ELEVEN_API_KEY not set in environment variables.")

        # Initialize clients
        self.eleven = ElevenLabs(api_key=self.eleven_api_key)
        self.whisper_model = whisper.load_model("small")

        # Voice + Model Config
        self.voice_id = "onwK4e9ZLuTAKqWW03F9"  # Daniel
        self.groq_model = "llama-3.1-8b-instant"

    def listen(self, duration=5, samplerate=16000):
        print(" Listening...")
        recording = sd.rec(
            int(duration * samplerate), samplerate=samplerate, channels=1
        )
        sd.wait()
        recording = np.squeeze(recording)

        audio_file = None
        try:
            with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as tmp:
                wavio.write(tmp.name, recording, samplerate, sampwidth=2)
                audio_file = tmp.name
            result = self.whisper_model.transcribe(audio_file)
            text = result["text"].strip()
            print(f"You said: {text}")
            return text
        except Exception as e:
            print(f"\n whisper model error {e}")
            return "Sorry,i couldn't understand what you are saying"
        finally:
            if audio_file and os.path.exists(audio_file):
                os.unlink(audio_file)

    def ask_groq_stream(self, prompt):
        print("Assistant ---> ", end="", flush=True)

        callback = VoiceStreamCallback(self.eleven, self.voice_id)
        # callback = VoiceStreamCallback()

        try:
            llm = ChatGroq(
                temperature=0.7,
                groq_api_key=self.groq_api_key,
                model_name=self.groq_model,
                streaming=True,
                callbacks=[callback],
            )

            messages = [
                SystemMessage(
                    content="You are a helpful assistant that specializes in providing information based on user prompt in less than 50 words"
                ),
                HumanMessage(content=prompt),
            ]

            response = llm.invoke(messages)
            callback.finish()
            print("\n")
            return response.content

        except Exception as e:
            print(f"\nGroq streaming error: {e}")
            return "Sorry, I couldn't generate a response."

    def run(self):
        print("---- AI Voice Assistant Ready! ----")
        while True:
            mode = input("\nSelect mode (text/voice/quit): ").strip().lower()

            if mode == "quit":
                print("---- Goodbye! ----")
                break
            elif mode == "text":
                user_input = input("Type your message ---> ")
            elif mode == "voice":
                user_input = self.listen()
                if not user_input:
                    continue
            else:
                print("Invalid choice.")
                continue

            self.ask_groq_stream(user_input)


if __name__ == "__main__":
    assistant = VoiceAssistant()
    assistant.run()
