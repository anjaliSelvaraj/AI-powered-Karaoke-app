import sys
import os
import importlib.util

# Add src to path
src_dir = os.path.dirname(__file__)
sys.path.insert(0, src_dir)

# Load the module dynamically due to hyphen in folder name
module_path = os.path.join(src_dir, "backend", "lyrics-transcription", "transcribe_vocals.py")
spec = importlib.util.spec_from_file_location("transcribe_vocals", module_path)
transcribe_module = importlib.util.module_from_spec(spec)
sys.modules["transcribe_vocals"] = transcribe_module
spec.loader.exec_module(transcribe_module)

transcribe_vocals = transcribe_module.transcribe_vocals

project_root = os.path.abspath(os.path.join(src_dir, os.pardir))
song_dir = os.path.join(project_root, "resources", "final", "htdemucs", "Nenjam-Enum")
vocals_path = os.path.join(song_dir, "vocals.wav")
output_path = os.path.join(song_dir, "lyrics.txt")

print(f"Testing transcription for: {vocals_path}")
print(f"Output will be saved to: {output_path}")

try:
    result = transcribe_vocals(vocals_path, output_path, model_size="vasista22/whisper-tamil-medium")
    print(f"\nTranscription successful! Generated {len(result)} segments")
    if result:
        print(f"First segment: {result[0]}")
except Exception as e:
    print(f"\nError during transcription: {e}")
    import traceback
    traceback.print_exc()
