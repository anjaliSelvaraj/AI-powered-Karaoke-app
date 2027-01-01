
import os
import sys
import subprocess

def main():
    print("Welcome to the AI-powered Karaoke App!")
    base_dir = os.path.abspath(os.path.dirname(__file__))
    songs_dir = os.path.join(base_dir, '..', 'resources', 'songs')
    output_dir = os.path.join(base_dir, '..', 'resources', 'final')
    os.makedirs(output_dir, exist_ok=True)

    # Step 1: Separate vocals and instrumentals for all songs
    separate_script = os.path.join(base_dir, 'backend', 'music-source-separation', 'separate_vocals.py')
    print("\n--- Separating vocals and instrumentals ---")
    if os.path.exists(songs_dir):
        for song_file in os.listdir(songs_dir):
            song_path = os.path.join(songs_dir, song_file)
            if os.path.isfile(song_path) and song_file.endswith(('.mp3', '.wav', '.m4a', '.flac')):
                song_name = os.path.splitext(song_file)[0]
                print(f"\nProcessing: {song_file}")
                subprocess.run([sys.executable, separate_script, song_path, '--name', song_name], check=True)
    else:
        print(f"Songs directory not found: {songs_dir}")

    # Step 2: Transcribe vocals for each song
    print("\n--- Transcribing vocals to lyrics ---")
    htdemucs_dir = os.path.join(output_dir, 'htdemucs')
    transcribe_script = os.path.join(base_dir, 'backend', 'lyrics-transcription', 'transcribe_vocals.py')
    if os.path.exists(htdemucs_dir):
        for song_name in os.listdir(htdemucs_dir):
            vocals_path = os.path.join(htdemucs_dir, song_name, 'vocals.wav')
            lyrics_path = os.path.join(htdemucs_dir, song_name, 'lyrics.txt')
            if os.path.exists(lyrics_path):
                print(f"Lyrics already exist for {song_name}, skipping transcription.")
                continue
            if os.path.exists(vocals_path):
                print(f"Transcribing {vocals_path} to {lyrics_path}")
                subprocess.run([sys.executable, transcribe_script, vocals_path, '--output', lyrics_path, '--model', 'vasista22/whisper-tamil-medium'], check=True)
            else:
                print(f"vocals.wav not found for {song_name}, skipping transcription.")
    else:
        print(f"No separated files found in {htdemucs_dir}.")

if __name__ == "__main__":
    main()
