from flask import Flask, send_from_directory, jsonify, request
from flask_socketio import SocketIO, emit
from dotenv import load_dotenv
import os
import subprocess
import sys
import threading
import time
import uuid

load_dotenv(os.path.join(os.path.dirname(__file__), '..', '.env'))

app = Flask(__name__)
socketio = SocketIO(app, cors_allowed_origins="*")

# Path to the resources directory
RESOURCES_DIR = os.path.join(os.path.dirname(__file__), '..', 'resources')
SONGS_DIR = os.path.join(RESOURCES_DIR, 'songs')
FINAL_DIR = os.path.join(RESOURCES_DIR, 'final')

# Processing status and thread management
processing_status = {}
active_threads = {}
song_names = {}  # Map song_id to display name
max_concurrent_jobs = 3  # Limit concurrent processing to avoid resource exhaustion
USE_OPENAI_API = os.getenv('USE_OPENAI_API', 'false').lower() == 'true'  # Environment variable to enable API mode

def separate_vocals_async(song_id, song_path):
    """Separate vocals from a single song"""
    try:
        socketio.emit('processing_update', {'song_id': song_id, 'step': 'separating', 'message': 'Separating vocals from instrumental...'})

        song_filename = os.path.basename(song_path)

        separate_script = os.path.join(os.path.dirname(__file__), 'backend', 'music-source-separation', 'separate_vocals.py')
        result = subprocess.run([sys.executable, separate_script, song_path, '--name', song_names.get(song_id, os.path.splitext(song_filename)[0])], capture_output=True, text=True)

        if result.returncode != 0:
            socketio.emit('processing_error', {'song_id': song_id, 'error': f'Separation failed: {result.stderr}'})
            processing_status[song_id] = 'error'
            return

        # Find the output directory for this song
        song_display_name = song_names.get(song_id, os.path.splitext(song_filename)[0])
        song_output_dir = os.path.join(FINAL_DIR, 'htdemucs', song_display_name)

        # Check if vocals.wav was created and start transcription
        vocals_path = os.path.join(song_output_dir, 'vocals.wav')
        lyrics_path = os.path.join(song_output_dir, 'lyrics.txt')

        if os.path.exists(vocals_path):
            # Start transcription in a separate thread immediately
            transcribe_thread = threading.Thread(target=transcribe_vocals_async, args=(song_id, vocals_path, lyrics_path))
            transcribe_thread.daemon = True
            active_threads[f"{song_id}_transcribe"] = transcribe_thread
            transcribe_thread.start()
        else:
            socketio.emit('processing_error', {'song_id': song_id, 'error': f'Vocals file not found at {vocals_path} after separation'})
            processing_status[song_id] = 'error'

    except Exception as e:
        socketio.emit('processing_error', {'song_id': song_id, 'error': str(e)})
        processing_status[song_id] = 'error'
    finally:
        # Clean up separation thread tracking
        if song_id in active_threads:
            del active_threads[song_id]

def transcribe_vocals_async(song_id, vocals_path, lyrics_path):
    """Transcribe vocals for a single song"""
    try:
        socketio.emit('processing_update', {'song_id': song_id, 'step': 'transcribing', 'message': 'Transcribing lyrics...'})

        transcribe_script = os.path.join(os.path.dirname(__file__), 'backend', 'lyrics-transcription', 'transcribe_vocals.py')
        result = subprocess.run([sys.executable, transcribe_script, vocals_path, '--output', lyrics_path, '--model', 'large'] + (['--api'] if USE_OPENAI_API else []),
                              capture_output=True, text=True)

        if result.returncode != 0:
            socketio.emit('processing_error', {'song_id': song_id, 'error': f'Transcription failed: {result.stderr}'})
            processing_status[song_id] = 'error'
            return

        socketio.emit('processing_complete', {'song_id': song_id, 'message': 'Processing complete!'})
        processing_status[song_id] = 'completed'

        # Refresh song list for all clients
        socketio.emit('songs_updated')

    except Exception as e:
        socketio.emit('processing_error', {'song_id': song_id, 'error': str(e)})
        processing_status[song_id] = 'error'
    finally:
        # Clean up transcription thread tracking
        transcribe_key = f"{song_id}_transcribe"
        if transcribe_key in active_threads:
            del active_threads[transcribe_key]

def process_song_async(song_id, song_path):
    """Start processing a song asynchronously with concurrent stages"""
    if len([t for t in active_threads.keys() if not t.endswith('_transcribe')]) >= max_concurrent_jobs:
        socketio.emit('processing_error', {'song_id': song_id, 'error': 'Too many songs processing. Please wait.'})
        return

    processing_status[song_id] = 'queued'
    socketio.emit('processing_started', {'song_id': song_id, 'message': 'Starting processing...'})

    # Start separation in a separate thread
    thread = threading.Thread(target=separate_vocals_async, args=(song_id, song_path))
    thread.daemon = True
    active_threads[song_id] = thread
    thread.start()

@app.route('/')
def index():
    return send_from_directory(os.path.join(os.path.dirname(__file__), 'front-end'), 'index.html')

@app.route('/<path:path>')
def static_files(path):
    return send_from_directory(os.path.join(os.path.dirname(__file__), 'front-end'), path)

@app.route('/resources/<path:path>')
def resources(path):
    return send_from_directory(RESOURCES_DIR, path)

@app.route('/api/songs')
def get_songs():
    final_dir = os.path.join(RESOURCES_DIR, 'final', 'htdemucs')
    if os.path.exists(final_dir):
        songs = [d for d in os.listdir(final_dir) if os.path.isdir(os.path.join(final_dir, d))]
        return jsonify(songs)
    return jsonify([])

@app.route('/upload', methods=['POST'])
def upload_song():
    if 'file' not in request.files:
        return jsonify({'error': 'No file provided'}), 400

    file = request.files['file']
    if file.filename == '':
        return jsonify({'error': 'No file selected'}), 400

    if not file.filename.lower().endswith(('.mp3', '.wav', '.flac')):
        return jsonify({'error': 'Invalid file format'}), 400

    song_id = str(uuid.uuid4())
    # Use the original filename but prefix with song_id to avoid conflicts
    original_name = os.path.splitext(file.filename)[0]
    extension = os.path.splitext(file.filename)[1]
    filename = f"{song_id}_{original_name}{extension}"
    file_path = os.path.join(SONGS_DIR, filename)
    file.save(file_path)

    # Store the mapping for display
    song_names[song_id] = original_name

    # Start background processing
    processing_status[song_id] = 'queued'
    thread = threading.Thread(target=process_song_async, args=(song_id, file_path))
    thread.daemon = True
    thread.start()

    return jsonify({'song_id': song_id, 'song_name': original_name, 'message': 'Song uploaded and processing started'})

@socketio.on('connect')
def handle_connect():
    print('Client connected')

@socketio.on('disconnect')
def handle_disconnect():
    print('Client disconnected')

if __name__ == '__main__':
    socketio.run(app, debug=True)