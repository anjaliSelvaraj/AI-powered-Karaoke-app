import os
import sys
import argparse
import torch
import numpy as np
import soundfile as sf
from scipy import signal
from openai import OpenAI

try:
    import whisper
except ImportError:
    print("The 'whisper' package is not installed. Please run 'pip install openai-whisper'.")
    sys.exit(1)

try:
    from transformers import WhisperProcessor, WhisperForConditionalGeneration
except ImportError:
    print("The 'transformers' package is not installed. Please run 'pip install transformers'.")
    sys.exit(1)


def load_huggingface_whisper_model(model_name, device="cuda" if torch.cuda.is_available() else "cpu"):
    """
    Load a Whisper model from HuggingFace Model Hub.
    Args:
        model_name (str): HuggingFace model ID (e.g., 'vasista22/whisper-tamil-medium')
        device (str): Device to load the model on ('cuda' or 'cpu')
    Returns:
        tuple: (processor, model)
    """
    try:
        print(f"Loading HuggingFace Whisper model: {model_name}")
        print(f"Device: {device}")

        # Load processor and model with proper settings
        processor = WhisperProcessor.from_pretrained(
            model_name,
            trust_remote_code=False
        )
        model = WhisperForConditionalGeneration.from_pretrained(
            model_name,
            trust_remote_code=False,
            torch_dtype=torch.float32 if device == "cpu" else torch.float16
        )
        model = model.to(device)
        print(f"Successfully loaded model: {model_name}")
        return processor, model
    except Exception as e:
        print(f"Error loading HuggingFace model {model_name}: {e}")
        print(f"Model may be unavailable, private, or gated.")
        raise


def preprocess_audio(audio_path, target_sample_rate=16000):
    """
    Preprocess audio for better Whisper transcription
    - Normalize volume
    - Remove silence
    - Resample to 16kHz (Whisper's optimal rate)
    """
    try:
        # Load audio
        audio, sample_rate = sf.read(audio_path)

        # Convert to mono if stereo
        if len(audio.shape) > 1:
            audio = np.mean(audio, axis=1)

        # Resample to 16kHz if needed
        if sample_rate != target_sample_rate:
            # Calculate resampling ratio
            ratio = target_sample_rate / sample_rate
            new_length = int(len(audio) * ratio)
            audio = signal.resample(audio, new_length)

        # Normalize audio to prevent clipping
        max_val = np.max(np.abs(audio))
        if max_val > 0:
            audio = audio / max_val * 0.9  # Leave some headroom

        # Remove leading/trailing silence
        # Find non-silent portions (above 1% of max amplitude)
        threshold = 0.01 * np.max(np.abs(audio))
        non_silent = np.where(np.abs(audio) > threshold)[0]
        if len(non_silent) > 0:
            audio = audio[non_silent[0]:non_silent[-1]]

        return audio.astype(np.float32), target_sample_rate

    except Exception as e:
        print(f"Audio preprocessing failed: {e}")
        # Return original audio if preprocessing fails
        return sf.read(audio_path)[0], sf.read(audio_path)[1]


def transcribe_with_openai_api(audio_path, language="ta"):
    """
    Transcribe audio using OpenAI's Whisper API
    """
    try:
        # Check for API key
        api_key = os.getenv('OPENAI_API_KEY')
        if not api_key:
            raise ValueError("OPENAI_API_KEY environment variable not set")

        print(f"Transcribing {audio_path} using OpenAI Whisper API...")

        client = OpenAI(api_key=api_key)
        with open(audio_path, "rb") as audio_file:
            response = client.audio.transcriptions.create(
                model="whisper-1",
                file=audio_file,
                language=language,
                response_format="verbose_json",
                timestamp_granularities=["segment"]
            )

        segments = []
        for segment in response.segments or []:
            segments.append({
                "start": segment.start,
                "end": segment.end,
                "text": segment.text
            })

        return {"segments": segments}

    except Exception as e:
        print(f"OpenAI API transcription failed: {e}")
        raise


def transcribe_vocals(vocals_path, output_path=None, model_size="vasista22/whisper-tamil-medium", language="ta", use_api=False):
    """
    Transcribe vocals.wav to timestamped lyrics using OpenAI Whisper or HuggingFace models.
    Args:
        vocals_path (str): Path to vocals.wav file.
        output_path (str): Path to save the transcript (optional).
        model_size (str): Whisper model ID or size (e.g., 'vasista22/whisper-tamil-medium', 'large', 'medium').
        language (str): Language code for transcription (default: 'ta' for Tamil).
        use_api (bool): Whether to use OpenAI API instead of local model.
    Returns:
        transcript (list): List of dicts with 'start', 'end', and 'text'.
    """
    print(f"DEBUG: vocals_path to transcribe: {vocals_path}")

    if use_api:
        # Use OpenAI API
        print("Using OpenAI Whisper API for transcription...")
        try:
            result = transcribe_with_openai_api(vocals_path, language)
        except Exception as e:
            print(f"API transcription failed, falling back to local model: {e}")
            use_api = False  # Fall back to local

    if not use_api:
        # Use local Whisper model
        # Check for CUDA availability
        device = "cuda" if torch.cuda.is_available() else "cpu"
        if torch.cuda.is_available():
            print(f"CUDA is available. Using device: {torch.cuda.get_device_name(torch.cuda.current_device())}")
        else:
            print("CUDA is NOT available. Using CPU.")

        # Check if model_size is a HuggingFace model ID or a standard whisper model size
        is_hf_model = "/" in model_size  # HuggingFace model IDs contain '/'

        if is_hf_model:
            # Load HuggingFace model
            try:
                processor, model = load_huggingface_whisper_model(model_size, device)
                use_hf_model = True
            except Exception as e:
                print(f"\nError loading HuggingFace model {model_size}: {e}")
                print(f"Attempting fallback to vasista22/whisper-tamil-medium...")
                try:
                    # Try Tamil medium as fallback
                    processor, model = load_huggingface_whisper_model("vasista22/whisper-tamil-medium", device)
                    use_hf_model = True
                    model_size = "vasista22/whisper-tamil-medium"
                    print("Successfully loaded Tamil medium model as fallback.\n")
                except Exception as e2:
                    print(f"Fallback failed: {e2}")
                    print(f"Falling back to OpenAI's Whisper large model...\n")
                    try:
                        model = whisper.load_model("large", device=device)
                        use_hf_model = False
                        model_size = "large"
                        print("Successfully loaded OpenAI Whisper large model.\n")
                    except Exception as e3:
                        print(f"All transcription models failed. Error: {e3}")
                        sys.exit(1)
        else:
            # Load standard OpenAI Whisper model
            try:
                model = whisper.load_model(model_size)
                use_hf_model = False
            except Exception as e:
                print(f"Error loading Whisper model: {e}")
                sys.exit(1)

        # Load and preprocess audio
        print("Loading and preprocessing audio...")
        audio, sr = sf.read(vocals_path)

        # Convert to mono if stereo
        if len(audio.shape) > 1:
            audio = np.mean(audio, axis=1)

        print(f"Transcribing {vocals_path} with model {model_size}...")
        try:
            if use_hf_model:
                # Process audio with HuggingFace model
                print(f"Loading audio with sample rate {sr}...")
                print(f"Audio shape: {audio.shape}")
                try:
                    input_features = processor(audio, sampling_rate=sr, return_tensors="pt").input_features
                    input_features = input_features.to(device)

                    print("Generating transcription...")
                    with torch.no_grad():
                        generated_ids = model.generate(input_features, language=language)

                    transcript_text = processor.batch_decode(generated_ids, skip_special_tokens=True)[0]

                    # For HuggingFace models, we get a single transcript without timestamps
                    # Create a simple segments structure
                    result = {"segments": [{
                        "start": 0.0,
                        "end": len(audio) / sr,
                        "text": transcript_text
                    }]}
                    print(f"HuggingFace model transcription successful: {transcript_text[:100]}...")
                except Exception as hf_error:
                    print(f"HuggingFace model failed: {hf_error}")
                    print("Falling back to standard Whisper large model...")
                    # Fallback to standard Whisper model
                    use_hf_model = False
                    try:
                        model = whisper.load_model("large")
                        processed_audio, sample_rate = preprocess_audio(vocals_path)
                        result = model.transcribe(
                            processed_audio,
                            verbose=True,
                            language=language,
                            temperature=0.0,
                            no_speech_threshold=0.6,
                            logprob_threshold=-1.0,
                            compression_ratio_threshold=2.4,
                            condition_on_previous_text=True
                        )
                    except Exception as fallback_error:
                        print(f"Fallback to standard Whisper also failed: {fallback_error}")
                        raise
            else:
                # Use OpenAI Whisper model (original method)
                processed_audio, sample_rate = preprocess_audio(vocals_path)
                result = model.transcribe(
                    processed_audio,
                    verbose=True,
                    language=language,
                    temperature=0.0,  # More deterministic results
                    no_speech_threshold=0.6,  # Filter out low-confidence segments
                    logprob_threshold=-1.0,  # Filter out unlikely segments
                    compression_ratio_threshold=2.4,  # Filter out compressed/repetitive audio
                    condition_on_previous_text=True  # Use context from previous segments
                )
        except Exception as e:
            print(f"Error during transcription: {e}")
            sys.exit(1)
    transcript = result.get("segments", [])

    if output_path:
        with open(output_path, "w", encoding="utf-8") as f:
            for seg in transcript:
                f.write(f"[{seg['start']:.2f} - {seg['end']:.2f}] {seg['text']}\n")
        print(f"Transcript saved to {output_path}")
    return transcript


def main():
    parser = argparse.ArgumentParser(description="Transcribe vocals.wav to timestamped lyrics using Whisper.")
    parser.add_argument("vocals_path", help="Path to vocals.wav")
    parser.add_argument("--output", "-o", help="Path to save transcript (txt)")
    parser.add_argument("--model", default="vasista22/whisper-tamil-medium", help="Whisper model size (tiny, base, small, medium, large) or HuggingFace model ID (default: vasista22/whisper-tamil-medium)")
    parser.add_argument("--language", default="ta", help="Language code for transcription (default: ta for Tamil)")
    parser.add_argument("--api", action="store_true", help="Use OpenAI API instead of local model")
    args = parser.parse_args()

    if not os.path.exists(args.vocals_path):
        print(f"File not found: {args.vocals_path}")
        sys.exit(1)

    transcribe_vocals(args.vocals_path, args.output, args.model, args.language, args.api)


if __name__ == "__main__":
    main()
