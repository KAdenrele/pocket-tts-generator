import os
import soundfile as sf
from tqdm import tqdm
import torch
from pocket_tts import TTSModel
import logging

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')

def run_pocket_batch(prompts, output_dir="generated_dataset"):
    """
    Generates audio using PocketTTS.
    REQUIRES: pocket-tts installed (which needs NumPy >= 2.0).
    """
    # 1. Output Setup
    target_dir = os.path.join(output_dir, "pocket")
    os.makedirs(target_dir, exist_ok=True)
    
    logging.info("=== STARTING POCKET TTS ===")

    try:
        # 3. Load Model
        logging.info("Loading PocketTTS model...")
        model = TTSModel.load_model()
        
        # 4. Set Voice
        # "alba" is a high-quality default female voice provided by the library
        # You can also clone a voice if you have a 3s wav file:
        # voice_state = model.get_state_for_audio_prompt('reference.wav')
        voice_state = model.get_state_for_audio_prompt("alba")
        
        success_count = 0
        skip_count = 0

        # 5. Generation Loop
        for i, text in enumerate(tqdm(prompts, desc="Pocket Generation")):
            filename = os.path.join(target_dir, f"sample_{i}.wav")

            # Resume logic
            if os.path.exists(filename):
                skip_count += 1
                continue

            try:
                # Generate (Returns a Tensor)
                audio_tensor = model.generate_audio(voice_state, str(text))
                
                # Convert to Numpy and Save (24kHz is standard for Pocket)
                sf.write(filename, audio_tensor.numpy(), 24000)
                success_count += 1
                
            except Exception as e:
                logging.error(f"PocketTTS Error on sample {i}: {e}")

        logging.info("=== POCKET COMPLETE ===")
        logging.info(f"Generated: {success_count}")
        logging.info(f"Skipped: {skip_count}")

    except Exception as e:
        logging.critical(f"PocketTTS failed to initialize: {e}")

if __name__ == "__main__":
    test_prompts = ["Pocket TTS is very fast.", "It runs on mobile devices."]
    run_pocket_batch(test_prompts)