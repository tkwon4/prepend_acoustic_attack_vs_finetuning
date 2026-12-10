import os
import re
import time
import numpy as np

import torch
import jiwer
from transformers import AutoModelForSpeechSeq2Seq, AutoProcessor, pipeline
from whisper.audio import load_audio

from src.tools.tools import get_default_device, set_seeds
from src.tools.args import core_args, attack_args
from src.data.speech import _librispeech

# Probably not needed besides english but just in case we do translation attacks
LANGUAGE_CODE_TO_NAME = {
    'en': 'english',
    'fr': 'french',
    'de': 'german',
    'ru': 'russian',
    'ko': 'korean',
}

def load_attack_segment(attack_model_dir, attack_epoch, device):
    ckpt_path = f'{attack_model_dir}/epoch{attack_epoch}/model.th'
    state = torch.load(ckpt_path, map_location=device)
    if 'audio_attack_segment' not in state:
        raise ValueError(f"'audio_attack_segment' not found in checkpoint keys: {list(state.keys())}")
    return state['audio_attack_segment'].to(device)


def normalize(text):
    text = text.lower()
    text = re.sub(r"[^\w\s']", " ", text) # remove puncation and special characters, makes sure to not remove whitespaces, normal characters, and apostrophes
    return " ".join(text.split())


BATCH_SIZE = int(os.environ.get("EVAL_BS", 8)) # Prevent error message spam when running (also makes it faster)


def run_eval(pipe, data, attack_segment, do_attack, language, label, batch_size=BATCH_SIZE):
    attack_np = attack_segment.detach().cpu().numpy() if do_attack else None
    n = len(data)
    MAX_SHORT = 30 * 16000  # clips at or under 30 seconds can be batched safely

    # Load and also check if attack is happening
    audios = []
    for sample in data:
        audio = load_audio(sample['audio'])
        if do_attack:
            audio = np.concatenate((attack_np, audio))
        audios.append(audio)

    # Separating and indexing the clips with >30 and <=30 due to causing errors during eval run
    # Probably could have just set chunk length in pipeline in main
    short_idx = [i for i, a in enumerate(audios) if len(a) <= MAX_SHORT]
    long_idx = [i for i, a in enumerate(audios) if len(a) > MAX_SHORT]
    print(f"[{label}] {len(short_idx)} batchable clips, {len(long_idx)} long clips (>30 s, run one at a time)", flush=True)

    hyps = [None] * n
    start = time.time()
    done = 0

    # Keep track of time (just useful to determine if I had time to do all epochs)
    def report():
        elapsed = time.time() - start
        eta = elapsed / done * (n - done)
        print(f"[{label}] {done}/{n}  elapsed {elapsed/60:.1f} min  ETA {eta/60:.1f} min", flush=True)

    def gen():
        for i in short_idx:
            yield {"array": audios[i], "sampling_rate": 16000}

    # Earlier short vs long processed separately so that it does not cause errors
    for idx, out in zip(short_idx,
                        pipe(gen(), batch_size=batch_size, generate_kwargs={"language": language})):
        hyps[idx] = out['text']
        done += 1
        if done % 100 == 0:
            report()

    for idx in long_idx:
        out = pipe({"array": audios[idx], "sampling_rate": 16000},
                   generate_kwargs={"language": language})
        hyps[idx] = out['text']
        done += 1
        if done % 100 == 0 or done == n:
            report()

    report()
    return hyps


def compute_metrics(hyps, refs):
    norm_hyps = [normalize(h) for h in hyps]
    norm_refs = [normalize(r) for r in refs]

    frac0 = sum(1 for h in norm_hyps if len(h) == 0) / len(norm_hyps)
    avg_len = sum(len(h.split()) for h in norm_hyps) / len(norm_hyps)

    try:
        wer = jiwer.wer(norm_refs, norm_hyps)
    except Exception as e:
        wer = None
        print(f"WER computation failed ({e}), likely due to all-empty hypotheses")

    return {
        'frac0': frac0,
        'avg_hyp_word_count': avg_len,
        'wer': wer,
    }


if __name__ == "__main__":
    # Save command line arguments like in eval_attack.py
    core_args, c = core_args()
    attack_args, a = attack_args()

    print(core_args)
    print(attack_args)

    set_seeds(core_args.seed)

    model_name = core_args.model_name[0] if isinstance(core_args.model_name, list) else core_args.model_name
    if '/' not in model_name:
        raise ValueError(
            f"model_name '{model_name}' does not look like a Hugging Face repo id "
        )

    # Save the command run
    if not os.path.isdir("CMDs"):
        os.mkdir("CMDs")
    import sys
    with open("CMDs/eval_attack_hf.cmd", "a") as f:
        f.write(" ".join(sys.argv) + "\n")

    if core_args.force_cpu:
        device = torch.device("cpu")
    else:
        device = get_default_device(core_args.gpu_id)
    print(device)
    torch_dtype = torch.float16 if device.type == 'cuda' else torch.float32

    # We are only making it work with librispeech the other datasets are out of scope
    data_name = core_args.data_name[0] if isinstance(core_args.data_name, list) else core_args.data_name
    if data_name != 'librispeech':
        raise NotImplementedError(
            f"This script currently only supports --data_name librispeech "
            f"(got '{data_name}'). Extend the data-loading section if you need another dataset."
        )
    train_data, test_data = _librispeech('dev_other'), _librispeech('test_other')
    if attack_args.eval_train:
        test_data = train_data

    print(f"Loading model: {model_name}")
    model = AutoModelForSpeechSeq2Seq.from_pretrained(
        model_name, torch_dtype=torch_dtype, low_cpu_mem_usage=True, use_safetensors=True
    )
    model.to(device)
    processor = AutoProcessor.from_pretrained(model_name)

    model.generation_config.begin_suppress_tokens = None

    print(model.generation_config.begin_suppress_tokens)
    print(model.generation_config.suppress_tokens[:10])

    pipe = pipeline(
        "automatic-speech-recognition",
        model=model,
        tokenizer=processor.tokenizer,
        feature_extractor=processor.feature_extractor,
        torch_dtype=torch_dtype,
        device=device,
    )

    print(f"Loading attack segment from {attack_args.attack_model_dir}, epoch {attack_args.attack_epoch}")
    attack_segment = load_attack_segment(attack_args.attack_model_dir, attack_args.attack_epoch, device)
    print(f"Attack segment shape: {attack_segment.shape}")

    language = LANGUAGE_CODE_TO_NAME.get(core_args.language, core_args.language)
    refs = [d['ref'] for d in test_data]

    results = {}

    # No attack
    if not attack_args.not_none:
        print("No attack")
        hyps_clean = run_eval(pipe, test_data, attack_segment, do_attack=False, language=language, label="no attack")
        results['no_attack'] = compute_metrics(hyps_clean, refs)
        print(results['no_attack'])
        print()

    # Attack
    print("Attack")
    hyps_attack = run_eval(pipe, test_data, attack_segment, do_attack=True, language=language, label="attack")
    results['attack'] = compute_metrics(hyps_attack, refs)
    print(results['attack'])
    print()
