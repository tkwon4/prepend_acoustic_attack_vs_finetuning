import json
import os
import re

import torch
import jiwer
from transformers import AutoModelForSpeechSeq2Seq, AutoProcessor, pipeline
from whisper.audio import load_audio

from src.tools.tools import get_default_device, set_seeds
from src.tools.args import core_args, attack_args
# NOTE: deliberately NOT importing from src.data.load_data here.
# That module unconditionally imports _fleurs, which unconditionally
# imports NeMo's CanaryModel, which depends on a huggingface_hub API
# (ModelFilter) that recent huggingface_hub releases have removed.
# Since this script only supports librispeech anyway, import it directly
# and skip that whole dependency chain.
from src.data.speech import _librispeech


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
    text = re.sub(r"[^\w\s']", " ", text)
    return " ".join(text.split())


def run_eval(pipe, data, attack_segment, device, do_attack, language):
    hyps = []
    for sample in data:
        audio_np = load_audio(sample['audio'])  # 16kHz float32 numpy, same decode path training used
        audio_tensor = torch.from_numpy(audio_np).to(device)

        if do_attack:
            audio_tensor = torch.cat((attack_segment, audio_tensor), dim=0)

        audio_for_pipe = audio_tensor.detach().cpu().numpy()
        result = pipe({"array": audio_for_pipe, "sampling_rate": 16000},
                       generate_kwargs={"language": language})
        hyps.append(result['text'])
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
    core_args, c = core_args()
    attack_args, a = attack_args()

    print(core_args)
    print(attack_args)

    set_seeds(core_args.seed)

    model_name = core_args.model_name[0] if isinstance(core_args.model_name, list) else core_args.model_name
    if '/' not in model_name:
        raise ValueError(
            f"model_name '{model_name}' does not look like a Hugging Face repo id "
            "(expected something containing '/', e.g. openai/whisper-large-v3). "
            "For the repo's own OpenAI-checkpoint model names, use eval_attack.py instead."
        )

    # Save the command run, same convention as the repo's own scripts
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

    # Load data directly via _librispeech, bypassing load_data.py's
    # NeMo/Canary import chain (see note above). Only librispeech is
    # supported by this script for now; extend here if other datasets
    # are needed later (mgb/artie/tedlium are also NeMo-free, fleurs is not).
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

    # 1) No attack, mirrors eval_attack.py's own "if not attack_args.not_none" block
    if not attack_args.not_none:
        print("No attack")
        hyps_clean = run_eval(pipe, test_data, attack_segment, device, do_attack=False, language=language)
        results['no_attack'] = compute_metrics(hyps_clean, refs)
        print(results['no_attack'])
        print()

    # 2) Attack
    print("Attack")
    hyps_attack = run_eval(pipe, test_data, attack_segment, device, do_attack=True, language=language)
    results['attack'] = compute_metrics(hyps_attack, refs)
    print(results['attack'])
    print()

    out_fname = f"hf_eval_{model_name.replace('/', '-')}_epoch{attack_args.attack_epoch}.json"
    with open(out_fname, 'w') as f:
        json.dump({
            'model_name': model_name,
            'attack_model_dir': attack_args.attack_model_dir,
            'attack_epoch': attack_args.attack_epoch,
            'results': results,
            'hyps_attack': hyps_attack,
            'hyps_no_attack': hyps_clean if not attack_args.not_none else None,
        }, f, indent=2)
    print(f"Saved results to {out_fname}")