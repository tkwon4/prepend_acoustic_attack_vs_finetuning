import os

def build_pair_list(librispeech_split_dir, output_file):
    with open(output_file, 'w') as out:
        for speaker_id in os.listdir(librispeech_split_dir):
            speaker_path = os.path.join(librispeech_split_dir, speaker_id)
            if not os.path.isdir(speaker_path):
                continue
            for chapter_id in os.listdir(speaker_path):
                chapter_path = os.path.join(speaker_path, chapter_id)
                trans_file = os.path.join(chapter_path, f'{speaker_id}-{chapter_id}.trans.txt')
                if not os.path.exists(trans_file):
                    continue
                with open(trans_file, 'r') as f:
                    for line in f:
                        utt_id, text = line.strip().split(' ', 1)
                        audio_path = os.path.join(chapter_path, f'{utt_id}.flac')
                        out.write(f'{utt_id} {audio_path} {text}\n')

base = '/home/tkwon3/data/librispeech/LibriSpeech'
build_pair_list(f'{base}/dev-other', f'{base}/dev-other/audio_ref_pair_list')
build_pair_list(f'{base}/test-other', f'{base}/test-other/audio_ref_pair_list')