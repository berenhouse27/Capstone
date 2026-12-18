from pathlib import Path
import subprocess
from IPython.display import Video, display
import shutil
import random

#-------------------------------------------------------------------------------------------------------------------------------

def split_data(data_folder: Path,
               output_folder: Path,
               train_p: float,
               test_p: float,
               seed: int = 0) -> dict:
    """
    Split clip folders into train / test / validation, keeping each clip with its mirrored copy
        data_folder: folder containing one subfolder per class, each holding clip folders
        output_folder: where train/, test/ and validation/ are created (must not exist yet)
        train_p: fraction of groups for training
        test_p: fraction of groups for testing. Whatever is left over goes to validation
        seed: random seed, so the split can be reproduced

        return: dict of {split name: list of 'class/clip' strings}
    """
    if train_p + test_p > 1:
        raise ValueError("train_p + test_p must be at most 1")

    rng = random.Random(seed)
    output_folder.mkdir(parents=True)

    # Collect clips, grouped by original clip. Each group is stratified by its original class
    groups_by_class = {}                                   # {original class: {group key: [clip folders]}}
    for class_dir in sorted(p for p in data_folder.iterdir() if p.is_dir()):
        for clip_dir in sorted(p for p in class_dir.iterdir() if p.is_dir()):
            key = clip_dir.name
            original_class = re.match(r'(left|right|simul)', key)
            original_class = original_class.group(1) if original_class else class_dir.name
            groups_by_class.setdefault(original_class, {}).setdefault(key, []).append(clip_dir)

    splits = {'train': [], 'test': [], 'validation': []}

    for original_class, groups in groups_by_class.items():
        keys = sorted(groups)
        rng.shuffle(keys)

        n = len(keys)
        n_test = round(n * test_p)
        n_val = round(n * (1 - train_p - test_p))
        n_train = n - n_test - n_val

        assignment = {'train': keys[:n_train],
                      'test': keys[n_train:n_train + n_test],
                      'validation': keys[n_train + n_test:]}

        for split, split_keys in assignment.items():
            for key in split_keys:
                for clip_dir in groups[key]:
                    dest = output_folder / split / clip_dir.parent.name / clip_dir.name
                    shutil.copytree(clip_dir, dest)
                    splits[split].append(f'{clip_dir.parent.name}/{clip_dir.name}')

    for split, clips in splits.items():
        print(f"{split:<11}: {len(clips)} clips")

    return splits

#-------------------------------------------------------------------------------------------------------------------------------

def convert_video(input_path):
    input_path = Path(input_path)
    output_dir = Path(f'../Data/converted_videos/{input_path.stem}').resolve()
    output_dir.mkdir(exist_ok=True, parents=True)

    if input_path.suffix == '.avi': 
        output_path = output_dir / f'annotated_{input_path.stem}.mp4'
        
    else:
        output_path = output_dir / f'plain_{input_path.stem}.mp4'

    subprocess.run([
        "ffmpeg", "-y",
        "-i", str(input_path),
        "-c:v", "libx264",
        "-profile:v", "baseline",
        "-level", "3.0",
        "-pix_fmt", "yuv420p",
        "-c:a", "aac",
        "-b:a", "128k",
        "-movflags", "+faststart",
        str(output_path)
    ], check=True, capture_output=True)

    return output_path

#-------------------------------------------------------------------------------------------------------------------------------

def display_video(data_dir, clip_name, clip_type):
    plain_videos = data_dir / 'labeled-touches'
    annotated_videos = data_dir / 'pose-data'

    clip_class = clip_name[:-4]

    plain_path = plain_videos / clip_class / f'{clip_name}.mp4'

    annotated_path = annotated_videos / clip_class / clip_name / f'{clip_name}.avi'

    if clip_type == 'plain' or clip_type == 'both':
        display(Video(convert_video(plain_path), embed=True))

    if clip_type == 'annotated' or clip_type == 'both':
        display(Video(convert_video(annotated_path), embed=True))