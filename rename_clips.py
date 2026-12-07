from pathlib import Path
import re

clips = Path("Data/labeled-touches")

left_clips = clips / 'left'
right_clips = clips / 'right'
simul_clips = clips / 'simul'


for clip_dir in [left_clips, right_clips, simul_clips]:
    clip_paths = list(clip_dir.glob("*.mp4"))
    for i, clip in enumerate(sorted(clip_paths)):
         
        new_name = f"{i}{clip.suffix}"
        new_path = clip.parent / new_name

        clip.rename(new_path)

    clip_paths = list(clip_dir.glob("*.mp4"))
    for n, n_clip in enumerate(sorted(clip_paths)):
        class_name = n_clip.parent.stem
        
        new_name = f"{class_name}_{n:03d}{n_clip.suffix}"
        new_path = n_clip.parent / new_name

        n_clip.rename(new_path)

