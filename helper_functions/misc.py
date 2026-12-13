from pathlib import Path
import subprocess
from IPython.display import Video, display

#-------------------------------------------------------------------------------------------------------------------------------

def convert_video(input_path):
    input_path = Path(input_path)
    output_dir = Path(f'../Data/converted_videos/{input_path.stem}')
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

def display_video(clip_name, clip_type):
    plain_videos = Path('../Data/labeled-touches')
    annotated_videos = Path('../Data/pose-data')

    clip_class = clip_name[:-4]

    plain_path = plain_videos / clip_class / f'{clip_name}.mp4'

    annotated_path = annotated_videos / clip_class / clip_name / f'{clip_name}.avi'

    if clip_type == 'plain' or clip_type == 'both':
        display(Video(convert_video(plain_path)))

    if clip_type == 'annotated' or clip_type == 'both':
        display(Video(convert_video(annotated_path), embed=True))