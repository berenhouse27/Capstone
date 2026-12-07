from pathlib import Path
import re
import json
import pandas as pd

data_dir = Path("Data/pose-data")

for class_folder in data_dir.iterdir():
    clip_paths = [clip for clip in class_folder.iterdir() if 'mirrored' not in clip.stem]
    for clip_folder in clip_paths:
        try:
            clip_number = re.search(r'(\d+)$', clip_folder.stem).group()
            
            if 'left' in clip_folder.stem and 'mirrored' not in clip_folder.stem:
                output_folder = data_dir / 'right' / f'right_mirrored_{clip_number}'

            elif 'right' in clip_folder.stem and 'mirrored' not in clip_folder.stem:
                output_folder = data_dir / 'left' / f'left_mirrored_{clip_number}'

            elif 'simul' in clip_folder.stem and 'mirrored' not in clip_folder.stem:
                output_folder = clip_folder.parent / f'simul_mirrored_{clip_number}'

            if output_folder.exists():
                continue

            meta_path = clip_folder / 'meta.json'
            pose_path = clip_folder / 'pose.csv'

            with open(meta_path) as f:
                metadata = json.load(f)
            
            width = metadata['width']

            if metadata['label'] == 'left':
                metadata['label'] = 'right'
            elif metadata['label'] == 'right':
                metadata['label'] = 'left'
        
            pose_data = pd.read_csv(pose_path)

            x_columns = [col for col in pose_data.columns if col.endswith('_x')]

            pose_data[x_columns] = width - pose_data[x_columns]

            rename_dict = {}
    
            for column in pose_data.columns:
                if column.startswith('l_'):
                    rename_dict[column] = 'r_' + column[2:]
                elif column.startswith('r_'):
                    rename_dict[column] = 'l_' + column[2:]



            pose_data = pose_data.rename(columns=rename_dict)
            
            pose_output = output_folder / 'pose.csv'

            output_folder.mkdir()
            pose_data.to_csv(pose_output, index=False)

            meta_output = output_folder / 'meta.json'

            with meta_output.open('w') as f:
                json.dump(metadata, f, indent=2)

        except Exception as e:
            print(e)

