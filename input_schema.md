A --> left fencer
B --> right fencer

All distances and things measured using distance (such as velocity) will use B - A as the convention
    - A is positive when on the left side

clip: {
    scale: float,    # Avg of the median torso lengths for each fencer across first few frames
    initial_x_distance: float,
    initial_y_distance: float,
    frames: list[frame]
}

frame: {
    frame_number: int,
    x_distance: float,       # Signed x component difference (fencer_A_x - fencer_B_x)
    y_distance: float,       # Signed y component difference (fencer_A_y - fencer_B_y)
    closing_speed: float     # Rate at which x component changes
    fencer_a: fencer,
    fencer_b: fencer
}

fencer: {
    normalized_pose: pose_data,         # Pose data normalized around center of torso
    torso_pos: [float, float],          # x/y for center of torso (avg of shoulder/torso position)
    torso_velocity: [float, float],     # Rate at which torso x/y components change
    arm_ext_distance: [float, float],   # x/y distance from wrist to center torso
    wrist_velocity: [float, float],     # Rate at which wrist x/y components change
    wrist_to_opponent: [float, float],  # x/y distance from wrist to opponent fencer torso
    shoulder_angle: float,              # angle between elbow, shoulder, and hip
    elbow_angle: float,                 # angle between wrist, elbow, shoulder
    leg_ext_distance: [float, float],   # x/y distance between both feet
}

pose_data: {
    shoulder, elbow, wrist, hip, knee, ankle (x/y for both weapon/off side)
}

metadata: {
    label,
    scale,
    initial_x_distance,
    initial_y_distance,
    n_frames,
    left_weapon_hand,
    right_weapon_hand
}

input: {
    frame_number,
    left_features*,
    right_features*,
    x_distance,
    y_distance,
    closing_speed,
}




