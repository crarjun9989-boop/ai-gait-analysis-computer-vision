import pandas as pd
import numpy as np
import os


# ============================
# PATHS
# ============================

BASE_PATH = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

DATA_FILE = os.path.join(
    BASE_PATH,
    "output",
    "gait_data.csv"
)

OUTPUT_FILE = os.path.join(
    BASE_PATH,
    "output",
    "spatial_gait_parameters.csv"
)


# ============================
# LOAD DATA
# ============================

df = pd.read_csv(DATA_FILE)


print("========================")
print("SPATIAL GAIT ANALYSIS")
print("========================")


# ============================
# TIME INFORMATION
# ============================

time = df["time"].values


# ============================
# FOOT POSITIONS
# ============================

left_foot_x = df["left_ankle_x"].values
left_foot_y = df["left_ankle_y"].values

right_foot_x = df["right_ankle_x"].values
right_foot_y = df["right_ankle_y"].values



# ============================
# STEP LENGTH
# ============================

step_distance = np.sqrt(
    (left_foot_x - right_foot_x)**2 +
    (left_foot_y - right_foot_y)**2
)


average_step_length = np.mean(step_distance)



# ============================
# STRIDE LENGTH
# ============================

left_stride_distance = np.sqrt(
    np.diff(left_foot_x)**2 +
    np.diff(left_foot_y)**2
)


right_stride_distance = np.sqrt(
    np.diff(right_foot_x)**2 +
    np.diff(right_foot_y)**2
)


average_stride_length = np.mean(
    np.concatenate(
        [
            left_stride_distance,
            right_stride_distance
        ]
    )
)



# ============================
# DISTANCE TRAVELLED
# ============================

left_distance = np.sum(
    np.abs(np.diff(left_foot_x))
)

right_distance = np.sum(
    np.abs(np.diff(right_foot_x))
)


distance_travelled = (
    left_distance + right_distance
) / 2



# ============================
# WALKING SPEED
# ============================

total_time = time[-1] - time[0]


speed = distance_travelled / total_time



# ============================
# STEP WIDTH
# ============================

step_width = np.abs(
    left_foot_y - right_foot_y
)


average_step_width = np.mean(
    step_width
)



# ============================
# SAVE RESULTS
# ============================


results = pd.DataFrame({

    "Parameter":[
        "Average Step Length (pixels)",
        "Average Stride Length (pixels)",
        "Distance Travelled (pixels)",
        "Walking Speed (pixels/sec)",
        "Average Step Width (pixels)"
    ],

    "Value":[

        average_step_length,
        average_stride_length,
        distance_travelled,
        speed,
        average_step_width

    ]

})


results.to_csv(
    OUTPUT_FILE,
    index=False
)


print(results)


print("========================")
print("COMPLETE")
print("========================")

print(
    "Saved:",
    OUTPUT_FILE
)