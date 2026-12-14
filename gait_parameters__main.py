import pandas as pd
import os
import numpy as np


# ============================
# PATHS
# ============================

BASE_PATH = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

EVENT_FILE = os.path.join(
    BASE_PATH,
    "output",
    "gait_events.csv"
)

DATA_FILE = os.path.join(
    BASE_PATH,
    "output",
    "gait_data.csv"
)

OUTPUT_FILE = os.path.join(
    BASE_PATH,
    "output",
    "gait_parameters.csv"
)


# ============================
# LOAD DATA
# ============================

events = pd.read_csv(EVENT_FILE)

data = pd.read_csv(DATA_FILE)


print("======================")
print("GAIT PARAMETER ANALYSIS")
print("======================")


fps = 1 / data["time"].diff().mean()

print("FPS:", round(fps,2))


# ============================
# HEEL STRIKE EVENTS
# ============================


right_hs = events[
    events["event"]=="Right Heel Strike"
]["time"].values


left_hs = events[
    events["event"]=="Left Heel Strike"
]["time"].values



# ============================
# STRIDE TIME
# ============================


right_stride = np.diff(right_hs)

left_stride = np.diff(left_hs)


avg_right_stride = np.mean(right_stride)

avg_left_stride = np.mean(left_stride)


avg_stride = np.mean(
    np.concatenate(
        [right_stride,left_stride]
    )
)



# ============================
# STEP TIME
# ============================


all_steps = np.sort(
    np.concatenate(
        [right_hs,left_hs]
    )
)


step_time = np.diff(all_steps)


avg_step_time = np.mean(step_time)



# ============================
# CADENCE
# ============================


total_time = data["time"].iloc[-1]


steps = len(all_steps)


cadence = (
    steps / total_time
) * 60



# ============================
# VARIABILITY
# ============================


stride_std = np.std(
    np.concatenate(
        [right_stride,left_stride]
    )
)


stride_cv = (
    stride_std / avg_stride
) * 100



# ============================
# SYMMETRY INDEX
# ============================


symmetry_index = (
    abs(avg_right_stride - avg_left_stride)
    /
    ((avg_right_stride + avg_left_stride)/2)
) * 100



# ============================
# APPROX STANCE & SWING
# ============================

# Approximation:
# stance = 60% gait cycle
# swing = 40% gait cycle


stance_time = avg_stride * 0.60

swing_time = avg_stride * 0.40



# ============================
# SAVE RESULTS
# ============================


results = pd.DataFrame({

"Parameter":[

"Average stride duration",
"Average step duration",
"Cadence",
"Right stride duration",
"Left stride duration",
"Stance time",
"Swing time",
"Stride variability CV %",
"Symmetry index %"

],


"Value":[

avg_stride,
avg_step_time,
cadence,
avg_right_stride,
avg_left_stride,
stance_time,
swing_time,
stride_cv,
symmetry_index

]

})


results.to_csv(
    OUTPUT_FILE,
    index=False
)



print(results)


print("======================")
print("COMPLETE")
print("======================")

print(
"Saved:",
OUTPUT_FILE
)