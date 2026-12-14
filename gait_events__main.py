import pandas as pd
import numpy as np
import os
from scipy.signal import find_peaks


# ===============================
# PATHS
# ===============================

BASE_PATH = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

INPUT_FILE = os.path.join(
    BASE_PATH,
    "output",
    "gait_data.csv"
)

OUTPUT_FILE = os.path.join(
    BASE_PATH,
    "output",
    "gait_events.csv"
)


# ===============================
# LOAD DATA
# ===============================

print("Loading gait data...")

df = pd.read_csv(INPUT_FILE)


fps = 1 / np.mean(
    np.diff(df["time"])
)

print("FPS:", fps)


# ===============================
# SMOOTHING FUNCTION
# ===============================

def smooth(signal, window=5):

    return (
        pd.Series(signal)
        .rolling(window)
        .mean()
        .bfill()
        .values
    )



# ===============================
# ANKLE TRAJECTORY
# ===============================

left_y = smooth(
    df["left_ankle_y"]
)

right_y = smooth(
    df["right_ankle_y"]
)



# ===============================
# HEEL STRIKE DETECTION
# ===============================
# Heel strike occurs near lowest ankle velocity


left_velocity = np.gradient(
    left_y
)

right_velocity = np.gradient(
    right_y
)



left_events,_ = find_peaks(
    -left_velocity,
    distance=int(fps*0.4),
    prominence=0.5
)


right_events,_ = find_peaks(
    -right_velocity,
    distance=int(fps*0.4),
    prominence=0.5
)



# ===============================
# CREATE EVENT TABLE
# ===============================


events=[]


for i in left_events:

    events.append(
        [
            i,
            df.loc[i,"time"],
            "Left Heel Strike"
        ]
    )


for i in right_events:

    events.append(
        [
            i,
            df.loc[i,"time"],
            "Right Heel Strike"
        ]
    )



events = sorted(
    events,
    key=lambda x:x[0]
)



event_df = pd.DataFrame(
    events,
    columns=[
        "frame",
        "time",
        "event"
    ]
)



# gait cycle numbering

event_df["gait_cycle"] = (
    np.arange(len(event_df))//2
)+1



# ===============================
# SAVE
# ===============================


event_df.to_csv(
    OUTPUT_FILE,
    index=False
)



print("========================")
print("GAIT EVENTS COMPLETE")
print("========================")

print(
    event_df.head(10)
)


print(
    "Saved:",
    OUTPUT_FILE
)