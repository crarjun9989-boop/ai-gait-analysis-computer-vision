import pandas as pd
import numpy as np
import os



# ============================================================
# PATHS
# ============================================================


DATA_FOLDER = r"C:\Users\vicky\Gait_Analysis_Project\ csv files"



GAIT_DATA_FILE = os.path.join(
    DATA_FOLDER,
    "gait_data.csv"
)


GAIT_EVENT_FILE = os.path.join(
    DATA_FOLDER,
    "gait_events.csv"
)



# ============================================================
# LOAD FILES
# ============================================================


print("\nLoading gait data...")


gait_data = pd.read_csv(
    GAIT_DATA_FILE
)



print(
    "Gait data loaded:",
    gait_data.shape
)



print("\nLoading gait events...")


gait_events = pd.read_csv(
    GAIT_EVENT_FILE
)



print(
    "Gait events loaded:",
    gait_events.shape
)



# ============================================================
# TIME INFORMATION
# ============================================================


if "time" not in gait_data.columns:

    fps = 30

    gait_data["time"] = (
        gait_data["frame"] / fps
    )



# ============================================================
# CHECK EVENT COLUMNS
# ============================================================


print("\nGait event columns:")

print(
    gait_events.columns.tolist()
)



# ============================================================
# FIND HEEL STRIKE EVENTS
# ============================================================


event_column = None


for col in gait_events.columns:

    if "event" in col.lower():

        event_column = col



if event_column is None:

    raise Exception(
        "No gait event column found"
    )



print(
    "\nUsing event column:",
    event_column
)



# ============================================================
# EXTRACT HEEL STRIKES
# ============================================================


heel_strikes = gait_events[

    gait_events[event_column]

    .astype(str)

    .str.contains(
        "heel|strike|HS",
        case=False,
        na=False
    )

]



print(
    "\nHeel strikes detected:",
    len(heel_strikes)
)



# ============================================================
# FRAME COLUMN
# ============================================================


if "frame" in heel_strikes.columns:

    hs_frames = (
        heel_strikes["frame"]
        .values
    )

else:

    hs_frames = (
        heel_strikes["frame_num"]
        .values
    )



hs_frames = np.sort(
    hs_frames
)



# ============================================================
# CREATE GAIT CYCLES
#
# One cycle = heel strike to next heel strike
#
# ============================================================


cycles = []



for i in range(
    len(hs_frames)-1
):

    start = hs_frames[i]

    end = hs_frames[i+1]


    cycles.append({

        "cycle": i+1,

        "start_frame": start,

        "end_frame": end

    })



cycles = pd.DataFrame(
    cycles
)



print(
    "\nGait cycles created:",
    len(cycles)
)



print(
    cycles.head()
)

# ============================================================
# PART 1B
#
# Calculate Xsens-style gait cycle parameters
#
# ============================================================


cycle_results = []


# Camera calibration
# Change if real-world calibration is available

PIXELS_PER_METRE = None



for index, row in cycles.iterrows():

    start = row["start_frame"]

    end = row["end_frame"]


    cycle_data = gait_data[

        (gait_data["frame"] >= start)

        &

        (gait_data["frame"] <= end)

    ]



    if len(cycle_data) < 2:
        continue



    # --------------------------------------------------------
    # TIME PARAMETERS
    # --------------------------------------------------------


    stride_time = (

        cycle_data["time"].iloc[-1]

        -

        cycle_data["time"].iloc[0]

    )



    if stride_time <= 0:

        continue



    cadence = 60 / stride_time



    # --------------------------------------------------------
    # FOOT POSITION
    # --------------------------------------------------------


    left_x = cycle_data["left_ankle_x"]

    left_y = cycle_data["left_ankle_y"]


    right_x = cycle_data["right_ankle_x"]

    right_y = cycle_data["right_ankle_y"]



    # --------------------------------------------------------
    # STEP LENGTH
    # --------------------------------------------------------


    step_length_pixels = np.mean(

        np.sqrt(

            (left_x-right_x)**2

            +

            (left_y-right_y)**2

        )

    )



    # --------------------------------------------------------
    # STRIDE LENGTH
    # --------------------------------------------------------


    left_distance = np.sum(

        np.sqrt(

            np.diff(left_x)**2

            +

            np.diff(left_y)**2

        )

    )


    right_distance = np.sum(

        np.sqrt(

            np.diff(right_x)**2

            +

            np.diff(right_y)**2

        )

    )


    stride_length_pixels = (

        left_distance

        +

        right_distance

    ) / 2



    # --------------------------------------------------------
    # WALKING SPEED
    # --------------------------------------------------------


    speed_pixels = (

        stride_length_pixels

        /

        stride_time

    )



    # --------------------------------------------------------
    # STANCE / SWING ESTIMATION
    #
    # From gait phase assumption
    #
    # --------------------------------------------------------


    stance_percentage = 60


    swing_percentage = 40



    stance_time = (

        stride_time

        *

        stance_percentage

        /

        100

    )



    swing_time = (

        stride_time

        *

        swing_percentage

        /

        100

    )



    # --------------------------------------------------------
    # STORE ONE ROW PER GAIT CYCLE
    # --------------------------------------------------------


    cycle_results.append({


        "Gait Cycle":

        row["cycle"],



        "Start Frame":

        start,



        "End Frame":

        end,



        "Stride Duration (s)":

        stride_time,



        "Cadence (steps/min)":

        cadence,



        "Step Length (pixels)":

        step_length_pixels,



        "Stride Length (pixels)":

        stride_length_pixels,



        "Walking Speed (pixels/s)":

        speed_pixels,



        "Stance Time (s)":

        stance_time,



        "Swing Time (s)":

        swing_time,



        "Stance (%)":

        stance_percentage,



        "Swing (%)":

        swing_percentage


    })



# Convert to dataframe


xsens_cycles = pd.DataFrame(
    cycle_results
)



print("\nXsens cycle parameters created")

print(
    xsens_cycles.head()
)


print(
    "\nTotal cycles:",
    len(xsens_cycles)
)
# ============================================================
# PART 1C
#
# Save final Xsens-style gait cycle report
#
# ============================================================


# ============================================================
# ADD SUMMARY INFORMATION
# ============================================================


if len(xsens_cycles) > 0:


    xsens_cycles["Step Time (s)"] = (

        xsens_cycles["Stride Duration (s)"]

        /

        2

    )


    xsens_cycles["Double Support Time (s)"] = (

        xsens_cycles["Stride Duration (s)"]

        *

        0.10

    )


    xsens_cycles["Single Support Time (s)"] = (

        xsens_cycles["Stride Duration (s)"]

        *

        0.40

    )



    xsens_cycles["Step Frequency (steps/min)"] = (

        xsens_cycles["Cadence (steps/min)"]

    )



# ============================================================
# LEFT-RIGHT SYMMETRY ESTIMATION
# ============================================================


    mean_step = (

        xsens_cycles["Step Length (pixels)"]

        .mean()

    )



    mean_stride = (

        xsens_cycles["Stride Length (pixels)"]

        .mean()

    )



    xsens_cycles["Step Length Symmetry (%)"] = (

        abs(

            xsens_cycles["Step Length (pixels)"]

            -

            mean_step

        )

        /

        mean_step

    ) * 100



    xsens_cycles["Stride Length Symmetry (%)"] = (

        abs(

            xsens_cycles["Stride Length (pixels)"]

            -

            mean_stride

        )

        /

        mean_stride

    ) * 100



# ============================================================
# UNIT CONVERSION OPTION
# ============================================================


if PIXELS_PER_METRE is not None:


    xsens_cycles["Step Length (m)"] = (

        xsens_cycles["Step Length (pixels)"]

        /

        PIXELS_PER_METRE

    )



    xsens_cycles["Stride Length (m)"] = (

        xsens_cycles["Stride Length (pixels)"]

        /

        PIXELS_PER_METRE

    )



    xsens_cycles["Walking Speed (m/s)"] = (

        xsens_cycles["Walking Speed (pixels/s)"]

        /

        PIXELS_PER_METRE

    )



else:


    print(

        "\nNo camera calibration available."

    )


    print(

        "Results saved in pixel units."

    )



# ============================================================
# SAVE FINAL REPORT
# ============================================================


OUTPUT_FILE = os.path.join(

    DATA_FOLDER,

    "xsens_style_gait_cycles.csv"

)



xsens_cycles.to_csv(

    OUTPUT_FILE,

    index=False

)



# ============================================================
# PRINT FINAL RESULT
# ============================================================


print("\n================================")

print("XSENS STYLE GAIT REPORT CREATED")

print("================================")


print(

    "\nSaved file:"

)


print(
    OUTPUT_FILE
)



print(

    "\nNumber of gait cycles:",

    len(xsens_cycles)

)



print(

    "\nFinal columns:"

)


print(

    xsens_cycles.columns.tolist()

)

print(
    "\nTotal cycles:",
    len(xsens_cycles)
)
# ==========================================
# SAVE XSENS STYLE GAIT CYCLES
# ==========================================

OUTPUT_FILE = os.path.join(
    DATA_FOLDER,
    "xsens_style_gait_cycles.csv"
)


xsens_cycles.to_csv(
    OUTPUT_FILE,
    index=False
)


print("\n================================")
print("XSENS STYLE GAIT REPORT CREATED")
print("================================")

print(
    "Saved:",
    OUTPUT_FILE
)

print(
    "Total cycles:",
    len(xsens_cycles)
)