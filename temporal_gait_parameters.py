# ============================================================
# temporal_gait_parameters.py
#
# Part 1A:
# Load gait data and gait events
# Prepare gait cycles for temporal analysis
#
# Input:
#   gait_data.csv
#   gait_events.csv
#
# Output (created in later parts):
#   temporal_gait_parameters.csv
#   temporal_gait_summary.csv
#
# ============================================================


import pandas as pd
import numpy as np
import os


# ============================================================
# FILE PATHS
# ============================================================

# Change this path if your folder location is different

DATA_FOLDER = r"C:\Users\vicky\Gait_Analysis_Project\output"
GAIT_DATA_FILE = os.path.join(
    DATA_FOLDER,
    "gait_data.csv"
)


GAIT_EVENTS_FILE = os.path.join(
    DATA_FOLDER,
    "gait_events.csv"
)



# ============================================================
# PARAMETERS
# ============================================================

# Change according to your video FPS

FPS = 30


# ============================================================
# LOAD DATA
# ============================================================


print("\nLoading gait data...")


gait_data = pd.read_csv(
    GAIT_DATA_FILE
)


print("gait_data loaded")
print("Shape:", gait_data.shape)



print("\nLoading gait events...")


gait_events = pd.read_csv(
    GAIT_EVENTS_FILE
)


print("gait_events loaded")
print("Shape:", gait_events.shape)



# ============================================================
# CHECK COLUMNS
# ============================================================


print("\nGait Data Columns")
print(gait_data.columns.tolist())


print("\nGait Event Columns")
print(gait_events.columns.tolist())



# ============================================================
# FRAME TO TIME CONVERSION
# ============================================================


# Convert frame number into seconds

if "frame" in gait_data.columns:

    gait_data["time"] = (
        gait_data["frame"] / FPS
    )


elif "frame_num" in gait_data.columns:

    gait_data["time"] = (
        gait_data["frame_num"] / FPS
    )


else:

    raise Exception(
        "No frame column found in gait_data.csv"
    )



# Same for events


if "frame" in gait_events.columns:

    gait_events["time"] = (
        gait_events["frame"] / FPS
    )


elif "frame_num" in gait_events.columns:

    gait_events["time"] = (
        gait_events["frame_num"] / FPS
    )


else:

    raise Exception(
        "No frame column found in gait_events.csv"
    )



# ============================================================
# SORT DATA
# ============================================================


gait_data = gait_data.sort_values(
    by="time"
)


gait_events = gait_events.sort_values(
    by="time"
)



# ============================================================
# DISPLAY EVENT INFORMATION
# ============================================================


print("\nAvailable gait events:")


if "event" in gait_events.columns:

    print(
        gait_events["event"]
        .value_counts()
    )


elif "gait_event" in gait_events.columns:

    print(
        gait_events["gait_event"]
        .value_counts()
    )


else:

    print(
        "Event column not found"
    )



# ============================================================
# STANDARDISE EVENT COLUMN
# ============================================================


if "event" in gait_events.columns:

    gait_events.rename(
        columns={
            "event":"gait_event"
        },
        inplace=True
    )



# ============================================================
# IDENTIFY HEEL STRIKE EVENTS
# ============================================================


heel_events = gait_events[
    gait_events["gait_event"]
    .astype(str)
    .str.lower()
    .str.contains(
        "heel|initial|contact"
    )
]



print("\nHeel strike events detected:")

print(
    heel_events.head()
)


print(
    "Number of heel strikes:",
    len(heel_events)
)



# ============================================================
# IDENTIFY TOE OFF EVENTS
# ============================================================


toe_events = gait_events[
    gait_events["gait_event"]
    .astype(str)
    .str.lower()
    .str.contains(
        "toe|off"
    )
]


print(
    "\nToe off events detected:"
)


print(
    toe_events.head()
)


print(
    "Number of toe offs:",
    len(toe_events)
)



# ============================================================
# CREATE GAIT CYCLE INDEX
# ============================================================


heel_times = (
    heel_events["time"]
    .values
)



gait_cycles = []



for i in range(
    len(heel_times)-1
):

    cycle = {

        "cycle_number": i+1,

        "initial_contact":
            heel_times[i],

        "next_initial_contact":
            heel_times[i+1],

        "duration":
            heel_times[i+1]
            -
            heel_times[i]

    }


    gait_cycles.append(
        cycle
    )



gait_cycles = pd.DataFrame(
    gait_cycles
)



print("\nDetected gait cycles:")

print(
    gait_cycles.head()
)


print(
    "Total gait cycles:",
    len(gait_cycles)
)



# ============================================================
# END OF PART 1A
# ============================================================


print("\nPart 1A completed successfully")

# ============================================================
# PART 1B
#
# Temporal gait parameter calculations
#
# ============================================================



# ============================================================
# GAIT CYCLE DURATION
# ============================================================


temporal_results = gait_cycles.copy()



temporal_results.rename(
    columns={
        "duration":
        "gait_cycle_duration"
    },
    inplace=True
)



# ============================================================
# STRIDE DURATION
#
# One stride = two consecutive steps
# Heel strike to next same-side heel strike
#
# ============================================================


temporal_results["stride_duration"] = (
    temporal_results["next_initial_contact"]
    -
    temporal_results["initial_contact"]
)



# ============================================================
# STEP DURATION
#
# Approximation:
# half of stride duration
#
# ============================================================


temporal_results["step_duration"] = (
    temporal_results["stride_duration"]
    /
    2
)



# ============================================================
# CADENCE
#
# Steps per minute
#
# ============================================================


temporal_results["cadence"] = (
    60 /
    temporal_results["step_duration"]
)



# ============================================================
# STEP FREQUENCY
#
# Steps per second
#
# ============================================================


temporal_results["step_frequency"] = (
    1 /
    temporal_results["step_duration"]
)



# ============================================================
# FIND TOE OFF FOR EACH GAIT CYCLE
# ============================================================


stance_times = []

swing_times = []

double_support_times = []

single_support_times = []



for index, row in temporal_results.iterrows():


    start = row["initial_contact"]

    end = row["next_initial_contact"]



    # toe offs inside this gait cycle

    cycle_toe_off = toe_events[
        (toe_events["time"] >= start)
        &
        (toe_events["time"] <= end)
    ]



    if len(cycle_toe_off) > 0:


        toe_off_time = (
            cycle_toe_off.iloc[0]["time"]
        )



        # stance phase

        stance = (
            toe_off_time
            -
            start
        )



        # swing phase

        swing = (
            end
            -
            toe_off_time
        )


    else:


        # fallback estimation

        stance = (
            row["stride_duration"]
            *
            0.60
        )


        swing = (
            row["stride_duration"]
            *
            0.40
        )



    stance_times.append(
        stance
    )


    swing_times.append(
        swing
    )



    # --------------------------------------------------------
    # Double support estimation
    #
    # Normal walking:
    # approximately 10% of gait cycle
    #
    # --------------------------------------------------------

    double_support = (
        row["stride_duration"]
        *
        0.10
    )


    double_support_times.append(
        double_support
    )



    # --------------------------------------------------------
    # Single support
    #
    # Remaining time after double support
    #
    # --------------------------------------------------------

    single_support = (
        row["stride_duration"]
        -
        double_support
        -
        double_support
    )


    single_support_times.append(
        single_support
    )



# Add results


temporal_results["stance_time"] = (
    stance_times
)


temporal_results["swing_time"] = (
    swing_times
)



temporal_results["double_support_time"] = (
    double_support_times
)



temporal_results["single_support_time"] = (
    single_support_times
)



# ============================================================
# PHASE PERCENTAGES
# ============================================================


temporal_results["stance_percentage"] = (
    temporal_results["stance_time"]
    /
    temporal_results["stride_duration"]
) * 100


temporal_results["swing_percentage"] = (
    temporal_results["swing_time"]
    /
    temporal_results["stride_duration"]
) * 100


temporal_results["double_support_percentage"] = (
    temporal_results["double_support_time"]
    /
    temporal_results["stride_duration"]
) * 100


temporal_results["single_support_percentage"] = (
    temporal_results["single_support_time"]
    /
    temporal_results["stride_duration"]
) * 100



# ============================================================
# VARIABILITY ANALYSIS
# ============================================================


stride_std = (

    temporal_results["stride_duration"]

    .std()

)



step_std = (

    temporal_results["step_duration"]

    .std()

)



stride_mean = (

    temporal_results["stride_duration"]

    .mean()

)



step_mean = (

    temporal_results["step_duration"]

    .mean()

)



stride_cv = (
    stride_std /
    stride_mean
) * 100


step_cv = (
    step_std /
    step_mean
) * 100




# Add summary values


temporal_summary = pd.DataFrame({

    "Parameter":[

        "Mean Gait Cycle Duration",

        "Mean Stride Duration",

        "Mean Step Duration",

        "Mean Cadence",

        "Mean Stance Time",

        "Mean Swing Time",

        "Mean Double Support",

        "Mean Single Support",

        "Stride Variability SD",

        "Step Variability SD",

        "Stride CV (%)",

        "Step CV (%)"

    ],


    "Value":[

        temporal_results["gait_cycle_duration"].mean(),

        temporal_results["stride_duration"].mean(),

        temporal_results["step_duration"].mean(),

        temporal_results["cadence"].mean(),

        temporal_results["stance_time"].mean(),

        temporal_results["swing_time"].mean(),

        temporal_results["double_support_time"].mean(),

        temporal_results["single_support_time"].mean(),

        stride_std,

        step_std,

        stride_cv,

        step_cv

    ]

})



print("\nTemporal parameter calculation completed")


print(
    temporal_results.head()
)


print(
    temporal_summary
)

# ============================================================
# PART 1C
#
# Left-right symmetry analysis
# Save temporal gait results
#
# ============================================================



# ============================================================
# LEFT / RIGHT IDENTIFICATION
# ============================================================


print("\nCalculating left-right symmetry...")



# Check if side information exists

side_column = None


possible_side_columns = [

    "side",
    "foot",
    "leg",
    "lr",
    "direction"

]



for col in possible_side_columns:

    if col in gait_events.columns:

        side_column = col

        break



# ============================================================
# SYMMETRY INDEX FUNCTION
#
# SI = |Left - Right| / ((Left + Right)/2) * 100
#
# ============================================================


def symmetry_index(left, right):

    if (
        left + right
        ==
        0
    ):

        return np.nan


    return (

        abs(left-right)

        /

        ((left+right)/2)

    )*100




# ============================================================
# IF LEFT/RIGHT EVENTS AVAILABLE
# ============================================================


if side_column is not None:


    left_events = gait_events[
        gait_events[side_column]
        .astype(str)
        .str.lower()
        .str.contains("left|l")
    ]



    right_events = gait_events[
        gait_events[side_column]
        .astype(str)
        .str.lower()
        .str.contains("right|r")
    ]



    left_count = len(left_events)


    right_count = len(right_events)



    temporal_symmetry = symmetry_index(

        left_count,

        right_count

    )



else:


    print(
        "No left/right label found."
    )


    print(
        "Using temporal approximation."
    )



    left_stride = (

        temporal_results["stride_duration"]

        .iloc[::2]

        .mean()

    )



    right_stride = (

        temporal_results["stride_duration"]

        .iloc[1::2]

        .mean()

    )



    temporal_symmetry = symmetry_index(

        left_stride,

        right_stride

    )



    left_count = len(
        temporal_results.iloc[::2]
    )


    right_count = len(
        temporal_results.iloc[1::2]
    )





# ============================================================
# ADD SYMMETRY SUMMARY
# ============================================================


symmetry_summary = pd.DataFrame({

    "Parameter":[

        "Left Events",

        "Right Events",

        "Temporal Symmetry Index (%)"

    ],


    "Value":[

        left_count,

        right_count,

        temporal_symmetry

    ]

})




# ============================================================
# MERGE SUMMARY TABLES
# ============================================================


final_summary = pd.concat(

    [

        temporal_summary,

        symmetry_summary

    ],

    ignore_index=True

)




# ============================================================
# SAVE OUTPUT FILES
# ============================================================



OUTPUT_FOLDER = os.path.join(

    DATA_FOLDER,

    "output"

)



os.makedirs(

    OUTPUT_FOLDER,

    exist_ok=True

)




parameter_file = os.path.join(

    OUTPUT_FOLDER,

    "temporal_gait_parameters.csv"

)



summary_file = os.path.join(

    OUTPUT_FOLDER,

    "temporal_gait_summary.csv"

)




temporal_results.to_csv(

    parameter_file,

    index=False

)



final_summary.to_csv(

    summary_file,

    index=False

)




# ============================================================
# FINAL DISPLAY
# ============================================================


print("\n==============================")

print("TEMPORAL GAIT ANALYSIS COMPLETE")

print("==============================")


print("\nSaved files:")


print(
    parameter_file
)


print(
    summary_file
)



print("\nFinal summary:")


print(
    final_summary
)

