# ============================================================
# spatial_gait_parameters.py
#
# PART 1A
#
# Load YOLO gait data
# Prepare spatial coordinates
#
# ============================================================


import pandas as pd
import numpy as np
import os



# ============================================================
# PATH SETTINGS
# ============================================================


DATA_FOLDER = r"C:\Users\vicky\Gait_Analysis_Project\output"



GAIT_FILE = os.path.join(
    DATA_FOLDER,
    "gait_data.csv"
)



OUTPUT_FOLDER = DATA_FOLDER



# ============================================================
# LOAD DATA
# ============================================================


print("\nLoading gait data...")


df = pd.read_csv(
    GAIT_FILE
)


print("\nData loaded successfully")

print(
    df.head()
)


print("\nColumns:")

print(
    df.columns.tolist()
)



# ============================================================
# TIME INFORMATION
# ============================================================


if "time" in df.columns:

    time = df["time"]

else:

    print(
        "Time column missing. Creating frame time."
    )


    fps = 30


    df["time"] = (
        df["frame"]
        /
        fps
    )



# ============================================================
# EXTRACT ANKLE COORDINATES
#
# YOLO ankle points represent foot position
#
# ============================================================


left_x = df["left_ankle_x"]

left_y = df["left_ankle_y"]


right_x = df["right_ankle_x"]

right_y = df["right_ankle_y"]




# ============================================================
# CREATE COORDINATE TABLE
# ============================================================


spatial_data = pd.DataFrame()



spatial_data["frame"] = df["frame"]


spatial_data["time"] = df["time"]



# Left ankle position

spatial_data["left_foot_x"] = left_x

spatial_data["left_foot_y"] = left_y



# Right ankle position

spatial_data["right_foot_x"] = right_x

spatial_data["right_foot_y"] = right_y




# ============================================================
# REMOVE MISSING VALUES
# ============================================================


spatial_data = spatial_data.dropna()



spatial_data.reset_index(
    drop=True,
    inplace=True
)



print("\nPrepared spatial coordinates")


print(
    spatial_data.head()
)



# ============================================================
# PIXEL DISPLACEMENT
# ============================================================


spatial_data["left_displacement"] = np.sqrt(

    spatial_data["left_foot_x"].diff()**2

    +

    spatial_data["left_foot_y"].diff()**2

)



spatial_data["right_displacement"] = np.sqrt(

    spatial_data["right_foot_x"].diff()**2

    +

    spatial_data["right_foot_y"].diff()**2

)



# First frame has no movement

spatial_data.fillna(
    0,
    inplace=True
)



print(
    "\nFoot displacement calculated"
)



# ============================================================
# SAVE INTERMEDIATE DATA
# ============================================================


spatial_data.to_csv(

    os.path.join(
        OUTPUT_FOLDER,
        "spatial_coordinates.csv"
    ),

    index=False

)



print(
    "\nPart 1A completed"
)


# ============================================================
# PART 1B
#
# Spatial gait parameter calculations
#
# ============================================================



# ============================================================
# STEP LENGTH
#
# Distance between opposite feet
#
# Left foot to right foot displacement
#
# ============================================================


spatial_data["step_length_pixels"] = np.sqrt(

    (

        spatial_data["left_foot_x"]

        -

        spatial_data["right_foot_x"]

    )**2

    +

    (

        spatial_data["left_foot_y"]

        -

        spatial_data["right_foot_y"]

    )**2

)



print(
    "\nStep length calculated"
)




# ============================================================
# STEP WIDTH
#
# Lateral separation between feet
#
# ============================================================


spatial_data["step_width_pixels"] = abs(

    spatial_data["left_foot_x"]

    -

    spatial_data["right_foot_x"]

)



print(
    "\nStep width calculated"
)




# ============================================================
# STRIDE LENGTH
#
# Same foot displacement over one gait cycle
#
# Using ankle trajectory
#
# ============================================================



spatial_data["left_stride_pixels"] = (

    spatial_data["left_foot_x"].diff()

    .abs()

)



spatial_data["right_stride_pixels"] = (

    spatial_data["right_foot_x"].diff()

    .abs()

)



spatial_data["stride_length_pixels"] = (

    (

        spatial_data["left_stride_pixels"]

        +

        spatial_data["right_stride_pixels"]

    )

    /

    2

)



spatial_data["stride_length_pixels"].fillna(

    0,

    inplace=True

)



print(
    "\nStride length calculated"
)




# ============================================================
# FRAME TIME DIFFERENCE
#
# ============================================================



spatial_data["time_difference"] = (

    spatial_data["time"]

    .diff()

)



spatial_data["time_difference"].replace(

    0,

    np.nan,

    inplace=True

)



spatial_data["time_difference"].fillna(

    1/30,

    inplace=True

)




# ============================================================
# VELOCITY
#
# pixels per second
#
# ============================================================



spatial_data["walking_speed_pixels"] = (

    spatial_data["step_length_pixels"]

    /

    spatial_data["time_difference"]

)



print(
    "\nWalking speed calculated"
)




# ============================================================
# TOTAL DISTANCE TRAVELLED
#
# ============================================================



total_distance_pixels = (

    spatial_data["left_displacement"].sum()

    +

    spatial_data["right_displacement"].sum()

)





# ============================================================
# SUMMARY TABLE
#
# ============================================================



spatial_summary = pd.DataFrame({

    "Parameter":[


        "Mean Step Length (pixels)",


        "Mean Stride Length (pixels)",


        "Mean Step Width (pixels)",


        "Mean Walking Speed (pixels/sec)",


        "Total Distance Travelled (pixels)"


    ],



    "Value":[


        spatial_data["step_length_pixels"].mean(),


        spatial_data["stride_length_pixels"].mean(),


        spatial_data["step_width_pixels"].mean(),


        spatial_data["walking_speed_pixels"].mean(),


        total_distance_pixels


    ]

})





print(
    "\nSpatial Summary"
)


print(
    spatial_summary
)


# ============================================================
# PART 1C
#
# Foot velocity
# Foot acceleration
# Final spatial gait output
#
# ============================================================



# ============================================================
# FOOT VELOCITY
#
# Change in position / time
#
# ============================================================


spatial_data["left_foot_velocity"] = (

    spatial_data["left_displacement"]

    /

    spatial_data["time_difference"]

)



spatial_data["right_foot_velocity"] = (

    spatial_data["right_displacement"]

    /

    spatial_data["time_difference"]

)



print(
    "\nFoot velocity calculated"
)




# ============================================================
# FOOT ACCELERATION
#
# Change in velocity / time
#
# ============================================================



spatial_data["left_foot_acceleration"] = (

    spatial_data["left_foot_velocity"].diff()

    /

    spatial_data["time_difference"]

)



spatial_data["right_foot_acceleration"] = (

    spatial_data["right_foot_velocity"].diff()

    /

    spatial_data["time_difference"]

)



spatial_data.fillna(

    0,

    inplace=True

)



print(
    "\nFoot acceleration calculated"
)




# ============================================================
# LEFT RIGHT COMPARISON
#
# ============================================================



left_step_mean = (

    spatial_data["left_displacement"]

    .mean()

)



right_step_mean = (

    spatial_data["right_displacement"]

    .mean()

)



# Symmetry index

if (

    left_step_mean

    +

    right_step_mean

) != 0:


    spatial_symmetry = (

        abs(
            left_step_mean-right_step_mean
        )

        /

        (

            (

                left_step_mean

                +

                right_step_mean

            )

            /

            2

        )

    ) * 100


else:

    spatial_symmetry = np.nan




spatial_summary.loc[len(spatial_summary)] = [

    "Left Right Foot Symmetry Index (%)",

    spatial_symmetry

]



# ============================================================
# PIXEL TO METRE CONVERSION
#
# OPTIONAL
#
# Change calibration value if known
#
# ============================================================



PIXELS_PER_METRE = None



if PIXELS_PER_METRE is not None:


    spatial_data["step_length_m"] = (

        spatial_data["step_length_pixels"]

        /

        PIXELS_PER_METRE

    )



    spatial_data["stride_length_m"] = (

        spatial_data["stride_length_pixels"]

        /

        PIXELS_PER_METRE

    )



    spatial_data["walking_speed_mps"] = (

        spatial_data["walking_speed_pixels"]

        /

        PIXELS_PER_METRE

    )



else:


    print(

        "\nNo camera calibration provided."

    )


    print(

        "Results saved in pixels."

    )




# ============================================================
# SAVE FINAL FILES
#
# ============================================================



parameter_output = os.path.join(

    OUTPUT_FOLDER,

    "spatial_parameters.csv"

)



summary_output = os.path.join(

    OUTPUT_FOLDER,

    "spatial_summary.csv"

)



spatial_data.to_csv(

    parameter_output,

    index=False

)



spatial_summary.to_csv(

    summary_output,

    index=False

)




# ============================================================
# FINAL DISPLAY
# ============================================================


print("\n==============================")

print("SPATIAL GAIT ANALYSIS COMPLETE")

print("==============================")



print("\nSaved files:")


print(
    parameter_output
)


print(
    summary_output
)



print("\nSummary:")


print(
    spatial_summary
)

