import numpy as np                                # Mathematical operations
import pandas as pd                               # Read data from csv files
import matplotlib.pyplot as plt                   # Plotting
from scipy.signal import savgol_filter            # Smoothing data
import os                                         # File handling 

# =========================
# Functions
# =========================

# Function to read XPS data from a csv file
def read_xps_csv(filename):

    data = pd.read_csv(filename)
    BE = data["BE"].to_numpy()
    intensity = data["Intensity"].to_numpy()

    return BE, intensity

# Function to read parameters from a csv file
def read_parameters():

    params = pd.read_csv(
        "XPSBandGapAnalysis/260420data/parameters.csv"
    )

    return params

# Function to extract sample ID from filename
def get_sample_id(filename):

    basename = os.path.basename(filename)
    sample_id = int(
        basename.split("#")[1]
    )

    return sample_id

# Function to find the peak position in the XPS spectrum
def find_peak(BE, intensity):

    peak_idx = np.argmax(intensity)
    peak_BE = BE[peak_idx]

    return peak_BE, peak_idx

# Function to find the best edge segment for linear fitting
def find_best_edge_segment(
    BE,
    intensity_smooth,
    idx_edge,
    seg_len
):
    best_score = -1
    best_p = None
    best_rr = None

    for s in range(len(idx_edge) - seg_len + 1):

        # Get the segment of data for this window
        rr = idx_edge[s:s + seg_len]
        x_seg = BE[rr]
        y_seg = intensity_smooth[rr]

        # Fit a line to this segment
        p = np.polyfit(
            x_seg,
            y_seg,
            1
        )

        # Calculate R2 of the fit
        y_fit = np.polyval(p, x_seg)
        SS_res = np.sum((y_seg - y_fit) ** 2)
        SS_tot = np.sum((y_seg - np.mean(y_seg)) ** 2)
        R2 = 1 - SS_res / (SS_tot + 1e-12)

        # We want a high R2 and a steep slope (large |p[0]|)
        score = R2 * abs(p[0])


        if score > best_score:

            best_score = score
            best_p = p
            best_rr = rr

    return best_score, best_p, best_rr

# Function to calculate the onset energy from the baseline and edge fits
def calculate_onset(
    p_base,
    p_edge
):

    a0 = p_base[0]
    b0 = p_base[1]
    a1 = p_edge[0]
    b1 = p_edge[1]
    E_onset = (b0 - b1) / (a1 - a0)
    onset_intensity = a0 * E_onset + b0

    return E_onset, onset_intensity




# =========================
# Main Program
# =========================

# Example usage with a single file - you can loop over multiple files as needed
filename = "XPSBandGapAnalysis/260420data/#220#O1s.csv"
sample_id = get_sample_id(filename)
print("Sample ID =", sample_id)
BE, intensity = read_xps_csv(filename)

# Smooth the intensity data to reduce noise
# window length: 12    polynomial order: 3
intensity_smooth = savgol_filter(intensity, 12, 3)

# Read parameters for this sample from the parameters.csv file
params = read_parameters()
row = params[params["Sample"] == sample_id].iloc[0]

edge_min = row["EdgeMin"]
edge_max = row["EdgeMax"]
base_min = row["BaseMin"]
base_max = row["BaseMax"]

seg_len = int(row["SegLen"])


# Create masks to select the edge and baseline regions
edge_mask = (
    (BE >= edge_min) &
    (BE <= edge_max)
)

idx_edge = np.where(edge_mask)[0]

base_mask = (
    (BE >= base_min) &
    (BE <= base_max)
)

# Fit a line to the baseline region
p_base = np.polyfit(
    BE[base_mask],
    intensity_smooth[base_mask],
    1
)

a0 = p_base[0]
b0 = p_base[1]

# Find the best edge segment for linear fitting
best_score, best_p, best_rr = find_best_edge_segment(
    BE,
    intensity_smooth,
    idx_edge,
    seg_len
)
a1 = best_p[0]
b1 = best_p[1]

E_onset, onset_intensity = calculate_onset(
    p_base,
    best_p
)

peak_BE, peak_idx = find_peak(BE, intensity_smooth)
Eg = E_onset - peak_BE

print(f"Function Onset = {E_onset:.1f}")
print(f"Function Intensity = {onset_intensity:.0f}")
print(f"Peak Position = {peak_BE:.1f} eV")
print(f"Bandgap Eg = {Eg:.1f} eV")



# -------------------------
# Figure 1: Full spectrum
# -------------------------
plt.figure()
plt.title(
    f"Sample {sample_id} - Full Spectrum"
)

plt.plot(BE, intensity, label="Raw")

plt.plot(BE, intensity_smooth, label="Smoothed")
plt.plot(
    peak_BE,
    intensity_smooth[peak_idx],
    "ro",
    label="Peak"
)

plt.plot(
    BE[base_mask],
    intensity_smooth[base_mask],
    "go",
    label="Baseline Region"
)

plt.plot(
    BE[edge_mask],
    intensity_smooth[edge_mask],
    "bo",
    label="Edge Region"
)
plt.plot(
    BE,
    a0 * BE + b0,
    "--",
    label="Baseline Fit"
)
plt.plot(
    BE[best_rr],
    intensity_smooth[best_rr],
    "mo",
    label="Best Edge Segment"
)

plt.plot(
    BE,
    a1 * BE + b1,
    "--",
    label="Best Edge Fit"
)


plt.plot(
    E_onset,
    onset_intensity,
    "ks",
    label="Onset"
)






plt.gca().invert_xaxis()

# -------------------------
# Figure 2: Onset zoom view
# -------------------------
plt.figure()



plt.title(
    f"Sample {sample_id} - Onset Zoom"
)

zoom_mask = (
    (BE >= E_onset - 3) &
    (BE <= E_onset + 3)
)

plt.scatter(
    BE[zoom_mask],
    intensity_smooth[zoom_mask],
    label="Raw Data"
)
plt.plot(
    BE[zoom_mask],
    a0 * BE[zoom_mask] + b0,
    "--",
    label="Baseline Fit"
)

plt.plot(
    BE[zoom_mask],
    a1 * BE[zoom_mask] + b1,
    "--",
    label="Best Edge Fit"
)
plt.plot(
    E_onset,
    onset_intensity,
    "ks",
    markersize=8,
    label="Onset"
)

plt.gca().invert_xaxis()
plt.xlim(
    E_onset + 3.5,
    E_onset - 3.5
)
plt.ylim(
    onset_intensity - 100,
    onset_intensity + 1000
)


plt.show()
