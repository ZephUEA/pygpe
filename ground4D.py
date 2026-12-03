import os

import matplotlib.pyplot as plt
import numpy as np

import animation as ani
import pygpe.spinone as gpe
from pygpe.shared.utils import handle_array


def centreSlice(component) -> np.ndarray:
    """Returns the 2D (x, y) slice of a 4D array through the centre of z and w."""
    nz, nw = component.shape[2], component.shape[3]
    return handle_array(component[:, :, nz // 2, nw // 2])


def getData(psi: gpe.SpinOneWavefunction, params: dict, fileName: str, dataPath: str) -> dict:
    """Evolves the wavefunction, saving the full 4D wavefunction to HDF5 every
    `frameRate` steps and returning 2D centre slices of each component for plotting.
    """
    os.makedirs(dataPath, exist_ok=True)
    data = gpe.DataManager(fileName, dataPath, psi, params)
    percentages = max(params["nt"] // 100, 1)
    results = {"times": [], "plus": [], "zero": [], "minus": []}

    for i in range(params["nt"]):

        if i % params["frameRate"] == 0:  # Save wavefunction data (this also updates real space)
            data.save_wavefunction(psi)
            results["times"].append(params["t"])
            results["plus"].append(centreSlice(psi.plus_component))
            results["zero"].append(centreSlice(psi.zero_component))
            results["minus"].append(centreSlice(psi.minus_component))

        if i % percentages == 0:
            print(f"{i // percentages}% ")

        # Evolve wavefunction
        gpe.step_wavefunction(psi, params)

        params["t"] += params["dt"]  # Increment time count

    return results


def takeFrame(frames_dir: str, params: dict, frame: int, results: dict, grid: gpe.Grid) -> None:
    fig, axs = plt.subplots(2, 3, figsize=(27, 16))
    frame_path = f"{frames_dir}/frame_{frame:04d}.png"

    xMesh = centreSlice(grid.x_mesh)
    yMesh = centreSlice(grid.y_mesh)

    labels = {"plus": "+1", "zero": "0", "minus": "-1"}
    for col, key in enumerate(["plus", "zero", "minus"]):
        component = results[key][frame]

        dens = axs[0][col].pcolormesh(xMesh, yMesh, abs(component) ** 2, vmin=0, vmax=params["n0"])
        fig.colorbar(dens, ax=axs[0][col])
        axs[0][col].set_title(rf"$|\psi_{{{labels[key]}}}|^2$")

        phase = axs[1][col].pcolormesh(xMesh, yMesh, np.angle(component), vmin=-np.pi, vmax=np.pi)
        fig.colorbar(phase, ax=axs[1][col])
        axs[1][col].set_title(rf"$\arg(\psi_{{{labels[key]}}})$")

    state = "Ferromagnetic" if params["c2"] < 0 else "Polar"
    fig.suptitle(f"Spin-1 components, (x, y) slice at z = w = 0: {state}, t = {results['times'][frame]:.2f}")
    plt.savefig(frame_path)
    plt.close()


if __name__ == "__main__":
    gridPoints = (64, 64, 64, 64)
    gridSpacings = (0.5, 0.5, 0.5, 0.5)
    grid = gpe.Grid(gridPoints, gridSpacings)

    params = {
        "c0": 10,
        "c2": -0.5,
        "n0": 1,
        "q": 0,  # Quadratic Zeeman
        "p": 0,  # Linear Zeeman
        "trap": 0,
        "qSpace": 0,  # Spatially dependent q (leave 0 when using q)
        "dt": (1) * 1e-2,  # Use a complex dt, e.g. -1j * 1e-2, for imaginary time
        "nt": 30_000,
        "t": 0,
        "frameRate": 1000,
    }

    psi = gpe.SpinOneWavefunction(grid)

    psi.set_wavefunction(np.sqrt(params["n0"]), 0, 0)

    psi.add_noise("all", 0.0, 1e-4)

    psi.fft()

    results = getData(psi, params, "ground4D.hdf5", "data")

    frames_dir = "frames"

    os.makedirs(frames_dir, exist_ok=True)

    for frame in range(len(results["times"])):
        takeFrame(frames_dir, params, frame, results, grid)

    ani.movieFromFrames("GroundState.mp4", frames_dir)
