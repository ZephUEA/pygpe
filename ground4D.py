import os
import time

import matplotlib.pyplot as plt
import numpy as np

import animation as ani
import pygpe.spinone as gpe
from pygpe.shared.utils import handle_array
from pygpe.spinone.relaxation import Spinor, SpinorBECGroundState4D


def centreSlice(component) -> np.ndarray:
    """Returns the 2D (x, y) slice of a 4D array through the centre of z and w."""
    nz, nw = component.shape[2], component.shape[3]
    return handle_array(component[:, :, nz // 2, nw // 2])


def numberAndMag(spinor: Spinor, grid: gpe.Grid) -> tuple[float, float]:
    """Atom number and z-magnetisation of a spinor."""
    return grid.grid_spacing_product * spinor.number(), grid.grid_spacing_product * spinor.mag()


def saveSpinor(spinor: Spinor, psi: gpe.SpinOneWavefunction, data: gpe.DataManager) -> None:
    """Saves a relaxation spinor through the DataManager, so the file layout
    matches the rest of pygpe. save_wavefunction rebuilds real space from the
    Fourier components, so we fft first."""
    psi.plus_component, psi.zero_component, psi.minus_component = spinor[1], spinor[0], spinor[-1]
    psi.fft()
    data.save_wavefunction(psi)


def getData(psi: gpe.SpinOneWavefunction, params: dict, fileName: str, dataPath: str,
            tolerance: float = 1e-12) -> dict:
    """Relaxes the wavefunction towards the ground state at fixed atom number and
    magnetisation. Saves the full 4D wavefunction to HDF5 every `frameRate` steps
    and returns 2D centre slices of each component for plotting.
    """
    os.makedirs(dataPath, exist_ok=True)
    data = gpe.DataManager(fileName, dataPath, psi, params)

    initial = Spinor(handle_array(psi.plus_component), handle_array(psi.zero_component),
                     handle_array(psi.minus_component))
    system = SpinorBECGroundState4D(psi.grid, params, initial, tolerance=tolerance)

    initialN, initialM = numberAndMag(initial, psi.grid)
    percentages = max(params["nt"] // 100, 1)
    results = {"times": [], "plus": [], "zero": [], "minus": []}

    for i in range(params["nt"] + 1):
        current = system.waveFunctions[-1]

        if i % params["frameRate"] == 0 or i == params["nt"]:  # Save wavefunction data and a slice to plot
            saveSpinor(current, psi, data)
            results["times"].append(params["t"])
            results["plus"].append(centreSlice(current[1]))
            results["zero"].append(centreSlice(current[0]))
            results["minus"].append(centreSlice(current[-1]))

        if i % percentages == 0:
            N, M = numberAndMag(current, psi.grid)
            print(f"{100 * i // params['nt']}%  N = {N:.6f}  M = {M:.6f}")

        if i == params["nt"]:
            break

        # Relax wavefunction
        system.fullStep()

        params["t"] += params["dt"]  # Increment time count

    finalN, finalM = numberAndMag(system.waveFunctions[-1], psi.grid)
    print(f"|dN| = {abs(finalN - initialN)}  |dM| = {abs(finalM - initialM)}")

    system.trialWavefunctions = [system.waveFunctions[-1]]
    results["mu"], results["lambda"] = system.computeChemicalPotentials()
    results["final"] = system.waveFunctions[-1]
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
    fig.suptitle(f"Spin-1 relaxation, (x, y) slice at z = w = 0: {state}, t = {results['times'][frame]:.2f}")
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
        "trap": 0,
        "dt": (1) * 1e-2,  # Relaxation (imaginary) time step, keep it real
        "nt": 30_000,
        "t": 0,
        "frameRate": 1000,
    }

    psi = gpe.SpinOneWavefunction(grid)

    psi.set_wavefunction(np.sqrt(params["n0"]), 0, 0)

    psi.add_noise("all", 0.0, 1e-4)

    start_time = time.time()

    results = getData(psi, params, "ground4D.hdf5", "data")
    print(f"mu = {results['mu']}, lambda = {results['lambda']}")
    print(f"Relaxation of {params['nt']} steps took {time.time() - start_time:.1f}s")

    frames_dir = "frames"

    os.makedirs(frames_dir, exist_ok=True)

    for frame in range(len(results["times"])):
        takeFrame(frames_dir, params, frame, results, grid)

    ani.movieFromFrames("GroundState.mp4", frames_dir)
