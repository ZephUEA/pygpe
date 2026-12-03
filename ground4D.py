import pygpe.spinone as gpe
import os
import time
import h5py
import animation as ani
import matplotlib.pyplot as plt
import numpy as np
import pygpe.shared.vortices as vort
import correlation as corr
from scipy.optimize import curve_fit
from scipy.signal import detrend, welch
from scipy.fft import rfft, rfftfreq
from scipy import ndimage
from skimage import measure

def getData( psi:gpe.SpinOneWavefunction, params:dict, fileName:str, dataPath:str ) -> None:
    data = gpe.DataManager(fileName, dataPath, psi, params)
    percentages = int(params['nt']/100)
    for i in range(params["nt"]):

        if i % params["frameRate"] == 0:  # Save wavefunction data and create a frame
            data.save_wavefunction(psi)
        
        if i % percentages ==0:
            print(f'{i//percentages}% ')

        # Evolve wavefunction
        gpe.step_wavefunction(psi, params)

        params["t"] += params["dt"]  # Increment time count


def takeFrame(frames_dir, params, frame, results):
    fig,axs = plt.subplots(2,4, figsize=(36,24))
    frame_path = f"{frames_dir}/frame_{frame:04d}.png"
    xs = np.arange( -gridPoints[0]//2, gridPoints[0]//2 ) * gridSpacings[0] 
    ys = np.arange( -gridPoints[1]//2, gridPoints[1]//2 ) * gridSpacings[1] 
    
    xMesh, yMesh = np.meshgrid( xs, ys, indexing='ij' )

    up_A = axs[0][0].pcolormesh(
            ( xMesh ),
            ( yMesh ),
            ( abs( results['aUp'][frame] ) ** 2 ), 
            vmin=0, vmax=1 )
    fig.colorbar( up_A )
    axs[0][0].set_title(r'$|A_\uparrow|^2$')
    down_A = axs[0][2].pcolormesh(
            ( xMesh ),
            ( yMesh ),
            ( abs( results['aDown'][frame] ) ** 2 ), 
            vmin=0, vmax=1 )
    fig.colorbar( down_A )
    axs[0][2].set_title(r'$|A_\downarrow|^2$')
    up_B = axs[1][0].pcolormesh(
            ( xMesh ),
            ( yMesh ),
            ( abs( results['bUp'][frame] ) ** 2 ), 
            vmin=0, vmax=1 )
    fig.colorbar( up_B )
    axs[1][0].set_title(r'$|B_\uparrow|^2$')
    down_B = axs[1][2].pcolormesh(
            ( xMesh ),
            ( yMesh ),
            ( abs( results['bDown'][frame] ) ** 2 ), 
            vmin=0, vmax=1 )
    fig.colorbar( down_B )
    axs[1][2].set_title(r'$|B_\downarrow|^2$')
    up_A_ang = axs[0][1].pcolormesh(
            ( xMesh ),
            ( yMesh ),
            ( np.angle( results['aUp'][frame] ) ), 
            vmin=-np.pi, vmax=np.pi )
    fig.colorbar( up_A_ang )
    axs[0][1].set_title(r'$\arg(A_\uparrow)$')
    down_A_ang = axs[0][3].pcolormesh(
            ( xMesh ),
            ( yMesh ),
            ( np.angle( results['aDown'][frame] ) ), 
            vmin=-np.pi, vmax=np.pi )
    fig.colorbar( down_A_ang )
    axs[0][3].set_title(r'$\arg(A_\downarrow)$')
    up_B_ang = axs[1][1].pcolormesh(
            ( xMesh ),
            ( yMesh ),
            ( np.angle( results['bUp'][frame] ) ), 
            vmin=-np.pi, vmax=np.pi )
    fig.colorbar( up_B_ang )
    axs[1][1].set_title(r'$\arg(B_\uparrow)$')
    down_B_ang = axs[1][3].pcolormesh(
            ( xMesh ),
            ( yMesh ),
            ( np.angle( results['bDown'][frame] ) ), 
            vmin=-np.pi, vmax=np.pi )
    fig.colorbar( down_B_ang )
    axs[1][3].set_title(r'$\arg(B_\downarrow)$')
    
    fig.suptitle(f'Components of ground states: {'Ferromagnetic' if params['c2'] < 0 else 'Polar'}')
    plt.savefig(frame_path)
    plt.close()

if __name__ == '__main__':
    gridPoints = (64,64,64,64)
    gridSpacings = (0.5,0.5,0.5,0.5)
    grid = gpe.Grid(gridPoints, gridSpacings)

    params = {
        'c0' : 10,
        'c2' : -0.5,
        'n0' : 1, 
        'dt' : (1) * 1e-2, 
        'nt' : 30_000,
        't' : 0,
        'frameRate' : 1000 }
    
    psi = gpe.SpinOneWavefunction( grid )
    
    psi.set_wavefunction(1,0,0)
    
    
    psi.add_noise(0.0, 1e-4)

    psi.fft()
    psi.diagonalise()

    results = getData( psi, params )
    

    frames_dir = 'frames'

    os.makedirs(frames_dir, exist_ok=True)

    for frame in range( len( results['times'] ) ):
        takeFrame( frames_dir, params, frame, results )


    # plt.legend([r'$\Re(A_\uparrow)$',r'$\Im(A_\uparrow)$', r'$\Re(A_\downarrow)$',r'$\Im(A_\downarrow)$', r'$\Re(B_\uparrow)$',r'$\Im(B_\uparrow)$', r'$\Re(B_\downarrow)$',r'$\Im(B_\downarrow)$'])
    # plt.xlabel('Imaginary Time')
    # plt.ylabel('Component')
    # plt.show()

    ani.movieFromFrames('GroundState.mp4', frames_dir  )