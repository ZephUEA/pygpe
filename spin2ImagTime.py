import pygpe.spintwo as gpe
from pygpe.spintwo.relaxation import Spinor, SpinorBECGroundState3D, SpinorBECGroundState2D
# from pygpe.spintwo.relaxationPrime import SpinorBECGroundState2D
import os
import time
import h5py
import animation as ani
import matplotlib.pyplot as plt
import numpy as np
import random
import polytope as pc
from pygpe.shared.polyhedron import PolyhedronProjector
import pygpe.shared.vortices as vort
from scipy.special import j0, j1, k0, k1
from scipy.optimize import brentq


# np.seterr(all='raise')


def sgn( x ):
    if x < 0:
        return -1
    if x > 0:
        return 1
    return 0


pauliX = np.array([[0,1,0,0,0],[1,0,np.sqrt(3/2),0,0],[0,np.sqrt(3/2),0,np.sqrt(3/2),0],[0,0,np.sqrt(3/2),0,1],[0,0,0,1,0]], dtype='complex128')
pauliY = 1j * np.array([[0,-1,0,0,0],[1,0,-np.sqrt(3/2),0,0],[0,np.sqrt(3/2),0,-np.sqrt(3/2),0],[0,0,np.sqrt(3/2),0,-1],[0,0,0,1,0]], dtype='complex128')
pauliZ = np.array([[2,0,0,0,0],[0,1,0,0,0],[0,0,0,0,0],[0,0,0,-1,0],[0,0,0,0,-2]], dtype='complex128')
paulis = [pauliX,pauliY,pauliZ]


def getData( psi:gpe.SpinTwoWavefunction, params:dict, fileName:str, dataPath:str ) -> None:
    data = gpe.DataManager(fileName, dataPath, psi, params)
    percentages = int(params['nt']/100)
    try:
        for i in range(params["nt"]):
            # if i == 580:
            #     print(i)
            if i % params["frameRate"] == 0 :  # Save wavefunction data and create a frame
                data.save_wavefunction(psi)
            
            if i % percentages ==0 :
                print(f'{i//percentages}% ')
                print( f'Mag = {np.sum(2*(abs(psi.plus2_component)**2 - abs(psi.minus2_component)**2) + abs(psi.plus1_component)**2 - abs(psi.minus1_component)**2)}')
            

            # Evolve wavefunction
            gpe.step_wavefunction(psi, params)

            params["t"] += params["dt"]  # Increment time count
    except FloatingPointError:
        print(f't={params['t']}, i={i}')

def getRelaxation(grid:gpe.Grid, params:dict, psi, fileName, dataPath  ):
    filePath = dataPath + f'/{fileName}'
    createSaveFile( psi, params, filePath )
    system = SpinorBECGroundState2D( grid, params, psi )
    percentages = int(params['nt']/100)
    initials = (sum( [np.sum( abs(system.waveFunction[i])**2) for i in [-2,-1,0,1,2]] ) ,
                sum( [np.sum( i * abs(system.waveFunction[i])**2) for i in [-2,-1,0,1,2]] )   )
    
    for i in range(params["nt"]):
        if i % percentages == 0 :
            print(f'{i//percentages}% ')
            print( f'N = {sum( [np.sum( abs(system.waveFunction[i])**2) for i in [-2,-1,0,1,2]] ) }')
            print( f'MagZ = {sum( [np.sum( i * abs(system.waveFunction[i])**2) for i in [-2,-1,0,1,2]] ) }')
        
        if i % params["frameRate"] == 0 and i != 0:  # Save wavefunction data and create a frame
            saveWavefunction(system.waveFunction, filePath)

        # Evolve wavefunction
        system.fullStep()

        params["t"] += params["dt"]  # Increment time count

    finals = (sum( [np.sum( abs(system.waveFunction[i])**2) for i in [-2,-1,0,1,2]] ) ,
                sum( [np.sum( i * abs(system.waveFunction[i])**2) for i in [-2,-1,0,1,2]] )   )
    print( rf'$|\Delta N|= {abs(initials[0]-finals[0])} |\Delta M|={abs(initials[1]-finals[1] )}$' )

def getRelaxation3D(grid:gpe.Grid, params:dict, psi, fileName, dataPath  ):
    filePath = dataPath + f'/{fileName}'
    createSaveFile( psi, params, filePath )
    system = SpinorBECGroundState3D( grid, params, psi )
    percentages = int(params['nt']/100)
    initials = (sum( [np.sum( abs(system.waveFunction[i])**2) for i in [-2,-1,0,1,2]] ) ,
                sum( [np.sum( i * abs(system.waveFunction[i])**2) for i in [-2,-1,0,1,2]] )   )
    
    for i in range(params["nt"]):
        if i % percentages == 0 :
            print(f'{i//percentages}% ')
            print( f'N = {sum( [np.sum( abs(system.waveFunction[i])**2) for i in [-2,-1,0,1,2]] ) }')
            print( f'MagZ = {sum( [np.sum( i * abs(system.waveFunction[i])**2) for i in [-2,-1,0,1,2]] ) }')
        
        if i % params["frameRate"] == 0 and i != 0:  # Save wavefunction data and create a frame
            saveWavefunction(system.waveFunction, filePath)

        # Evolve wavefunction
        system.fullStep()

        params["t"] += params["dt"]  # Increment time count

    finals = (sum( [np.sum( abs(system.waveFunction[i])**2) for i in [-2,-1,0,1,2]] ) ,
                sum( [np.sum( i * abs(system.waveFunction[i])**2) for i in [-2,-1,0,1,2]] )   )
    print( rf'$|\Delta N|= {abs(initials[0]-finals[0])} |\Delta M|={abs(initials[1]-finals[1] )}$' )


def createSaveFile(spinor, scalars, filePath):
    with h5py.File(filePath, 'w') as file:
        params_group = file.create_group("parameters")
        wavefunction_group = file.create_group("wavefunction")

        for key in scalars:
            params_group.create_dataset(key, data=scalars[key])

        # Store initial arrays with shape (1, Nx, Ny)
        # maxshape=(None, Nx, Ny) allows unlimited growth along axis 0
        for name, component in [
            ('psi_plus2',  spinor[2]),
            ('psi_plus1',  spinor[1]),
            ('psi_zero',   spinor[0]),
            ('psi_minus1', spinor[-1]),
            ('psi_minus2', spinor[-2]), 
        ]:
            data = component[np.newaxis, ...]  # shape: (1, Nx, Ny)
            wavefunction_group.create_dataset(
                name,
                data=data,
                dtype="complex128",
                maxshape=(None, *component.shape),  # None = unlimited on axis 0
                chunks=(1, *component.shape),        # one chunk per timeframe
            )

def saveWavefunction(spinor, filePath):
    with h5py.File(filePath, 'a') as file:
        wf = file["wavefunction"]

        components = {
            'psi_plus2':  spinor[2],
            'psi_plus1':  spinor[1],
            'psi_zero':   spinor[0],
            'psi_minus1': spinor[-1],
            'psi_minus2': spinor[-2],
        }

        for name, component in components.items():
            ds = wf[name]
            current_len = ds.shape[0]       # current number of saved frames
            ds.resize(current_len + 1, axis=0)  # grow by 1 along time axis
            ds[current_len] = component     # write new 2D array into new slot

def hdf5ReadScalars( hdf5Obj, prepend:str='', makeUnique:bool=False ) -> dict:
    resultsDict = {}
    for name, data in hdf5Obj.items():
        if isinstance( data, h5py.Group ):
            resultsDict.update( hdf5ReadScalars( data, name, makeUnique ) )
        else:
            if data.shape == ():
                dictName = name
                if makeUnique and prepend != '':
                    dictName = prepend + '_' + name
                resultsDict.update( { dictName : data[()] } )
    return resultsDict

def createFilmFromFile(filePath, filmName, frames_dir, filmType='MAG' ):
    file = h5py.File( filePath, 'r')
    psi = file['wavefunction']
    scalars = hdf5ReadScalars( file )

    psiP2 = psi['psi_plus2'][()]
    psiP1 = psi['psi_plus1'][()]
    psi0 = psi['psi_zero'][()]
    psiM1 = psi['psi_minus1'][()]
    psiM2 = psi['psi_minus2'][()]

    xs = np.arange( -scalars['nx']//2, scalars['nx']//2 ) * scalars['dx']   
    ys = np.arange( -scalars['ny']//2, scalars['ny']//2 ) * scalars['dy']   
    xMesh, yMesh = np.meshgrid( xs, ys, indexing='ij' )

    os.makedirs(frames_dir, exist_ok=True)
    for frame in range( psi0.shape[0] ):
        frame_path = f"{frames_dir}/frame_{frame:04d}.png"
        
        match filmType:
            case 'MAG':
                fig, ax = plt.subplots( figsize=(6,6))
                mag = ax.pcolormesh(
                (xMesh),
                (yMesh),
                ( 2*(abs(psiP2[frame,:,:])**2-abs(psiM2[frame,:,:])**2) + abs(psiP1[frame,:,:])**2 - abs(psiM1[frame,:,:])**2 ),
                vmin=-2, vmax=2 )
                ax.set_aspect('equal')
                fig.colorbar( mag )
            case 'A00':
                fig, ax = plt.subplots( figsize=(6,6))
                singlet = ax.pcolormesh(
                (xMesh),
                (yMesh),
                abs( 2*psiP2[frame,:,:]*psiM2[frame,:,:] - 2*psiP1[frame,:,:]*psiM1[frame,:,:] + psi0[frame,:,:]**2 )**2 / 5,
                vmin=0, vmax=0.2 )
                ax.set_aspect('equal')
                fig.colorbar( singlet )
            case 'A30':
                fig, ax = plt.subplots( figsize=(6,6))
                triplet = ax.pcolormesh(
                (xMesh),
                (yMesh),
                abs(3 * np.sqrt(3/2)* (psiP1[frame,:,:]**2 * psiM2[frame,:,:] + psiP2[frame,:,:] * psiM1[frame,:,:]**2 ) + psi0[frame,:,:]
                * (psi0[frame,:,:]**2 - 3 * psiP1[frame,:,:] * psiM1[frame,:,:] - 6 * psiP2[frame,:,:] * psiM2[frame,:,:] ))**2,
                vmin=0, vmax=2 )
                ax.set_aspect('equal')
                fig.colorbar( triplet )
            case 'ABSMAG':
                fig, ax = plt.subplots( figsize=(6,6))
                magZ = 2*(abs(psiP2[frame,:,:])**2-abs(psiM2[frame,:,:])**2) + abs(psiP1[frame,:,:])**2 - abs(psiM1[frame,:,:])**2
                magPlus = (2 * (np.conj(psiP2)*psiP1 + np.conj(psiM1)*psiM2) + np.sqrt(6)*(np.conj(psiP1)*psi0 + np.conj(psi0)*psiM1))[frame,:,:]
                mag = ax.pcolormesh(
                (xMesh),
                (yMesh),
                np.sqrt( abs(magZ)**2 + abs( magPlus * np.conj(magPlus) )),
                vmin=0, vmax=2 )
                ax.set_aspect('equal')
                fig.colorbar( mag )
            case 'ALL':
                fig, axs = plt.subplots(ncols=2, nrows=2, figsize=(12,12))
                mag = axs[0][0].pcolormesh(
                (xMesh),
                (yMesh),
                ( 2*(abs(psiP2[frame,:,:])**2-abs(psiM2[frame,:,:])**2) + abs(psiP1[frame,:,:])**2 - abs(psiM1[frame,:,:])**2 ),
                vmin=-2, vmax=2 )
                axs[0][0].set_aspect('equal')
                axs[0][0].set_title(r'$M_z$')
                fig.colorbar( mag )

                singlet = axs[1][0].pcolormesh(
                (xMesh),
                (yMesh),
                abs( 2*psiP2[frame,:,:]*psiM2[frame,:,:] - 2*psiP1[frame,:,:]*psiM1[frame,:,:] + psi0[frame,:,:]**2 )**2 / 5,
                vmin=0, vmax=0.2 )
                axs[1][0].set_aspect('equal')
                axs[1][0].set_title(r'$|A_{00}|^2$')
                fig.colorbar( singlet )


                triplet = axs[1][1].pcolormesh(
                (xMesh),
                (yMesh),
                abs(3 * np.sqrt(3/2)* (psiP1[frame,:,:]**2 * psiM2[frame,:,:] + psiP2[frame,:,:] * psiM1[frame,:,:]**2 ) + psi0[frame,:,:]
                * (psi0[frame,:,:]**2 - 3 * psiP1[frame,:,:] * psiM1[frame,:,:] - 6 * psiP2[frame,:,:] * psiM2[frame,:,:] ))**2,
                vmin=0, vmax=2 )
                axs[1][1].set_aspect('equal')
                axs[1][1].set_title(r'$|A_{30}|^2$')
                fig.colorbar( triplet )

                magZ = 2*(abs(psiP2[frame,:,:])**2-abs(psiM2[frame,:,:])**2) + abs(psiP1[frame,:,:])**2 - abs(psiM1[frame,:,:])**2
                magPlus = (2 * (np.conj(psiP2)*psiP1 + np.conj(psiM1)*psiM2) + np.sqrt(6)*(np.conj(psiP1)*psi0 + np.conj(psi0)*psiM1))[frame,:,:]
                magtot = axs[0][1].pcolormesh(
                (xMesh),
                (yMesh),
                np.sqrt( abs(magZ)**2 + abs( magPlus * np.conj(magPlus) )),
                vmin=0, vmax=2 )
                axs[0][1].set_aspect('equal')
                axs[0][1].set_title(r'$|M|$')
                fig.colorbar( magtot )
            case 'ALL_COMP':
                fig, axs = plt.subplots(ncols=5, nrows=1, figsize=(30,6))
                plus2 = axs[0].pcolormesh(
                (xMesh),
                (yMesh),
                ( abs(psiP2[frame,:,:])**2 ),
                vmin=0, vmax=1 )
                axs[0].set_aspect('equal')
                fig.colorbar( plus2 )
                plus1 = axs[1].pcolormesh(
                (xMesh),
                (yMesh),
                ( abs(psiP1[frame,:,:])**2 ),
                vmin=0, vmax=1 )
                axs[1].set_aspect('equal')
                fig.colorbar( plus1 )
                zero = axs[2].pcolormesh(
                (xMesh),
                (yMesh),
                ( abs(psi0[frame,:,:])**2 ),
                vmin=0, vmax=1 )
                axs[2].set_aspect('equal')
                fig.colorbar( zero )
                minus1 = axs[3].pcolormesh(
                (xMesh),
                (yMesh),
                ( abs(psiM1[frame,:,:])**2 ),
                vmin=0, vmax=1 )
                axs[3].set_aspect('equal')
                fig.colorbar( minus1 )
                minus2 = axs[4].pcolormesh(
                (xMesh),
                (yMesh),
                ( abs(psiM2[frame,:,:])**2 ),
                vmin=0, vmax=1 )
                axs[4].set_aspect('equal')
                fig.colorbar( minus2 )


        plt.savefig(frame_path)

        plt.close()
    
    ani.movieFromFrames( filmName, frames_dir )

def createFilmFromFile3D(filePath, filmName, frames_dir, filmType='MAG', cut=None ):
    file = h5py.File( filePath, 'r')
    psi = file['wavefunction']
    scalars = hdf5ReadScalars( file )

    psiP2 = psi['psi_plus2'][()]
    psiP1 = psi['psi_plus1'][()]
    psi0 = psi['psi_zero'][()]
    psiM1 = psi['psi_minus1'][()]
    psiM2 = psi['psi_minus2'][()]

    if not cut:
        cut = psiP2.shape[-1]//2

    xs = np.arange( -scalars['nx']//2, scalars['nx']//2 ) * scalars['dx']   
    ys = np.arange( -scalars['ny']//2, scalars['ny']//2 ) * scalars['dy']   
    xMesh, yMesh = np.meshgrid( xs, ys, indexing='ij' )

    os.makedirs(frames_dir, exist_ok=True)
    for frame in range( psi0.shape[0] ):
        frame_path = f"{frames_dir}/frame_{frame:04d}.png"
        
        match filmType:
            case 'MAG':
                fig, ax = plt.subplots( figsize=(6,6))
                mag = ax.pcolormesh(
                (xMesh),
                (yMesh),
                ( 2*(abs(psiP2[frame,:,:,cut])**2-abs(psiM2[frame,:,:,cut])**2) + abs(psiP1[frame,:,:,cut])**2 - abs(psiM1[frame,:,:,cut])**2 ),
                vmin=-2, vmax=2 )
                ax.set_aspect('equal')
                fig.colorbar( mag )
            case 'A00':
                fig, ax = plt.subplots( figsize=(6,6))
                singlet = ax.pcolormesh(
                (xMesh),
                (yMesh),
                abs( 2*psiP2[frame,:,:,cut]*psiM2[frame,:,:,cut] - 2*psiP1[frame,:,:,cut]*psiM1[frame,:,:,cut] + psi0[frame,:,:,cut]**2 )**2 / 5,
                vmin=0, vmax=0.2 )
                ax.set_aspect('equal')
                fig.colorbar( singlet )
            case 'A30':
                fig, ax = plt.subplots( figsize=(6,6))
                triplet = ax.pcolormesh(
                (xMesh),
                (yMesh),
                abs(3 * np.sqrt(3/2)* (psiP1[frame,:,:,cut]**2 * psiM2[frame,:,:,cut] + psiP2[frame,:,:,cut] * psiM1[frame,:,:,cut]**2 ) + psi0[frame,:,:,cut]
                * (psi0[frame,:,:,cut]**2 - 3 * psiP1[frame,:,:,cut] * psiM1[frame,:,:,cut] - 6 * psiP2[frame,:,:,cut] * psiM2[frame,:,:,cut] ))**2,
                vmin=0, vmax=2 )
                ax.set_aspect('equal')
                fig.colorbar( triplet )
            case 'ABSMAG':
                fig, ax = plt.subplots( figsize=(6,6))
                magZ = 2*(abs(psiP2[frame,:,:,cut])**2-abs(psiM2[frame,:,:,cut])**2) + abs(psiP1[frame,:,:,cut])**2 - abs(psiM1[frame,:,:,cut])**2
                magPlus = (2 * (np.conj(psiP2)*psiP1 + np.conj(psiM1)*psiM2) + np.sqrt(6)*(np.conj(psiP1)*psi0 + np.conj(psi0)*psiM1))[frame,:,:,cut]
                mag = ax.pcolormesh(
                (xMesh),
                (yMesh),
                np.sqrt( abs(magZ)**2 + abs( magPlus * np.conj(magPlus) )),
                vmin=0, vmax=2 )
                ax.set_aspect('equal')
                fig.colorbar( mag )
            case 'ALL':
                fig, axs = plt.subplots(ncols=2, nrows=2, figsize=(12,12))
                mag = axs[0][0].pcolormesh(
                (xMesh),
                (yMesh),
                ( 2*(abs(psiP2[frame,:,:,cut])**2-abs(psiM2[frame,:,:,cut])**2) + abs(psiP1[frame,:,:,cut])**2 - abs(psiM1[frame,:,:,cut])**2 ),
                vmin=-2, vmax=2 )
                axs[0][0].set_aspect('equal')
                axs[0][0].set_title(r'$M_z$')
                fig.colorbar( mag )

                singlet = axs[1][0].pcolormesh(
                (xMesh),
                (yMesh),
                abs( 2*psiP2[frame,:,:,cut]*psiM2[frame,:,:,cut] - 2*psiP1[frame,:,:,cut]*psiM1[frame,:,:,cut] + psi0[frame,:,:,cut]**2 )**2 / 5,
                vmin=0, vmax=0.2 )
                axs[1][0].set_aspect('equal')
                axs[1][0].set_title(r'$|A_{00}|^2$')
                fig.colorbar( singlet )


                triplet = axs[1][1].pcolormesh(
                (xMesh),
                (yMesh),
                abs(3 * np.sqrt(3/2)* (psiP1[frame,:,:,cut]**2 * psiM2[frame,:,:,cut] + psiP2[frame,:,:,cut] * psiM1[frame,:,:,cut]**2 ) + psi0[frame,:,:,cut]
                * (psi0[frame,:,:,cut]**2 - 3 * psiP1[frame,:,:,cut] * psiM1[frame,:,:,cut] - 6 * psiP2[frame,:,:,cut] * psiM2[frame,:,:,cut] ))**2,
                vmin=0, vmax=2 )
                axs[1][1].set_aspect('equal')
                axs[1][1].set_title(r'$|A_{30}|^2$')
                fig.colorbar( triplet )

                magZ = 2*(abs(psiP2[frame,:,:,cut])**2-abs(psiM2[frame,:,:,cut])**2) + abs(psiP1[frame,:,:,cut])**2 - abs(psiM1[frame,:,:,cut])**2
                magPlus = (2 * (np.conj(psiP2)*psiP1 + np.conj(psiM1)*psiM2) + np.sqrt(6)*(np.conj(psiP1)*psi0 + np.conj(psi0)*psiM1))[frame,:,:,cut]
                magtot = axs[0][1].pcolormesh(
                (xMesh),
                (yMesh),
                np.sqrt( abs(magZ)**2 + abs( magPlus * np.conj(magPlus) )),
                vmin=0, vmax=2 )
                axs[0][1].set_aspect('equal')
                axs[0][1].set_title(r'$|M|$')
                fig.colorbar( magtot )
            case 'ALL_COMP':
                fig, axs = plt.subplots(ncols=5, nrows=1, figsize=(30,6))
                plus2 = axs[0].pcolormesh(
                (xMesh),
                (yMesh),
                ( abs(psiP2[frame,:,:,cut])**2 ),
                vmin=0, vmax=1 )
                axs[0].set_aspect('equal')
                fig.colorbar( plus2 )
                plus1 = axs[1].pcolormesh(
                (xMesh),
                (yMesh),
                ( abs(psiP1[frame,:,:,cut])**2 ),
                vmin=0, vmax=1 )
                axs[1].set_aspect('equal')
                fig.colorbar( plus1 )
                zero = axs[2].pcolormesh(
                (xMesh),
                (yMesh),
                ( abs(psi0[frame,:,:,cut])**2 ),
                vmin=0, vmax=1 )
                axs[2].set_aspect('equal')
                fig.colorbar( zero )
                minus1 = axs[3].pcolormesh(
                (xMesh),
                (yMesh),
                ( abs(psiM1[frame,:,:,cut])**2 ),
                vmin=0, vmax=1 )
                axs[3].set_aspect('equal')
                fig.colorbar( minus1 )
                minus2 = axs[4].pcolormesh(
                (xMesh),
                (yMesh),
                ( abs(psiM2[frame,:,:,cut])**2 ),
                vmin=0, vmax=1 )
                axs[4].set_aspect('equal')
                fig.colorbar( minus2 )


        plt.savefig(frame_path)

        plt.close()
    
    ani.movieFromFrames( filmName, frames_dir )


def circularInfinitePotential( grid, radius, magnitude ):
    x = grid.x_mesh
    y = grid.y_mesh
    r = np.sqrt(abs(x)**2 + abs(y)**2)

    trap = np.zeros(r.shape)
    trap[abs(r)>radius] = magnitude
    return trap

def harmonicPotential( grid, trapLength ):
    r = np.sqrt( abs(grid.x_mesh)**2 + abs(grid.y_mesh)**2 )
    harmonic = r**2 /(2*trapLength**2)
    harmonic[harmonic>100] = 100
    return harmonic

def sphericalInfinitePotential( grid, radius, magnitude ):
    x = grid.x_mesh
    y = grid.y_mesh
    z = grid.z_mesh
    r = np.sqrt( abs(x)**2 + abs(y)**2 + abs(z)**2 )
    trap = np.zeros( r.shape )
    trap[abs(r)>radius] = magnitude
    return trap

def totalEnergyPlot( psi, scalars, trap ):
    energies = []
    dxdy = scalars['dx'] * scalars['dy']
    for frame in range( scalars['nt'] // scalars['frameRate'] ):
        psiPlus2 = psi['psi_plus2'][frame,:,:]
        psiPlus1 = psi['psi_plus1'][frame,:,:]
        psiZero = psi['psi_zero'][frame,:,:]
        psiMinus1 = psi['psi_minus1'][frame,:,:]
        psiMinus2 = psi['psi_minus2'][frame,:,:]

        gradPlus2X, gradPlus2Y = np.gradient( psiPlus2, scalars['dx'], scalars['dy'] )
        gradPlus1X, gradPlus1Y = np.gradient( psiPlus1, scalars['dx'], scalars['dy'] )
        gradZeroX, gradZeroY = np.gradient( psiZero, scalars['dx'], scalars['dy'] )
        gradMinus1X, gradMinus1Y = np.gradient( psiMinus1, scalars['dx'], scalars['dy'] )
        gradMinus2X, gradMinus2Y = np.gradient( psiMinus2, scalars['dx'], scalars['dy'] )

        gradEnergy = np.sum( np.conj( gradPlus2X ) * gradPlus2X + np.conj(gradPlus2Y) * gradPlus2Y + 
                             np.conj( gradPlus1X ) * gradPlus1X + np.conj(gradPlus1Y) * gradPlus1Y + 
                             np.conj( gradZeroX ) * gradZeroX + np.conj(gradZeroY) * gradZeroY + 
                             np.conj( gradMinus1X ) * gradMinus1X + np.conj(gradMinus1Y) * gradMinus1Y +
                             np.conj( gradMinus2X ) * gradMinus2X + np.conj(gradMinus2Y) * gradMinus2Y ) * dxdy
        
        density = ( abs(psiPlus2)**2 + abs(psiPlus1)**2 + abs(psiZero)**2 + abs(psiMinus1)**2 + abs(psiMinus2)**2 )
        trapEnergy = np.sum(trap * density) * dxdy
        densEnergy = np.sum( density ** 2 ) * dxdy

        magXEnergy = ( np.conj(psiPlus2)*psiPlus1 + np.conj(psiPlus1)*psiPlus2 + np.conj(psiMinus2)*psiMinus1 + np.conj(psiMinus1)*psiMinus2 +
                      np.sqrt(6) * (np.conj(psiZero)*(psiPlus1 + psiMinus1) + np.conj(psiPlus1 + psiMinus1)*psiZero) /2 )
        
        magYenergy = 1j * ( -np.conj(psiPlus2)*psiPlus1 + np.conj(psiPlus1)*psiPlus2 + np.conj(psiMinus2)*psiMinus1 - np.conj(psiMinus1)*psiMinus2 +
                      np.sqrt(6) * (np.conj(psiZero)*(psiPlus1 - psiMinus1) + np.conj(-psiPlus1 + psiMinus1)*psiZero) /2 )
        
        magZEnergy = 2*( abs(psiPlus2)**2 - abs(psiMinus2)**2 ) + abs(psiPlus1)**2 - abs(psiMinus1)**2

        magEnergy = np.sum( abs(magXEnergy) ** 2 + abs(magYenergy) ** 2 + abs(magZEnergy) ** 2 ) * dxdy

        singletEnergy = np.sum( abs( 2 * psiPlus2 * psiMinus2 -2*psiPlus1*psiMinus1 + psiZero**2)**2 )/5 * dxdy

        energies.append( trapEnergy + gradEnergy/2 + scalars['c0'] * densEnergy/2 + scalars['c2'] * magEnergy/2  + scalars['c4'] * singletEnergy/2 )

    ts = np.linspace( 0, scalars['dt']*scalars['nt'], scalars['nt']//scalars['frameRate'] )
    plt.plot( ts, np.array(energies).real )
    plt.show()


def totalEnergyPlot3D( psi, scalars, trap ):
    energies = []
    dxdydz = scalars['dx'] * scalars['dy'] * scalars['dz']
    for frame in range( scalars['nt'] // scalars['frameRate'] ):
        psiPlus2 = psi['psi_plus2'][frame,:,:,:]
        psiPlus1 = psi['psi_plus1'][frame,:,:,:]
        psiZero = psi['psi_zero'][frame,:,:,:]
        psiMinus1 = psi['psi_minus1'][frame,:,:,:]
        psiMinus2 = psi['psi_minus2'][frame,:,:,:]

        gradPlus2X, gradPlus2Y, gradPlus2Z = np.gradient( psiPlus2, scalars['dx'], scalars['dy'], scalars['dz'] )
        gradPlus1X, gradPlus1Y, gradPlus1Z = np.gradient( psiPlus1, scalars['dx'], scalars['dy'], scalars['dz'] )
        gradZeroX, gradZeroY, gradZeroZ = np.gradient( psiZero, scalars['dx'], scalars['dy'], scalars['dz'] )
        gradMinus1X, gradMinus1Y, gradMinus1Z = np.gradient( psiMinus1, scalars['dx'], scalars['dy'], scalars['dz'] )
        gradMinus2X, gradMinus2Y, gradMinus2Z = np.gradient( psiMinus2, scalars['dx'], scalars['dy'], scalars['dz'] )

        gradEnergy = np.sum( np.conj( gradPlus2X ) * gradPlus2X + np.conj(gradPlus2Y) * gradPlus2Y + np.conj(gradPlus2Z) * gradPlus2Z +
                             np.conj( gradPlus1X ) * gradPlus1X + np.conj(gradPlus1Y) * gradPlus1Y + np.conj(gradPlus1Z) * gradPlus1Z +
                             np.conj( gradZeroX ) * gradZeroX + np.conj(gradZeroY) * gradZeroY + np.conj(gradZeroZ) * gradZeroZ +
                             np.conj( gradMinus1X ) * gradMinus1X + np.conj(gradMinus1Y) * gradMinus1Y + np.conj(gradMinus1Z) * gradMinus1Z +
                             np.conj( gradMinus2X ) * gradMinus2X + np.conj(gradMinus2Y) * gradMinus2Y + np.conj(gradMinus2Z) * gradMinus2Z ) * dxdydz


        density = ( abs(psiPlus2)**2 + abs(psiPlus1)**2 + abs(psiZero)**2 + abs(psiMinus1)**2 + abs(psiMinus2)**2 )
        trapEnergy = np.sum(trap * density) * dxdydz
        densEnergy = np.sum( density ** 2 ) * dxdydz

        magXEnergy = ( np.conj(psiPlus2)*psiPlus1 + np.conj(psiPlus1)*psiPlus2 + np.conj(psiMinus2)*psiMinus1 + np.conj(psiMinus1)*psiMinus2 +
                      np.sqrt(3) * (np.conj(psiZero)*(psiPlus1 + psiMinus1) + np.conj(psiPlus1 + psiMinus1)*psiZero) /2 )
        
        magYenergy = 1j * ( -np.conj(psiPlus2)*psiPlus1 + np.conj(psiPlus1)*psiPlus2 + np.conj(psiMinus2)*psiMinus1 - np.conj(psiMinus1)*psiMinus2 +
                      np.sqrt(3) * (np.conj(psiZero)*(psiPlus1 - psiMinus1) + np.conj(-psiPlus1 + psiMinus1)*psiZero) /2 )
        
        magZEnergy = 2*( abs(psiPlus2)**2 - abs(psiMinus2)**2 ) + abs(psiPlus1)**2 - abs(psiMinus1)**2

        magEnergy = np.sum( abs(magXEnergy) ** 2 + abs(magYenergy) ** 2 + abs(magZEnergy) ** 2 ) * dxdydz

        singletEnergy = np.sum( abs( 2 * psiPlus2 * psiMinus2 -2*psiPlus1*psiMinus1 + psiZero**2) ** 2 )/5 * dxdydz

        energies.append( trapEnergy + gradEnergy/2 + scalars['c0']/2 * densEnergy + scalars['c2']/2 * magEnergy  + scalars['c4']/2 * singletEnergy )

    ts = np.linspace( 0, scalars['dt']*scalars['nt'], scalars['nt']//scalars['frameRate'] )
    plt.plot( ts, np.array(energies).real )
    plt.show()


def randomInitial( grid, mag ):
    psi = gpe.SpinTwoWavefunction(grid)
    phases = [ np.exp(1j* 2*np.pi*random.random()) for _ in range(5) ]
    hMatrix = np.array([[1,1,0],[-1,0,0],[1,-2,1],[0,0,-1],[0,1,1]])
    hVector = np.array([(2+mag)/4,0,0,0,(2-mag)/4])
    polyhedron = PolyhedronProjector( pc.Polytope( hMatrix, hVector ) )
    point = polyhedron.project( [random.random(), random.random(), random.random()] )
    initials = [
        np.sqrt(abs((2+mag)/4 - point[0]-point[1]))*phases[0],
        np.sqrt(2*point[0])*phases[1],
        np.sqrt(abs(2*point[1]-point[0]-point[2]))*phases[2],
        np.sqrt(2*point[2])*phases[3],
        np.sqrt(abs((2-mag)/4 - point[2]-point[1]) )*phases[4]
    ]
    psi.set_wavefunction(*initials)
    return psi


def skyrmion(grid, coord=(0,0), radius=5, offset:int=0, charge:int=1):
    r = np.sqrt( (grid.x_mesh-coord[0])**2 + (grid.y_mesh-coord[1])**2 )
    beta = np.pi * ( np.tanh( r/radius ))

    minus2Comp = np.cos(beta/2)**4
    minus1Comp =  2 * np.cos(beta/2)**3 * np.sin(beta/2)  
    zeroComp =  np.sqrt(6) * np.cos(beta/2)**2 * np.sin(beta/2)**2
    plus1Comp = 2 * np.cos(beta/2) * np.sin(beta/2)**3 
    plus2Comp = np.sin(beta/2)**4

    psi = gpe.SpinTwoWavefunction(grid)
    psi.set_wavefunction(plus2Comp,plus1Comp,zeroComp,minus1Comp,minus2Comp)
    phase = vort._calculate_vortex_contribution(grid, coord[0],coord[1],1)
    phaseTotal = charge * phase 
    psi.apply_phase( phaseTotal, ['minus1','zero','plus1','plus2'] )
    psi.apply_phase( phaseTotal, ['zero','plus1','plus2'] )
    psi.apply_phase( phaseTotal, ['plus1','plus2'] )
    psi.apply_phase( phaseTotal, ['plus2'] )
    psi.apply_phase( phaseTotal * offset, 'all' )

    return psi

def skyrmionInitial( grid, coord1, coord2, radius, winding=1, ratio=1 ):
    
    r1 = np.sqrt( (grid.x_mesh-coord1[0])**2 + (grid.y_mesh-coord1[1])**2 )
    r2 = np.sqrt( (grid.x_mesh-coord2[0])**2 + (grid.y_mesh-coord2[1])**2 )
    beta1 = np.pi * (np.tanh( r1/(radius*ratio) ))
    beta2 = np.pi * (np.tanh( r2/radius ))

    plus2Comp = np.cos(beta1/2)**4 +  np.cos(beta2/2)**4
    plus1Comp =  2 * np.cos(beta1/2)**3 * np.sin(beta1/2)  + 2 * np.cos(beta2/2)**3 * np.sin(beta2/2)  
    zeroComp =  np.sqrt(6) * np.cos(beta1/2)**2 * np.sin(beta1/2)**2 + np.sqrt(6) * np.cos(beta2/2)**2 * np.sin(beta2/2)**2
    minus1Comp = 2 * np.cos(beta1/2) * np.sin(beta1/2)**3  + 2 * np.cos(beta2/2) * np.sin(beta2/2)**3 
    minus2Comp = np.sin(beta1/2)**4 *  np.sin(beta2/2)**4 

    norm = np.sqrt( abs(plus2Comp)**2 + abs(plus1Comp)**2 + abs(zeroComp) **2 + abs(minus1Comp)**2 + abs(minus2Comp)**2 )

    plus2Comp /= norm
    plus1Comp /= norm
    zeroComp /= norm
    minus1Comp /= norm
    minus2Comp /= norm

    psi = gpe.SpinTwoWavefunction(grid)
    psi.set_wavefunction(plus2Comp,plus1Comp,zeroComp,minus1Comp,minus2Comp)
    phase1 = vort._calculate_vortex_contribution(grid, coord1[0],coord1[1],1)
    phase2 = vort._calculate_vortex_contribution(grid, coord2[0],coord2[1], sgn(winding) ) 
    phaseTotal = phase1 + phase2
    # phaseTotal = removePhaseDiscontinuity( phaseTotal )
    psi.apply_phase( phaseTotal, ['plus1','zero','minus1','minus2'] )
    psi.apply_phase( phaseTotal, ['zero','minus1','minus2'] )
    psi.apply_phase( phaseTotal, ['minus1','minus2'] )
    psi.apply_phase( phaseTotal, ['minus2'] )
    return psi


def skyrmion3D( grid, coord=(0,0), radius=5, charge:int=1 ):
    r = np.sqrt( (grid.x_mesh-coord[0])**2 + (grid.y_mesh-coord[1])**2 )
    beta = np.pi * ( np.tanh( r/radius ))

    plus2Comp = np.cos(beta/2)**4
    plus1Comp =  2 * np.cos(beta/2)**3 * np.sin(beta/2)  
    zeroComp =  np.sqrt(6) * np.cos(beta/2)**2 * np.sin(beta/2)**2
    minus1Comp = 2 * np.cos(beta/2) * np.sin(beta/2)**3 
    minus2Comp = np.sin(beta/2)**4

    psi = gpe.SpinTwoWavefunction(grid)
    psi.set_wavefunction(plus2Comp,plus1Comp,zeroComp,minus1Comp,minus2Comp)
    phase = vort._calculate_vortex_contribution(grid, coord[0],coord[1],1)
    phaseTotal = charge * phase 
    psi.apply_phase( phaseTotal, ['plus1','zero','minus1','minus2'] )
    psi.apply_phase( phaseTotal, ['zero','minus1','minus2'] )
    psi.apply_phase( phaseTotal, ['minus1','minus2'] )
    psi.apply_phase( phaseTotal, ['minus2'] )

    return psi

def hopfion( grid, radius, chargeSky=1, chargeZ=1 ):
    #TODO check this actually is a hopfion
    r = np.sqrt( (grid.x_mesh)**2 + (grid.y_mesh)**2 )
    beta = np.pi * ( np.tanh( r/radius ))

    plus2Comp = np.cos(beta/2)**4
    plus1Comp =  2 * np.cos(beta/2)**3 * np.sin(beta/2)  
    zeroComp =  np.sqrt(6) * np.cos(beta/2)**2 * np.sin(beta/2)**2
    minus1Comp = 2 * np.cos(beta/2) * np.sin(beta/2)**3 
    minus2Comp = np.sin(beta/2)**4

    psi = gpe.SpinTwoWavefunction(grid)
    psi.set_wavefunction(plus2Comp,plus1Comp,zeroComp,minus1Comp,minus2Comp)
    
    phase = vort._calculate_vortex_contribution(grid, 0, 0, 1)
    psi.apply_phase( phase * chargeSky, ['plus1','zero','minus1','minus2'] )
    psi.apply_phase( phase * chargeSky, ['zero','minus1','minus2'] )
    psi.apply_phase( phase * chargeSky, ['minus1','minus2'] )
    psi.apply_phase( phase * chargeSky, ['minus2'] )

    # Now apply a z-dependent rotation
    z = grid.z_mesh
    distance = max(z) - min(z)
    zPhase = 2 * np.pi * chargeZ / distance
    psi.apply_phase(  2 * zPhase, 'plus2'  )
    psi.apply_phase(  1 * zPhase, 'plus1'  )
    psi.apply_phase( -1 * zPhase, 'minus1' )
    psi.apply_phase( -2 * zPhase, 'minus2' )

    return psi

def shankarSkyrmion( grid, radius ):
    #TODO
    pass

  
def initialTF(  grid, params, offsetIndexY ):
    chemPot = params['n0'] * (params['c0'] + params['c2'])

    shifted = np.roll(params['trap'], shift=offsetIndexY, axis=1)
    shifted = np.roll(params['trap'], shift=offsetIndexY, axis=1)

    thomasFermi = (chemPot-shifted )/(params['c0']+params['c2'])
    thomasFermi[thomasFermi<0] = 0
    rootTF = np.sqrt( thomasFermi )

    psi = gpe.SpinTwoWavefunction(grid)
    psi.set_wavefunction(0,rootTF,0,0,0)
    return psi

def finiteWellGroundStateParams(radius, trap, n_scan=4000):

    R0 = (radius) * np.sqrt(trap)
    if R0 <= 0:
        raise ValueError("R0 must be positive -- check V0, radius, mass")

    def G(x):
        kappa_a = np.sqrt(max(R0**2 - x**2, 1e-14))
        return x * j1(x) * k0(kappa_a) - kappa_a * k1(kappa_a) * j0(x)

    xs = np.linspace(1e-6, R0 - 1e-6, n_scan)
    Gs = np.array([G(x) for x in xs])

    root = None
    for i in range(len(xs) - 1):
        if Gs[i] * Gs[i+1] < 0:
            root = brentq(G, xs[i], xs[i+1])
            break
    if root is None:
        raise RuntimeError("No bound state found -- widen n_scan or check R0")

    k = root / radius
    E = k**2/2
    kappa = np.sqrt(2*(trap-E))
    return k, kappa, E

def circularFiniteGroundState(grid, radius, trap):
    """
    Evaluate the normalized m=0 ground state of a finite 2D circular
    well directly on grid.x_mesh / grid.y_mesh.
    """
    x = grid.x_mesh
    y = grid.y_mesh
    r = np.sqrt(x**2 + y**2)

    k, kappa, E = finiteWellGroundStateParams(radius, trap)

    A = 1.0
    B = A * j0(k * radius) / k0(kappa * radius)
    psi0 = np.where(r < radius, A * j0(k * r), B * k0(kappa * r))

    psi0 = psi0 

    psi = gpe.SpinTwoWavefunction( grid ) 
    psi.set_wavefunction(0,0,psi0,0,0)
    return psi


def main( fileName, mag, dimension=2 ):

    power2 = 7
    # Generate grid object
    points = (2**power2, 2**power2)
    grid_spacings = (0.5,0.5)
    grid = gpe.Grid(points, grid_spacings)


    power3D = 6
    points3D = (2**power3D,2**power3D,2**power3D)
    gridSpacing3D = (0.5,0.5,0.5)
    grid3D = gpe.Grid( points3D, gridSpacing3D )

    # trap = infinitePotential( grid, 2**(power2-1) - 2 * (power2-5), 2**(power2-1) - 2 * (power2-5) )
    radius = 2**(power2-2) - 2*(power2-5)
    depth = 100
    circularTrap = circularInfinitePotential( grid, radius, depth )
    sphericalTrap = sphericalInfinitePotential( grid3D, 10, depth )
    cylindricalTrap = circularInfinitePotential( grid3D, 10, depth )
    # Condensate parameters

    harmonicTrap = harmonicPotential(grid, 1)

    params = {
        "c0": 20,
        "c2": -1,
        "c4": 1,
        "p": 0, # p not yet implemented
        "q": 0,
        "trap": 0,
        "n0": 1,
        # Time params
        "dt": (1) * 1e-2,
        "nt": 1000,
        "t": 0,
        'nx':points[0],
        'ny':points[1],
        'dx':grid_spacings[0],
        'dy':grid_spacings[1],
        "frameRate": 10,
    }

    params3D = {
            "c0": 20,
            "c2": 0.5,
            "c4": 1,
            "p": 0, # p not yet implemented
            "q": 0,
            "trap": cylindricalTrap,
            "n0": 1,
            # Time params
            "dt": (1) * 1e-2,
            "nt": 1000,
            "t": 0,
            'nx':points3D[0],
            'ny':points3D[1],
            'nz':points3D[2],
            'dx':gridSpacing3D[0],
            'dy':gridSpacing3D[1],
            'dz': gridSpacing3D[2],
            "frameRate": 1,
        }
    psi3D = gpe.SpinTwoWavefunction(grid3D)

    # # M >= 0 for relaxationPrime to work
    psi3D.set_wavefunction(0,0,1,0,0)


    psi3D = skyrmion3D( grid3D, radius=3 )
    
    psi3D.add_noise( 'all', 0, 1e-4 )
    psi3D.plus2_component[params3D['trap'] != 0] = 0 
    psi3D.plus1_component[params3D['trap'] != 0] = 0 
    psi3D.zero_component[params3D['trap'] != 0] = 0
    psi3D.minus1_component[params3D['trap'] != 0] = 0
    psi3D.minus2_component[params3D['trap'] != 0] = 0

    start_time = time.time()

    filePath = 'dataSpin2'


    psi = gpe.SpinTwoWavefunction(grid)
    # psi = initialTF( grid, params, 0 )
    psi.set_wavefunction(0,0,1,0,0)
    psi = skyrmion( grid )
    # psi = circularFiniteGroundState( grid, radius, depth )
    psi.add_noise( 'all', 0.0, 1e-4 )
    psi.plus2_component[params['trap'] != 0] = 0 
    psi.plus1_component[params['trap'] != 0] = 0 
    psi.zero_component[params['trap'] != 0] = 0
    psi.minus1_component[params['trap'] != 0] = 0
    psi.minus2_component[params['trap'] != 0] = 0


    os.makedirs(filePath, exist_ok=True )

    if dimension == 2:
        getRelaxation( grid, params,  Spinor( psi.plus2_component, psi.plus1_component, psi.zero_component, psi.minus1_component, psi.minus2_component ), fileName, filePath )
        print(f'Evolution of {params["nt"]} steps took {time.time() - start_time}!')

    if dimension == 3:
        getRelaxation3D( grid3D, params3D,  Spinor( psi3D.plus2_component, psi3D.plus1_component, psi3D.zero_component, psi3D.minus1_component, psi3D.minus2_component ), fileName, filePath )
        print(f'Evolution of {params3D["nt"]} steps took {time.time() - start_time}!')

    # extractStructure( spinors, params, filePath + f'/{fileName}', frameRate=params['frameRate'] )

    

    # film( spinors, params, 'spin2GroundStates/ferroConditionsMag.mp4', 'frames', frameRate=params['frameRate'], filmType='MAG' )



    # if not os.path.exists( filePath ) or recalculate:
    #     getData( psi, params, fileName, targetDirectory )
    

if __name__ == '__main__':
    dimension = 2
    name = f'{dimension}DTestImagHopfion'
    fileName = name + '.hdf5'
    path = './dataSpin2/' + fileName

    

    calculate = True
    mag = 1

    if calculate:
        main( fileName, mag, dimension=dimension )

    file = h5py.File( path, 'r')
    waveFunc = file['wavefunction']
    scalars = hdf5ReadScalars( file )
    trap = file['parameters']['trap'][()]

    if dimension == 2:
        # totalEnergyPlot( waveFunc, scalars, trap )
        createFilmFromFile(f'dataSpin2/{name}.hdf5', f'spin2GroundStates/{name}AllComp.mp4', 'frames', 'ALL_COMP')

    if dimension == 3:
        # totalEnergyPlot3D( waveFunc, scalars, trap )
        createFilmFromFile3D(f'dataSpin2/{name}.hdf5', f'spin2GroundStates/{name}AllComp.mp4', 'frames', 'ALL_COMP', cut=10)

