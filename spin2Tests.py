import pygpe.spintwo as gpe
import os
import time
import h5py
import animation as ani
import matplotlib.pyplot as plt
import numpy as np
import pygpe.shared.vortices as vort


def sgn( x ):
    if x < 0:
        return -1
    if x > 0:
        return 1
    return 0

# np.seterr(all='raise')

def getData( psi:gpe.SpinTwoWavefunction, params:dict, fileName:str, dataPath:str ) -> None:
    data = gpe.DataManager(fileName, dataPath, psi, params)
    percentages = int(params['nt']/100)
    try:
        for i in range(params["nt"]):
            # if i == 580:
            #     print(i)
            if i % params["frameRate"] == 0:  # Save wavefunction data and create a frame
                data.save_wavefunction(psi)
            
            if i % percentages ==0 :
                print(f'{i//percentages}% ')
            

            # Evolve wavefunction
            gpe.step_wavefunction(psi, params)

            params["t"] += params["dt"]  # Increment time count
    except FloatingPointError:
        print(f't={params['t']}, i={i}')


def initialRelaxation( grid, params, psi, plotting = False ):
    system = gpe.relaxation.SpinorBECGroundState2D( grid, params, psi )
    percentages = params['nit']//100
    energies = []
    initials = (sum( [np.sum( abs(system.waveFunction[i])**2) for i in [-2,-1,0,1,2]] ) ,
                sum( [np.sum( i * abs(system.waveFunction[i])**2) for i in [-2,-1,0,1,2]] )   )
    
    for i in range(params['nit']):
        energies.append( energy(system.waveFunction, params) )
        if i % percentages == 0 :
            print(f'Imaginary Time: {i//percentages}% ')
            
        # Evolve wavefunction
        system.fullStep()

    finals = (sum( [np.sum( abs(system.waveFunction[i])**2) for i in [-2,-1,0,1,2]] ) ,
                sum( [np.sum( i * abs(system.waveFunction[i])**2) for i in [-2,-1,0,1,2]] )   )
    print( rf'$|\Delta N|= {abs(initials[0]-finals[0])} |\Delta M|={abs(initials[1]-finals[1] )}$' )

    times = np.linspace(0, params['nit']*params['dit'], params['nit'])

    if plotting:
        plt.plot( times, energies )
        plt.show()

    return system.waveFunction

def initialRelaxation3D(grid:gpe.Grid, params:dict, psi ):
    system = gpe.relaxation.SpinorBECGroundState3D( grid, params, psi )
    percentages = int(params['nt']/100)
    initials = (sum( [np.sum( abs(system.waveFunction[i])**2) for i in [-2,-1,0,1,2]] ) ,
                sum( [np.sum( i * abs(system.waveFunction[i])**2) for i in [-2,-1,0,1,2]] )   )
    
    for i in range(params["nt"]):
        if i % percentages == 0 :
            print(f'{i//percentages}% ')

        # Evolve wavefunction
        system.fullStep()

        params["t"] += params["dt"]  # Increment time count

    finals = (sum( [np.sum( abs(system.waveFunction[i])**2) for i in [-2,-1,0,1,2]] ) ,
                sum( [np.sum( i * abs(system.waveFunction[i])**2) for i in [-2,-1,0,1,2]] )   )
    print( rf'$|\Delta N|= {abs(initials[0]-finals[0])} |\Delta M|={abs(initials[1]-finals[1] )}$' )

    return system.waveFunction


def sphericalToCartesian( r, theta, phi ):
    x = r * np.sin(theta)*np.cos(phi)
    y = r * np.sin(theta)*np.sin(phi)
    z = r * np.cos(theta) 
    return (x,y,z)

def sphericalRep(spinor):
    pi = np.pi
    phi = np.linspace( 0, 2*pi, 1000 )
    theta = np.linspace( 0, pi, 1000 )
    phi, theta = np.meshgrid(phi, theta)
    y2_2 = np.sqrt( 15/(2*pi) )/4 * np.sin(theta) ** 2 * np.exp( 2 * 1j * phi )
    y2_1 = np.sqrt( 15/(2*pi) )/-2 * np.sin(theta) * np.cos( theta ) * np.exp( 1j * phi )
    y2_0 = np.sqrt( 5/pi )/4 * ( 3 * np.cos(theta) ** 2 - 1 )
    y2_1m = np.sqrt( 15/(2*pi) )/2 * np.sin(theta) * np.cos( theta ) * np.exp( -1j * phi )
    y2_2m = np.sqrt( 15/(2*pi) )/4 * np.sin(theta) ** 2 * np.exp( -2 * 1j * phi )
    harmonicRep = spinor[0] * y2_2 + spinor[1] * y2_1 + spinor[2] * y2_0 + spinor[3] * y2_1m + spinor[4] * y2_2m
    return harmonicRep, theta, phi

def plotHarmonic( spinor ):
    (harmonicRep,theta,phi) = sphericalRep( spinor )
    (x,y,z) = sphericalToCartesian( abs(harmonicRep), theta, phi )
    fig = plt.figure()
    ax = fig.add_subplot( 111 , projection='3d')
    ax.set_aspect('equal')
    norm = plt.Normalize(-np.pi,  np.pi)
    cmap = plt.cm.viridis
    colours = plt.cm.viridis(norm(np.angle(harmonicRep)))
    ax.plot_surface(x, y, z, 
                    linewidth = 0.5, 
                    facecolors = colours, 
                    edgecolor = 'k',
                    antialiased= True)

    sm = plt.cm.ScalarMappable(cmap=cmap, norm=norm)
    sm.set_array([])  # You need this line for the colorbar to work
    
    # Add the colorbar
    cbar = fig.colorbar(sm, ax=ax, label='Phase (radians)')
    plt.show()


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

def normalisation(spinor):
    return abs(spinor[0])**2+abs(spinor[1])**2+abs(spinor[2])**2+abs(spinor[3])**2+abs(spinor[4])**2



def magnetisation(spinor):
    return 2*(abs(spinor[0])**2-abs(spinor[4])**2) + abs(spinor[1])**2 - abs(spinor[3])**2

def spinSinglet(spinor):
    return (2*spinor[0]*spinor[4]-2*spinor[1]*spinor[3]+spinor[2]**2)/np.sqrt(5)

def spinTriplet(spinor):
    return 3*np.sqrt(6)*(spinor[4]*spinor[1]**2+spinor[0]*spinor[3]**2)/2 + spinor[2]*(spinor[2]**2 -3*spinor[1]*spinor[3]-6*spinor[0]*spinor[4])

def integratedMagnetisation( spinorGrid ):
    return np.sum( magnetisation(spinorGrid),axis=None) / np.prod(spinorGrid.shape[1:])

def integragedDensity(spinorGrid):
    return np.sum( normalisation(spinorGrid), axis=None) /  np.prod(spinorGrid.shape[1:])

def integragedSpinTriplet(spinorGrid):
    return np.sum(abs( spinTriplet(spinorGrid) )**2,axis=None) /  np.prod(spinorGrid.shape[1:])

def integratedSpinSinglet( spinorGrid ):
    return np.sum(abs(spinSinglet(spinorGrid))**2,axis=None) /  np.prod(spinorGrid.shape[1:])


def sigmoid( x, radius=1 ):
    return ( 2 / ( np.exp(-x/radius) + 1 ) ) - 1


def knotProfile(grid, position):
    y =  (grid.y_mesh - position[1])
    x =  (grid.x_mesh - position[0])
    radius = np.sqrt(x**2 + y**2)

    return sigmoid( radius, 0.1  )

def knotVortexPair( grid, coord1, coord2 ):
    phase1 = vort._calculate_vortex_contribution(grid, coord1[0], coord1[1], 1)
    phase2 = vort._calculate_vortex_contribution(grid, coord2[0], coord2[1], -1)
    phase = phase1 + phase2
    up2Vort1 = knotProfile( grid, coord1 )
    up2Vort2 = knotProfile( grid, coord2 )
    up2 = up2Vort1 * up2Vort2
    down1 = np.sqrt(1-abs(up2)**2)
    psi = gpe.SpinTwoWavefunction(grid)
    psi.set_wavefunction(up2,None,None,down1,None)
    psi.apply_phase(phase,'plus2') # Apply phase twice to doubly wind the vortices
    # psi.apply_phase(phase,'plus2')
    return psi

def circularInfinitePotential( grid, radius, magnitude ):
    x = grid.x_mesh
    y = grid.y_mesh
    r = np.sqrt(abs(x)**2 + abs(y)**2)

    trap = np.zeros(r.shape)
    trap[abs(r)>radius] = magnitude
    return trap

def sphericalInfinitePotential( grid, radius, magnitude ):
    x = grid.x_mesh
    y = grid.y_mesh
    z = grid.z_mesh
    r = np.sqrt( abs(x)**2 + abs(y)**2 + abs(z)**2 )
    trap = np.zeros( r.shape )
    trap[abs(r)>radius] = magnitude
    return trap
def harmonicTrap( grid, params, freq=1 ):
    y2 = abs(grid.y_mesh)**2
    x2 = abs(grid.x_mesh)**2
    newFreq = freq/(2*abs(params['c2']*params['n0']))
    trap = ((newFreq**2)*x2 + (newFreq**2)*y2)/2
    spinorComponent = np.exp( -newFreq*(x2 + y2 )/2)
    return trap, spinorComponent

def singleSkyrmion(grid, coord=(0,0), radius=5, offset:int=0, charge:int=1):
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
    psi.apply_phase( phaseTotal,['plus1','zero','minus1','minus2'] )
    psi.apply_phase( phaseTotal, ['zero','minus1','minus2'] )
    psi.apply_phase( phaseTotal, ['minus1','minus2'] )
    psi.apply_phase( phaseTotal, ['minus2'] )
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

def energy( psi, scalars ):
    psiPlus2 = psi[2]
    psiPlus1 = psi[1]
    psiZero = psi[0]
    psiMinus1 = psi[-1]
    psiMinus2 = psi[-2]

    gradPlus2X, gradPlus2Y = np.gradient( psiPlus2, scalars['dx'], scalars['dy'] )
    gradPlus1X, gradPlus1Y = np.gradient( psiPlus1, scalars['dx'], scalars['dy'] )
    gradZeroX, gradZeroY = np.gradient( psiZero, scalars['dx'], scalars['dy'] )
    gradMinus1X, gradMinus1Y = np.gradient( psiMinus1, scalars['dx'], scalars['dy'] )
    gradMinus2X, gradMinus2Y = np.gradient( psiMinus2, scalars['dx'], scalars['dy'] )

    gradEnergy = np.sum( np.conj( gradPlus2X ) * gradPlus2X + np.conj(gradPlus2Y) * gradPlus2Y + 
                            np.conj( gradPlus1X ) * gradPlus1X + np.conj(gradPlus1Y) * gradPlus1Y + 
                            np.conj( gradZeroX ) * gradZeroX + np.conj(gradZeroY) * gradZeroY + 
                            np.conj( gradMinus1X ) * gradMinus1X + np.conj(gradMinus1Y) * gradMinus1Y +
                            np.conj( gradMinus2X ) * gradMinus2X + np.conj(gradMinus2Y) * gradMinus2Y )
    
    densEnergy = np.sum( ( abs(psiPlus2)**2 + abs(psiPlus1)**2 + abs(psiZero)**2 + abs(psiMinus1)**2 + abs(psiMinus2)**2 ) ** 2 )

    magXEnergy = ( np.conj(psiPlus2)*psiPlus1 + np.conj(psiPlus1)*psiPlus2 + np.conj(psiMinus2)*psiMinus1 + np.conj(psiMinus1)*psiMinus2 +
                    np.sqrt(3) * (np.conj(psiZero)*(psiPlus1 + psiMinus1) + np.conj(psiPlus1 + psiMinus1)*psiZero) /2 )
    
    magYenergy = 1j * ( -np.conj(psiPlus2)*psiPlus1 + np.conj(psiPlus1)*psiPlus2 + np.conj(psiMinus2)*psiMinus1 - np.conj(psiMinus1)*psiMinus2 +
                    np.sqrt(3) * (np.conj(psiZero)*(psiPlus1 - psiMinus1) + np.conj(-psiPlus1 + psiMinus1)*psiZero) /2 )
    
    magZEnergy = 2*( abs(psiPlus2)**2 - abs(psiMinus2)**2 ) + abs(psiPlus1)**2 - abs(psiMinus1)**2

    magEnergy = np.sum( abs(magXEnergy) ** 2 + abs(magYenergy) ** 2 + abs(magZEnergy) ** 2 )

    singletEnergy = np.sum( abs( 2 * psiPlus2 * psiMinus2 -2*psiPlus1*psiMinus1 + psiZero**2)**2 )/5

    return (gradEnergy + scalars['c0'] * densEnergy + scalars['c2'] * magEnergy  + scalars['c4'] * singletEnergy).real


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


def main( fileName, recalculate:bool=False, dimension=2 ):

    targetDirectory = "dataSpin2"
    filePath = './dataSpin2/' + fileName

    if os.path.exists( filePath ) and not recalculate:
        return
    
    power2 = 8
    # Generate grid object
    points = (2**power2, 2**power2)
    grid_spacings = (0.5,0.5)
    grid = gpe.Grid(points, grid_spacings)
    trapRadii = ( 2**(power2-2) - 2**(power2-5) ) * grid_spacings[0]*2

    # trap = infinitePotential( grid, 2**(power2-1) - 2 * (power2-5), 2**(power2-1) - 2 * (power2-5) )
    circularTrap = circularInfinitePotential( grid, trapRadii, 100 )
    
    # Condensate parameters
    params = {
        "c0": 20,
        "c2": -0.5,
        'c4': 1,
        "p": 0,
        "q": 0,
        "trap": circularTrap,
        "n0": 1,
        'qSpace': 0,
        # Time params
        "dt": (1) * 1e-2,
        "nt": 100_000,
        "t": 0,
        "frameRate": 1000,
        # Imag Time Params
        'dit': 1e-2,
        'nit': 5000, # 2000 for a good convergence in spin-2
        'dx':0.5,
        'dy':0.5
    }

    power3D = 6
    points3D = (2**power3D,2**power3D,2**power3D)
    gridSpacing3D = (0.5,0.5,0.5)
    grid3D = gpe.Grid( points3D, gridSpacing3D )
    sphericalTrap = sphericalInfinitePotential( grid3D, 10, 100 )


    params3D ={
        "c0": 20,
        "c2": -0.5,
        'c4': 1,
        "p": 0,
        "q": 0,
        "trap": sphericalTrap,
        "n0": 1,
        'qSpace': 0,
        # Time params
        "dt": (1) * 1e-2,
        "nt": 100_000,
        "t": 0,
        "frameRate": 1000,
        # Imag Time Params
        'dit': 1e-2,
        'nit': 2000, # 2000 for a good convergence in spin-2
        'dx':0.5,
        'dy':0.5,
        'dz':0.5
    }


    relax = True
    
    psi = skyrmionInitial( grid, (20,0), (-20,0), 4, winding=1, ratio=1 )
    # psi = singleSkyrmion( grid, (0,0), 4 )
    psi3D = skyrmion3D( grid3D, (0,0), 4 )

    # psi.add_noise("all", 0.0, 1e-4)
    psi.plus2_component[params['trap'] != 0] = 0 
    psi.plus1_component[params['trap'] != 0] = 0 
    psi.zero_component[params['trap'] != 0] = 0
    psi.minus1_component[params['trap'] != 0] = 0
    psi.minus2_component[params['trap'] != 0] = 0

    psi3D.plus2_component[params3D['trap'] != 0] = 0 
    psi3D.plus1_component[params3D['trap'] != 0] = 0 
    psi3D.zero_component[params3D['trap'] != 0] = 0
    psi3D.minus1_component[params3D['trap'] != 0] = 0
    psi3D.minus2_component[params3D['trap'] != 0] = 0

    if relax and dimension == 2:
        relaxedSpinor = gpe.relaxationPrime.Spinor( psi.plus2_component,psi.plus1_component, psi.zero_component, psi.minus1_component, psi.minus2_component )
        spinor = initialRelaxation( grid, params, relaxedSpinor, plotting=False )

        psiRelaxed = gpe.SpinTwoWavefunction(grid)
        psiRelaxed.set_wavefunction( spinor[2], spinor[1], spinor[0], spinor[-1], spinor[-2] )
        psiRelaxed.add_noise( 'all', 0.0, 1e-4 )

    elif relax and dimension == 3:
        relaxedSpinor = gpe.relaxationPrime.Spinor( psi3D.plus2_component,psi3D.plus1_component, psi3D.zero_component, psi3D.minus1_component, psi3D.minus2_component )
        spinor = initialRelaxation3D( grid3D, params3D, relaxedSpinor )

        psiRelaxed3D = gpe.SpinTwoWavefunction(grid3D)
        psiRelaxed3D.set_wavefunction( spinor[2], spinor[1], spinor[0], spinor[-1], spinor[-2] )
        psiRelaxed3D.add_noise( 'all', 0.0, 1e-4 )

    else:
        psiRelaxed = psi
        psiRelaxed3D = psi3D
        # params['trap'] = circularInfinitePotential( grid, trapRadii, 1e10 )


    
    # psiRelaxed.plus2_component[params['trap'] != 0] = 0 
    # psiRelaxed.plus1_component[params['trap'] != 0] = 0 
    # psiRelaxed.zero_component[params['trap'] != 0] = 0
    # psiRelaxed.minus1_component[params['trap'] != 0] = 0
    # psiRelaxed.minus2_component[params['trap'] != 0] = 0

    psiRelaxed.fft()  # Ensures k-space wavefunction components are up-to-date before evolution

    start_time = time.time()

    if dimension == 2:
        getData( psiRelaxed, params, fileName, targetDirectory )
    else:
        getData( psiRelaxed3D, params3D, fileName, targetDirectory )
    print(f'Evolution of {params["nt"]} steps took {time.time() - start_time}!')

if __name__ == '__main__':
    dimension = 3
    name = 'skyrmion3D'
    fileName = '.hdf5'
    path = './dataSpin2/' + fileName

    main( fileName, True, dimension )

    file = h5py.File( path, 'r')
    waveFunc = file['wavefunction']
    scalars = hdf5ReadScalars( file )

    # totalEnergyPlot( waveFunc, scalars )

    if dimension == 3:
        createFilmFromFile3D(f'dataSpin2/{name}.hdf5', f'spin2GroundStates/{name}AllComp.mp4', 'frames', 'ALL_COMP')

    # os.makedirs('frames', exist_ok=True)
    # for frame in range(scalars["nt"]//scalars["frameRate"]):
    #     ani.allComponentSpin2Frame( waveFunc, scalars, frame, 'frames' )
    #     # ani.takeFrame( waveFunc, scalars, 'frames', frame, 'MAG_TRANS_ARG','')
    #     pass

    # ani.movieFromFrames( f'initialSkyrmeSpin2/{name}AllComp.mp4', 'frames' )

    