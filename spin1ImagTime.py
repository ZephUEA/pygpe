import pygpe.spinone as gpe
import os
import time
import matplotlib.pyplot as plt
import matplotlib.colors as mcolors
import numpy as np
import pygpe.shared.vortices as vort
from pygpe.spinone.relaxation import SpinorBECGroundState2D, Spinor, Spinor2dGroundStatePrime
import animation as ani
import h5py
import correlation as corr
from mpl_toolkits.mplot3d.art3d import Poly3DCollection
from mpl_toolkits.axes_grid1.inset_locator import inset_axes

def sgn( x ):
    if x < 0:
        return -1
    if x > 0:
        return 1
    return 0


# np.seterr(all='raise')
def getData( grid:gpe.Grid, params:dict, psi, tolerance=1e-12 ) -> None:
    system = SpinorBECGroundState2D( grid, params, psi, tolerance=tolerance )
    percentages = int(params['nt']/100)
    initials = (np.sum(abs(system.waveFunctions[-1][1])**2 +abs(system.waveFunctions[-1][0])**2+ abs(system.waveFunctions[-1][-1])**2 ),
                np.sum(abs(system.waveFunctions[-1][1])**2 - abs(system.waveFunctions[-1][-1])**2 )  )
    
    for i in range(params["nt"]):
        if i % percentages == 0 :
            print(f'{i//percentages}% ')
            print( f'N = {np.sum(abs(system.waveFunctions[-1][1])**2 +abs(system.waveFunctions[-1][0])**2+ abs(system.waveFunctions[-1][-1])**2 )}')
            print( f'MagZ = {np.sum(abs(system.waveFunctions[-1][1])**2 - abs(system.waveFunctions[-1][-1])**2 )}')
        

        # Evolve wavefunction
        system.fullStep()

        params["t"] += params["dt"]  # Increment time count

    finals = (np.sum(abs(system.waveFunctions[-1][1])**2 +abs(system.waveFunctions[-1][0])**2+ abs(system.waveFunctions[-1][-1])**2 ),
                np.sum(abs(system.waveFunctions[-1][1])**2 - abs(system.waveFunctions[-1][-1])**2 )  )
    print( rf'$|\Delta N|= {abs(initials[0]-finals[0])} |\Delta M|={abs(initials[1]-finals[1] )}$' )
    return ( system.waveFunctions,  system.computeChemicalPotentials() )

def getRelaxation(grid:gpe.Grid, params:dict, psi, fileName, dataPath  ):
    filePath = dataPath + f'/{fileName}'
    createSaveFile( psi, params, filePath )
    system = Spinor2dGroundStatePrime( grid, params, psi )
    percentages = int(params['nt']/100)
    initials = (sum( [np.sum( abs(system.waveFunction[i])**2) for i in [-1,0,1]] ) ,
                sum( [np.sum( i * abs(system.waveFunction[i])**2) for i in [-1,0,1]] )   )
    
    for i in range(params["nt"]):
        if i % percentages == 0 :
            print(f'{i//percentages}% ')
            print( f'N = {sum( [np.sum( abs(system.waveFunction[i])**2) for i in [-1,0,1]] ) }')
            print( f'MagZ = {sum( [np.sum( i * abs(system.waveFunction[i])**2) for i in [-1,0,1]] ) }')
        
        if i % params["frameRate"] == 0 and i != 0:  # Save wavefunction data and create a frame
            saveWavefunction(system.waveFunction, filePath)
        # Evolve wavefunction
        system.fullStep()

        params["t"] += params["dt"]  # Increment time count

    finals = (sum( [np.sum( abs(system.waveFunction[i])**2) for i in [-1,0,1]] ) ,
                sum( [np.sum( i * abs(system.waveFunction[i])**2) for i in [-1,0,1]] )   )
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
            ('psi_plus',  spinor[1]),
            ('psi_zero',   spinor[0]),
            ('psi_minus', spinor[-1]), 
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
            'psi_plus':   spinor[1],
            'psi_zero':   spinor[0],
            'psi_minus':  spinor[-1],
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


def linearPhaseRotationZ( grid, x1, x2, rotation ):
    m = rotation/(x2-x1)
    c = -m*x1
    linearOffset = m * grid.x_mesh + c
    return linearOffset


def skyrmionInitial( grid, coord1, coord2, radius, winding=1, rotation=0 ):
    
    r1 = np.sqrt( (grid.x_mesh-coord1[0])**2 + (grid.y_mesh-coord1[1])**2 )
    r2 = np.sqrt( (grid.x_mesh-coord2[0])**2 + (grid.y_mesh-coord2[1])**2 )
    beta1 = np.pi * (np.tanh( r1/radius ))
    beta2 = np.pi * (np.tanh( r2/radius ))

    plusComp =  ( ((np.cos(beta1/2))**2 + (np.cos(beta2/2))**2) ) / 2
    zeroComp = ( np.sin(beta1) /np.sqrt(2) + np.sin(beta2) / np.sqrt(2) ) /2
    minusComp = ((np.sin(beta1/2))**2  * (np.sin(beta2/2))**2 )

    norm = np.sqrt( abs(plusComp)**2 + abs(zeroComp) **2 + abs(minusComp)**2 )

    plusComp /= norm
    zeroComp /= norm
    minusComp /= norm

    psi = gpe.SpinOneWavefunction(grid)
    psi.set_wavefunction(plusComp,zeroComp,minusComp)
    phase1 = vort._calculate_vortex_contribution(grid, coord1[0],coord1[1],1)
    phase2 = vort._calculate_vortex_contribution(grid, coord2[0],coord2[1], sgn(winding) ) 
    phaseTotal = phase1 + phase2
    rotation = linearPhaseRotationZ( grid, coord1[0],coord2[0], rotation )
    # phaseTotal = removePhaseDiscontinuity( phaseTotal )
    psi.apply_phase( -rotation, 'plus')
    psi.apply_phase( phaseTotal,['zero','minus'] )
    psi.apply_phase( phaseTotal+rotation, 'minus' )
    return psi

def vortexPairInitial( grid, coord1, coord2, radius=1 ):
    r1 = np.sqrt( (grid.x_mesh-coord1[0])**2 + (grid.y_mesh-coord1[1])**2 )
    r2 = np.sqrt( (grid.x_mesh-coord2[0])**2 + (grid.y_mesh-coord2[1])**2 )
    beta1 = np.pi * (np.tanh( r1/radius ))
    beta2 = np.pi * (np.tanh( r2/radius ))

    plusComp =  ( ((np.cos(beta1/2))**2 + (np.cos(beta2/2))**2) ) / 2
    zeroComp = ( np.sin(beta1) /np.sqrt(2) + np.sin(beta2) / np.sqrt(2) ) /2
    minusComp = ((np.sin(beta1/2))**2  * (np.sin(beta2/2))**2 )

    norm = np.sqrt( abs(plusComp)**2 + abs(zeroComp) **2 + abs(minusComp)**2 )

    plusComp /= norm
    zeroComp /= norm
    minusComp /= norm

    psi = gpe.SpinOneWavefunction(grid)
    psi.set_wavefunction(plusComp,zeroComp,minusComp)
    phase1 = vort._calculate_vortex_contribution(grid, coord1[0],coord1[1], 1 )
    phase2 = vort._calculate_vortex_contribution(grid, coord2[0],coord2[1], 1 ) 
    phaseTotal = phase1 + phase2
    # phaseTotal = removePhaseDiscontinuity( phaseTotal )
    psi.apply_phase( -phaseTotal, 'plus')
    psi.apply_phase( phaseTotal, 'minus' )
    return psi


def singleSkyrmion(grid, coord1, radius, rotation=0, charge=1):
    r1 = np.sqrt( (grid.x_mesh-coord1[0])**2 + (grid.y_mesh-coord1[1])**2 )
    beta1 = np.pi * ( np.tanh( r1/radius ))
    # beta1 = np.pi * ( (np.sign(r1-radius/2)+1)/2 + (np.sign(r1-radius)+1)/2 )/2

    plusComp =  (np.cos(beta1/2))**2  
    zeroComp =  np.sin(beta1) /np.sqrt(2) 
    minusComp = (np.sin(beta1/2))**2 

    psi = gpe.SpinOneWavefunction(grid)
    psi.set_wavefunction(plusComp,zeroComp,minusComp)
    phase1 = vort._calculate_vortex_contribution(grid, coord1[0],coord1[1],1)
    phaseTotal = charge * phase1 
    # phaseTotal = removePhaseDiscontinuity( phaseTotal )
    psi.apply_phase( phaseTotal,['zero','minus'] )
    psi.apply_phase( phaseTotal, 'minus' )

    psi.apply_phase( -rotation, 'plus' )
    psi.apply_phase( rotation, 'minus' )
    return psi

def z2Object( grid, coord1, radius):
    r1 = np.sqrt( (grid.x_mesh-coord1[0])**2 + (grid.y_mesh-coord1[1])**2 )
    beta1 = np.pi * ( np.tanh( r1/radius ) + np.tanh( radius/(r1+1e-10) ) )
    # beta1 = np.pi * ( (np.sign(r1-radius/2)+1)/2 + (np.sign(r1-radius)+1)/2 )/2

    plusComp =  (np.cos(beta1/2))**2  
    zeroComp =  np.sin(beta1) /np.sqrt(2) 
    minusComp = (np.sin(beta1/2))**2 

    psi = gpe.SpinOneWavefunction(grid)
    psi.set_wavefunction(plusComp,zeroComp,minusComp)
    phase1 = vort._calculate_vortex_contribution(grid, coord1[0],coord1[1],1)
    # phaseTotal = removePhaseDiscontinuity( phaseTotal )
    psi.apply_phase( phase1,['zero','plus'] )
    psi.apply_phase( phase1, 'plus' )

    return psi
def harmonicPotential( grid, trapLength ):
    r = np.sqrt( abs(grid.x_mesh)**2 + abs(grid.y_mesh)**2 )
    return r**2 /(2*trapLength**2)


def infinitePotential( grid, xWidth, yWidth ):
    x = grid.x_mesh
    y = grid.y_mesh

    trap = np.zeros(x.shape)
    trap[abs(x)>xWidth/2] = 1e10
    trap[abs(y)>yWidth/2] = 1e10

    return trap

def circularInfinitePotential( grid, radius, value=1e10 ):
    x = grid.x_mesh
    y = grid.y_mesh
    r = np.sqrt(abs(x)**2 + abs(y)**2)

    trap = np.zeros(r.shape)
    trap[abs(r)>radius] = value
    return trap



################################################ PLOTTING #####################################################


def totalEnergyPlot( psi, scalars ):
    energies = []
    for frame in range( scalars['nt'] ):
        psiPlus = psi[frame][1]
        psiZero = psi[frame][0]
        psiMinus = psi[frame][-1]

        gradPlusX, gradPlusY = np.gradient( psiPlus )
        gradZeroX, gradZeroY = np.gradient( psiZero )
        gradMinusX, gradMinusY = np.gradient( psiMinus )

        gradEnergy = np.sum( np.conj( gradPlusX ) * gradPlusX + np.conj(gradPlusY) * gradPlusY + 
                    np.conj( gradZeroX ) * gradZeroX + np.conj(gradZeroY) * gradZeroY + 
                    np.conj( gradMinusX ) * gradMinusX + np.conj(gradMinusY) * gradMinusY )
        
        densEnergy = np.sum( ( abs(psiPlus)**2 + abs(psiZero)**2 + abs(psiMinus)**2 ) ** 2 )

        magXEnergy = ( ( np.conj(psiPlus) + np.conj(psiMinus) ) * psiZero + np.conj(psiZero)*(psiPlus + psiMinus) )/ np.sqrt(2)
        magYenergy = 1j * ( ( -np.conj(psiPlus) + np.conj(psiMinus) ) * psiZero + np.conj(psiZero)*(psiPlus - psiMinus)) / np.sqrt(2)
        magZEnergy = abs(psiPlus)**2 - abs(psiMinus)**2

        magEnergy = np.sum( abs(magXEnergy) ** 2 + abs(magYenergy) ** 2 + abs(magZEnergy) ** 2 )

        energies.append( gradEnergy + scalars['c0'] * densEnergy + scalars['c2'] * magEnergy )

    ts = np.linspace( 0, scalars['dt']*scalars['nt'], scalars['nt'] )
    plt.plot( abs(ts), np.array(energies).real )
    plt.show()

def magFilm( spinors, scalars, filmName, frames_dir, frameRate=1 ):
    os.makedirs(frames_dir, exist_ok=True)
    for frame in range(len(spinors)//frameRate):
        frame_path = f"{frames_dir}/frame_{frame:04d}.png"
        psi = spinors[frame*frameRate]
        psiPlus = psi[1]
        psiMinus = psi[-1]
        xs = np.arange( -scalars['nx']//2, scalars['nx']//2 ) * scalars['dx']   
        ys = np.arange( -scalars['ny']//2, scalars['ny']//2 ) * scalars['dy']   
    

        xMesh, yMesh = np.meshgrid( xs, ys, indexing='ij' )
        fig, ax = plt.subplots(figsize=(6,6))
        

        mag = ax.pcolormesh(
        (xMesh),
        (yMesh),
        ( abs(psiPlus)**2 - abs(psiMinus)**2 ),
        vmin=-1, vmax=1 )
        ax.set_aspect('equal')
        fig.colorbar( mag )
        
        plt.savefig(frame_path)

        plt.close()

    ani.movieFromFrames( filmName, frames_dir )

def radialFilm( spinors, scalars, filmName, frames_dir, frameRate=1 ):
    os.makedirs(frames_dir, exist_ok=True)

    for frame in range(len(spinors)//frameRate):
        frame_path = f"{frames_dir}/frame_{frame:04d}.png"
        psi = spinors[frame*frameRate]

        radius = np.arange( -scalars['nx']//2, scalars['nx']//2 ) * scalars['dx']

        cosBeta = (abs(psi[1])**2 - abs(psi[-1])**2)/(abs(psi[1])**2 + abs(psi[0])**2 + abs(psi[-1])**2)
        beta = np.arccos( cosBeta )
        radialBeta = beta[:, beta.shape[1]//2]
        plt.plot( radius, radialBeta )
        plt.hlines( np.pi, radius[0],radius[-1], colors=['k'])
        
        plt.savefig(frame_path)

        plt.close()

    ani.movieFromFrames( filmName, frames_dir )
    
def extractStructure(spinors, scalars, filePath, frameRate=1):
    cut = slice(0,None,frameRate)
    saveSpinors = spinors[cut]
    spinorPlus = np.array(list(map( lambda x: x[1], saveSpinors ) ) )
    spinorZero = np.array(list(map( lambda x: x[0], saveSpinors ) ) )
    spinorMinus =np.array( list(map( lambda x: x[-1], saveSpinors ) ) )

    with h5py.File(filePath, 'w') as file:
        # Create the groups first
        params_group = file.create_group("parameters")
        wavefunction_group = file.create_group("wavefunction")
        
        # Add scalar parameters
        for key in scalars:
            params_group.create_dataset(key, data=scalars[key])
        
        # Create and populate wavefunction datasets
        wavefunction_group.create_dataset(
            'psi_plus',
            data=spinorPlus,
            dtype="complex128",
        )
        wavefunction_group.create_dataset(
            'psi_zero',
            data=spinorZero,
            dtype="complex128",
        )
        wavefunction_group.create_dataset(
            'psi_minus',
            data=spinorMinus,
            dtype="complex128",
        )

    
    
def plotStructureFromFile( filename ):
    file = h5py.File( filename, 'r')
    psi = file['wavefunction']
    scalars = hdf5ReadScalars( file )

    psiPlus = psi['psi_plus'][-1,:,:]
    psiZero = psi['psi_zero'][-1,:,:]
    psiMinus = psi['psi_minus'][-1,:,:]
    halfXPoint = psiPlus.shape[0]//2

    radius = np.arange( -scalars['nx']//2, scalars['nx']//2 ) * scalars['dx']

    cosBeta = (abs(psiPlus)**2 - abs(psiMinus)**2)/(abs(psiPlus)**2 + abs(psiZero)**2 + abs(psiMinus)**2)
    beta = np.arccos( cosBeta )
    radialBeta = beta[:, beta.shape[1]//2]
    p = np.sqrt(abs(scalars['lambda']))
    m = corr.bestFitCurveError( lambda x, m: m*x , radius[halfXPoint:halfXPoint+5],radialBeta[halfXPoint:halfXPoint+5] )
    a = corr.bestFitCurveError(lambda x, A: np.pi - A*np.exp(-p*x)/np.sqrt(x), radius[halfXPoint+5:], radialBeta[halfXPoint+5:]) 
    # r = corr.bestFitCurveError( lambda x, r: np.pi * np.tanh(x/r) ,radius[halfXPoint:-20], radialBeta[halfXPoint:-20])
    plt.figure(figsize=(10, 6))
    plt.plot( radius, radialBeta )
    plt.plot( radius[halfXPoint:halfXPoint+5], radius[halfXPoint:halfXPoint+5]*m[0][0])
    plt.plot( radius[halfXPoint+5:], np.pi - a[0][0] * ( np.exp(-p * radius[halfXPoint+5:] ) / np.sqrt(radius[halfXPoint+5:] ) ) )
    # plt.plot( radius[halfXPoint:-20], np.pi * np.tanh(radius[halfXPoint:-20]/r[0][0]) )
    plt.hlines( np.pi, radius[0],radius[-1], colors=['k'])
    plt.legend(['Data',f'Linear Core {m[0][0]:.2f}r', fr'$\pi-{a[0][0]:.2f}exp(-{p:.2f}r)/\sqrt{{r}}$', fr'$\pi$'])
    plt.xlabel('Distance')
    plt.ylabel(r'Bending Angle ($\beta$)')
    plt.show()


def draw_cone_arrow(ax, x, y, z, u, v, w, length=0.5, shaft_fraction=0.6,
                    shaft_radius=0.015, cone_radius=0.04, color='blue', n_faces=8):
    """Draw a single cone arrow (cylinder shaft + cone head) at position (x,y,z)
    pointing in direction (u,v,w). Vector should be pre-normalized."""
    
    # --- Build a local orthonormal frame aligned to (u, v, w) ---
    d = np.array([u, v, w], dtype=float)
    d /= np.linalg.norm(d)

    # Pick a perpendicular vector robustly
    perp = np.array([1, 0, 0]) if abs(d[0]) < 0.9 else np.array([0, 1, 0])
    e1 = np.cross(d, perp);  e1 /= np.linalg.norm(e1)
    e2 = np.cross(d, e1)

    theta = np.linspace(0, 2 * np.pi, n_faces, endpoint=False)
    cos_t = np.cos(theta)
    sin_t = np.sin(theta)

    origin = np.array([x, y, z])
    shaft_end   = origin + d * length * shaft_fraction
    arrow_tip   = origin + d * length

    polys = []

    # --- Cylinder shaft ---
    for i in range(n_faces):
        t0, t1 = theta[i], theta[(i + 1) % n_faces]
        # 4 corners of each rectangular face
        p0 = origin    + shaft_radius * (np.cos(t0)*e1 + np.sin(t0)*e2)
        p1 = origin    + shaft_radius * (np.cos(t1)*e1 + np.sin(t1)*e2)
        p2 = shaft_end + shaft_radius * (np.cos(t1)*e1 + np.sin(t1)*e2)
        p3 = shaft_end + shaft_radius * (np.cos(t0)*e1 + np.sin(t0)*e2)
        polys.append([p0, p1, p2, p3])

    # --- Cone head ---
    for i in range(n_faces):
        t0, t1 = theta[i], theta[(i + 1) % n_faces]
        base0 = shaft_end + cone_radius * (np.cos(t0)*e1 + np.sin(t0)*e2)
        base1 = shaft_end + cone_radius * (np.cos(t1)*e1 + np.sin(t1)*e2)
        polys.append([base0, base1, arrow_tip])

    col = Poly3DCollection(polys, closed=True)
    col.set_facecolor(color)
    col.set_edgecolor('none')
    ax.add_collection3d(col)

def plot_skyrmion_on_ax(ax, Xm, Ym, Zm, Um, Vm, Wm, zScale=0.3):
    cmap = plt.cm.brg
    norm = mcolors.Normalize(vmin=-1, vmax=1)

    for i in range(len(Xm)):
        rgba = cmap(norm(Wm[i]))
        draw_cone_arrow(
            ax,
            Xm[i], Ym[i], Zm[i],
            Um[i], Vm[i], Wm[i],
            length=0.5,
            shaft_fraction=0,
            shaft_radius=0,
            cone_radius=0.1,
            color=rgba,
            n_faces=10
        )

    ax.set_zlim(-1/zScale, 1/zScale)
    ax.set_box_aspect([1, 1, 1])
    ax.axis('off')


def plot_skyrmion(filenames):
    labels = ['a)','b)']
    fig = plt.figure(figsize=(6, 3*len(filenames)))

    for index, filename in enumerate(filenames):
        file = h5py.File( filename, 'r')
        psi = file['wavefunction']
        scalars = hdf5ReadScalars( file )

        psiPlus = psi['psi_plus'][-1,:,:]
        psiZero = psi['psi_zero'][-1,:,:]
        psiMinus = psi['psi_minus'][-1,:,:]

        xs = np.arange( -scalars['nx']//2, scalars['nx']//2 ) * scalars['dx']   
        ys = np.arange( -scalars['ny']//2, scalars['ny']//2 ) * scalars['dy']   
        xMesh, yMesh = np.meshgrid( xs, ys, indexing='ij' )
        rx = (xMesh.max() - xMesh.min()) / 2 * 0.25
        ry = (yMesh.max() - yMesh.min()) / 2 * 0.25

        spinZ = np.array( abs( psiPlus )**2 - abs( psiMinus )**2 )
        spinX = np.array(np.conj(psiPlus+psiMinus)*psiZero 
                                + np.conj(psiZero)*(psiPlus+psiMinus))/np.sqrt(2)
        spinY = 1j*np.array(np.conj(-psiPlus+psiMinus)*psiZero 
                                + np.conj(psiZero)*(psiPlus-psiMinus))/np.sqrt(2)


        step = 2
        xs_sub = xs[::step]
        ys_sub = ys[::step]
        xMesh_sub, yMesh_sub = np.meshgrid(xs_sub, ys_sub, indexing='ij')

        spinX_sub = spinX[::step, ::step]
        spinY_sub = spinY[::step, ::step]
        spinZ_sub = spinZ[::step, ::step]

        zScale = 0.3

        mask = (xMesh_sub**2 / (rx)**2 + yMesh_sub**2 / (ry)**2) <= 1.0
        Xm = xMesh_sub[mask]
        Ym = yMesh_sub[mask]
        Zm = np.zeros_like(Xm)
        Um = spinX_sub[mask].real
        Vm = spinY_sub[mask].real
        Wm = spinZ_sub[mask].real

        norm = np.sqrt(abs(Um)**2 + abs(Vm)**2 + abs(Wm)**2 )
        Um /= norm
        Vm /= norm
        Wm /= norm

        ax = fig.add_subplot(len(filenames),1, index+1 ,projection='3d')

        plot_skyrmion_on_ax(ax, Xm, Ym, Zm, Um, Vm, Wm, zScale=zScale)
        ax.annotate(labels[index], xy=(0, 1), xytext=(-20, 10), 
                xycoords='axes fraction', textcoords='offset points',
                fontsize=12, fontweight='bold', ha='left', va='bottom')

    plt.tight_layout()
    plt.show()

def plotSpeedComparison(filename):
    file = h5py.File( filename, 'r')
    psi = file['wavefunction']
    scalars = hdf5ReadScalars( file )

    psiPlus = psi['psi_plus'][-1,:,:]
    psiZero = psi['psi_zero'][-1,:,:]
    psiMinus = psi['psi_minus'][-1,:,:]

    halfXPoint = psiPlus.shape[0]//2

    radius = np.arange( -scalars['nx']//2, scalars['nx']//2 ) * scalars['dx']

    cosBeta = (abs(psiPlus)**2 - abs(psiMinus)**2)/(abs(psiPlus)**2 + abs(psiZero)**2 + abs(psiMinus)**2)
    beta = np.arccos( cosBeta )
    radialBeta = beta[:, beta.shape[1]//2]
    skyrmionVelocity = np.nan_to_num( 2 * np.sin( radialBeta[halfXPoint:]/2 )**2 /radius[halfXPoint:], posinf=0 )

    fig, ax = plt.subplots(figsize=(10, 4))
    ax.plot( radius[halfXPoint:], skyrmionVelocity )
    ax.plot( radius[halfXPoint+1:], 2 / radius[halfXPoint+1:] )
    ax.legend(['Coreless vortex', 'Q=2 Empty core vortex'])
    ax.set_xlabel('Radius')
    ax.set_ylabel('Superfluid Velocity')

    ax_inset = inset_axes(ax, width="35%", height="35%", loc="upper right")

    skyrmeCirculation = 2 * np.sin( radialBeta[halfXPoint:]/2 )**2

    ax_inset.plot( radius[halfXPoint:], skyrmeCirculation )
    ax_inset.axhline( 2, color='orange' )
    ax_inset.set_xlabel('Radius')
    ax_inset.set_ylabel(r'Circulation /$2\pi$')

    plt.tight_layout()

    plt.show()



def createFilmFromFile(filePath, filmName, frames_dir, filmType='ALL_COMP' ):
    file = h5py.File( filePath, 'r')
    psi = file['wavefunction']
    scalars = hdf5ReadScalars( file )

    psiPlus = psi['psi_plus'][()]
    psiZero = psi['psi_zero'][()]
    psiMinus = psi['psi_minus'][()]

    xs = np.arange( -scalars['nx']//2, scalars['nx']//2 ) * scalars['dx']   
    ys = np.arange( -scalars['ny']//2, scalars['ny']//2 ) * scalars['dy']   
    xMesh, yMesh = np.meshgrid( xs, ys, indexing='ij' )

    os.makedirs(frames_dir, exist_ok=True)
    for frame in range( psiPlus.shape[0] ):
        frame_path = f"{frames_dir}/frame_{frame:04d}.png"
        
        match filmType:
            case 'ALL_COMP':
                fig,axs = plt.subplots(1,3,figsize=(18,6))
                plus = axs[0].pcolormesh(
                (xMesh),
                (yMesh),
                ( abs(psiPlus[frame,:,:])**2 ),
                vmin=0, vmax=1 )
                axs[0].set_aspect('equal')
                fig.colorbar( plus )
                plus = axs[1].pcolormesh(
                (xMesh),
                (yMesh),
                ( abs(psiZero[frame,:,:])**2 ),
                vmin=0, vmax=1 )
                axs[1].set_aspect('equal')
                fig.colorbar( plus )
                plus = axs[2].pcolormesh(
                (xMesh),
                (yMesh),
                ( abs(psiMinus[frame,:,:])**2 ),
                vmin=0, vmax=1 )
                axs[2].set_aspect('equal')
                fig.colorbar( plus )
            case 'ALL_ARGS':
                fig,axs = plt.subplots(1,3,figsize=(18,6))
                plus = axs[0].pcolormesh(
                                (xMesh),
                                (yMesh),
                                ( np.angle(psiPlus[frame,:,:]) ),
                                cmap="jet", vmin=-np.pi, vmax=np.pi  )
                axs[0].set_aspect('equal')
                fig.colorbar( plus )
                zero = axs[1].pcolormesh(
                                (xMesh),
                                (yMesh),
                                ( np.angle(psiZero[frame,:,:]) ),
                                cmap="jet", vmin=-np.pi, vmax=np.pi  )
                axs[1].set_aspect('equal')
                fig.colorbar( zero )
                minus = axs[2].pcolormesh(
                                (xMesh),
                                (yMesh),
                                ( np.angle(psiMinus[frame,:,:]) ),
                                cmap="jet", vmin=-np.pi, vmax=np.pi  )
                axs[2].set_aspect('equal')
                fig.colorbar( minus )
            case 'DENS':
                fig, ax = plt.subplots(figsize=(6,6))
                dens = ax.pcolormesh(
                            (xMesh),
                            (yMesh),
                            ( abs(psiPlus[frame,:,:])**2 + abs(psiZero[frame,:,:])**2 + abs(psiMinus[frame,:,:])**2 ),
                            vmin=0, vmax=1 )
                fig.colorbar(dens)
            case 'SKYRME':
                fig,axs = plt.subplots(1,3,figsize=(18,6))
                spinZ = np.array( abs( psiPlus[frame,:,:] )**2 - abs( psiMinus[frame,:,:] )**2 )
                spinX = np.array(np.conj(psiPlus[frame,:,:]+psiMinus[frame,:,:])*psiZero[frame,:,:] 
                            + np.conj(psiZero[frame,:,:])*(psiPlus[frame,:,:]+psiMinus[frame,:,:]))/np.sqrt(2)
                spinY = 1j*np.array(np.conj(-psiPlus[frame,:,:]+psiMinus[frame,:,:])*psiZero[frame,:,:] 
                            + np.conj(psiZero[frame,:,:])*(psiPlus[frame,:,:]-psiMinus[frame,:,:]))/np.sqrt(2)
    
                spinVector = np.array([spinX.real, spinY.real, spinZ.real])

                xx,xy = np.gradient(spinX.real)
                yx,yy = np.gradient(spinY.real)
                zx,zy = np.gradient(spinZ.real)

                partialX = np.array([xx,yx,zx])
                partialY = np.array([xy,yy,zy])
                crossPartials = np.cross(partialX,partialY,axisa=0,axisb=0,axisc=0)
                skyrme = spinVector[0]*crossPartials[0] + spinVector[1]*crossPartials[1] + spinVector[2]*crossPartials[2]
                divergence = xx + yy
                curlZ = yx - xy
                skyrmePlot = axs[0].pcolormesh(
                                        (xMesh),
                                        (yMesh),
                                        skyrme,
                                         vmin=-0.1, vmax=0.1 )
                fig.colorbar( skyrmePlot )
                divPlot = axs[1].pcolormesh(
                                        (xMesh),
                                        (yMesh),
                                        divergence,
                                         vmin=-0.1, vmax=0.1 )
                fig.colorbar( divPlot )
                curlPlot = axs[2].pcolormesh(
                                        (xMesh),
                                        (yMesh),
                                        curlZ,
                                         vmin=-0.1, vmax=0.1 )
                fig.colorbar( curlPlot )
            
            case 'QUIVER':
                spinZ = np.array( abs( psiPlus[frame,:,:] )**2 - abs( psiMinus[frame,:,:] )**2 )
                spinX = np.array(np.conj(psiPlus[frame,:,:]+psiMinus[frame,:,:])*psiZero[frame,:,:] 
                            + np.conj(psiZero[frame,:,:])*(psiPlus[frame,:,:]+psiMinus[frame,:,:]))/np.sqrt(2)
                spinY = 1j*np.array(np.conj(-psiPlus[frame,:,:]+psiMinus[frame,:,:])*psiZero[frame,:,:] 
                            + np.conj(psiZero[frame,:,:])*(psiPlus[frame,:,:]-psiMinus[frame,:,:]))/np.sqrt(2)

                fig, ax = plt.subplots(figsize=(6, 6))
                skip = 4
                ax.quiver(xMesh[::skip, ::skip], yMesh[::skip, ::skip], 
                spinX[::skip, ::skip], spinY[::skip, ::skip], 
                spinZ[::skip, ::skip], scale=0.2, scale_units='xy', angles='xy',
                 cmap='RdBu_r')
                ax.set_title('XY projection (color: $S_z$)')
                ax.set_aspect('equal')
            case 'KINETIC':
                fig,ax = plt.subplots(1,1,figsize=(6,6))
                spinZ = np.array( abs( psiPlus[frame,:,:] )**2 - abs( psiMinus[frame,:,:] )**2 )
                spinX = np.array(np.conj(psiPlus[frame,:,:]+psiMinus[frame,:,:])*psiZero[frame,:,:] 
                            + np.conj(psiZero[frame,:,:])*(psiPlus[frame,:,:]+psiMinus[frame,:,:]))/np.sqrt(2)
                spinY = 1j*np.array(np.conj(-psiPlus[frame,:,:]+psiMinus[frame,:,:])*psiZero[frame,:,:] 
                            + np.conj(psiZero[frame,:,:])*(psiPlus[frame,:,:]-psiMinus[frame,:,:]))/np.sqrt(2)
    
                spinVector = np.array([spinX.real, spinY.real, spinZ.real])

                xx,xy = np.gradient(spinX.real)
                yx,yy = np.gradient(spinY.real)
                zx,zy = np.gradient(spinZ.real)
                kineticPlot = ax.pcolormesh(
                                        (xMesh),
                                        (yMesh),
                                        xx*xx + yx*yx + zx*zx + xy*xy + yy*yy + zy*zy,
                                         vmin=0, vmax=1 )
                fig.colorbar( kineticPlot )


        plt.savefig(frame_path)

        plt.close()
    
    ani.movieFromFrames( filmName, frames_dir )

def energyPlots( filenames ):
    magneticPotentials = []
    energies = []
    for filePath in filenames:
        file = h5py.File( filePath, 'r')
        psi = file['wavefunction']
        scalars = hdf5ReadScalars( file )

        psiPlus = psi['psi_plus'][-1,:,:]
        psiZero = psi['psi_zero'][-1,:,:]
        psiMinus = psi['psi_minus'][-1,:,:]
        
        magneticPotentials.append( scalars['lambda'] )

        plusX, plusY = np.gradient( psiPlus, scalars['dx'], scalars['dy'] )
        zeroX, zeroY = np.gradient( psiZero,scalars['dx'], scalars['dy'] )
        minusX, minusY = np.gradient( psiMinus,scalars['dx'], scalars['dy'] )

        kineticEnergy =  abs(plusX)**2 + abs(plusY)**2 + abs(zeroX)**2 + abs(zeroY)**2 + abs(minusX)**2 + abs(minusY)**2

        particleNum = abs(psiPlus)**2 + abs(psiZero)**2 + abs(psiMinus)**2

        spinZ = np.array( abs( psiPlus )**2 - abs( psiMinus )**2 )
        spinX = np.array(np.conj(psiPlus+psiMinus)*psiZero 
                                + np.conj(psiZero)*(psiPlus+psiMinus))/np.sqrt(2)
        spinY = 1j*np.array(np.conj(-psiPlus+psiMinus)*psiZero 
                                + np.conj(psiZero)*(psiPlus-psiMinus))/np.sqrt(2)
        
        magnetisation = abs(spinX)**2 + abs(spinY)**2 + abs(spinZ)**2

        energy = 0.5 * (kineticEnergy + scalars['c0'] * particleNum**2 + scalars['c2'] * magnetisation )

        power2 = 7
        # Generate grid object
        points = (2**power2, 2**power2)
        grid_spacings = (0.5,0.5)
        grid = gpe.Grid(points, grid_spacings)
        circularTrap = circularInfinitePotential( grid, 2**(power2-2) - 2*(power2-5) )

        energy[circularTrap !=0 ] = 0
        area = np.zeros_like( circularTrap )
        area[circularTrap == 0 ] = 1

        energies.append( np.sum(energy)/np.sum(area) )

    fig,ax = plt.subplots(figsize=(6,6))
    ax.scatter( 1/np.sqrt(abs(np.array(magneticPotentials))), energies )
    ax.set_xlabel(r'$\frac{1}{\sqrt{|\lambda|}}$')
    ax.set_ylabel('Energy')
    plt.show()

def energy( psi, scalars ):
    psiPlus = psi['psi_plus'][-1,:,:]
    psiZero = psi['psi_zero'][-1,:,:]
    psiMinus = psi['psi_minus'][-1,:,:]

    plusX, plusY = np.gradient( psiPlus, scalars['dx'], scalars['dy'] )
    zeroX, zeroY = np.gradient( psiZero,scalars['dx'], scalars['dy'] )
    minusX, minusY = np.gradient( psiMinus,scalars['dx'], scalars['dy'] )

    kineticEnergy =  abs(plusX)**2 + abs(plusY)**2 + abs(zeroX)**2 + abs(zeroY)**2 + abs(minusX)**2 + abs(minusY)**2

    particleNum = abs(psiPlus)**2 + abs(psiZero)**2 + abs(psiMinus)**2

    spinZ = np.array( abs( psiPlus )**2 - abs( psiMinus )**2 )
    spinX = np.array(np.conj(psiPlus+psiMinus)*psiZero 
                            + np.conj(psiZero)*(psiPlus+psiMinus))/np.sqrt(2)
    spinY = 1j*np.array(np.conj(-psiPlus+psiMinus)*psiZero 
                            + np.conj(psiZero)*(psiPlus-psiMinus))/np.sqrt(2)
    
    magnetisation = abs(spinX)**2 + abs(spinY)**2 + abs(spinZ)**2

    energy = 0.5 * (kineticEnergy + scalars['c0'] * particleNum**2 + scalars['c2'] * magnetisation )

    area = np.sum( abs(psiPlus)**2 + abs(psiZero)**2 + abs(psiMinus)**2)

    return np.sum(energy)/area

def angularMomentum( psi, scalars ):
    # Need to remove the boundary i think. as we may get some contribution from that.
    psiPlus = psi['psi_plus'][-1,:,:]
    psiZero = psi['psi_zero'][-1,:,:]
    psiMinus = psi['psi_minus'][-1,:,:]

    power2 = np.log2(scalars['nx'])
    radius = (2**(power2-2) - 2*(power2-5) - 1) * 2 * scalars['dx']

    xs = np.arange( -scalars['nx']//2, scalars['nx']//2 ) * scalars['dx']   
    ys = np.arange( -scalars['ny']//2, scalars['ny']//2 ) * scalars['dy']   
    xMesh, yMesh = np.meshgrid( xs, ys, indexing='ij' )
    rMesh = np.sqrt(xMesh**2 + yMesh**2)

    mask = np.zeros_like(rMesh)
    mask[rMesh<=radius] = 1

    plusX, plusY = np.gradient( psiPlus, scalars['dx'], scalars['dy'] )
    zeroX, zeroY = np.gradient( psiZero, scalars['dx'], scalars['dy'] )
    minusX, minusY = np.gradient( psiMinus, scalars['dx'], scalars['dy'] )

    plusPhi = xMesh * plusY - yMesh * plusX
    zeroPhi = xMesh * zeroY - yMesh * zeroX
    minusPhi = xMesh * minusY - yMesh * minusX

    area = np.sum( (abs(psiPlus)**2 + abs(psiZero)**2 + abs(psiMinus)**2) * mask )
    angMom = (np.conj(psiPlus)*plusPhi + np.conj(psiZero)*zeroPhi + np.conj(psiMinus)*minusPhi ).imag * mask
    return np.sum( angMom ) / area

def magnetisationZ( psi, scalars ):
    psiPlus = psi['psi_plus'][-1,:,:]
    psiZero = psi['psi_zero'][-1,:,:]
    psiMinus = psi['psi_minus'][-1,:,:]

    power2 = np.log2(scalars['nx'])
    radius = (2**(power2-2) - 2*(power2-5) - 1) * 2 * scalars['dx']

    xs = np.arange( -scalars['nx']//2, scalars['nx']//2 ) * scalars['dx']   
    ys = np.arange( -scalars['ny']//2, scalars['ny']//2 ) * scalars['dy']   
    xMesh, yMesh = np.meshgrid( xs, ys, indexing='ij' )
    rMesh = np.sqrt(xMesh**2 + yMesh**2)

    mask = np.zeros_like(rMesh)
    mask[rMesh<=radius] = 1

    area = np.sum( (abs(psiPlus)**2 + abs(psiZero)**2 + abs(psiMinus)**2) * mask )
    magZ = (abs(psiPlus)**2 - abs(psiMinus)**2) * mask
    return np.sum(magZ) / area

def angularMomentumFilename( filePath ):
    file = h5py.File( filePath, 'r')
    psi = file['wavefunction']
    scalars = hdf5ReadScalars( file )
    print( angularMomentum( psi, scalars ) )


def valuesByFilename( filePath ):
    file = h5py.File( filePath, 'r')
    psi = file['wavefunction']
    scalars = hdf5ReadScalars( file )
    mag = magnetisationZ( psi, scalars )
    angularMom = angularMomentum( psi, scalars )
    ene = energy( psi, scalars )
    return ( mag, angularMom, ene )


def plotEnergyByFileType(planarFolder, linearFiles):

    # ── Extract data ──────────────────────────────────────────────────────────
    def extract(files):
        mags, angMoms, energies = [], [], []
        for file in files:
            values = valuesByFilename(file)
            mags.append(values[0])
            angMoms.append(values[1])
            energies.append(values[2])
        return np.array([mags, angMoms, energies]).T  # shape (N, 3)
    
    planarFiles = os.scandir( planarFolder )

    points1 = extract(planarFiles)   # → best-fit PLANE
    points2 = extract(linearFiles)   # → best-fit LINE

    # ── SVD helper ────────────────────────────────────────────────────────────
    def svd_fit(points):
        centroid = points.mean(axis=0)
        _, _, Vt = np.linalg.svd(points - centroid)
        return centroid, Vt

    c1, Vt1 = svd_fit(points1)
    c2, Vt2 = svd_fit(points2)

    # Plane: normal is last row of Vt1; in-plane axes are first two rows
    plane_u, plane_v = Vt1[0], Vt1[1]

    # Line: direction is first row of Vt2
    line_dir = Vt2[0]

    # ── Build plane geometry ──────────────────────────────────────────────────
    spread = 2.0
    s = np.linspace(-spread, spread, 30)
    r = np.linspace(-spread, spread, 30)
    S, R = np.meshgrid(s, r)
    plane_pts = c1 + S[..., None] * plane_u + R[..., None] * plane_v

    # ── Build line geometry ───────────────────────────────────────────────────
    t = np.linspace(-spread, spread, 200)
    line_pts = c2 + np.outer(t, line_dir)

    # ── Intersection: closest point between line and plane ───────────────────
    # Plane equation: normal · (P - c1) = 0
    # Line:           P(t) = c2 + t * line_dir
    # Solve for t:    t = normal · (c1 - c2) / (normal · line_dir)
    normal = Vt1[-1]
    denom = np.dot(normal, line_dir)

    if abs(denom) > 1e-10:                          # line not parallel to plane
        t_intersect = np.dot(normal, c1 - c2) / denom
        intersection = c2 + t_intersect * line_dir
        has_intersection = True
        print(f"Intersection point: mag={intersection[0]:.4f}, "
              f"angMom={intersection[1]:.4f}, energy={intersection[2]:.4f}")
    else:
        has_intersection = False
        print("Line is parallel to plane — no single intersection point.")

    # ── Plot ──────────────────────────────────────────────────────────────────
    fig = plt.figure(figsize=(10, 7))
    ax = fig.add_subplot(111, projection='3d')

    

    # Planar dataset → best-fit plane
    ax.scatter(*points1.T, color='steelblue', s=25, alpha=0.7, label='Planar data')
    # ax.plot_surface(plane_pts[..., 0], plane_pts[..., 1], plane_pts[..., 2],
    #                 alpha=0.25, color='steelblue', edgecolor='none')

    # Linear dataset → best-fit line
    ax.scatter(*points2.T, color='coral', s=25, alpha=0.7, label='Linear data')
    # ax.plot(*line_pts.T, color='coral', linewidth=2.5, label='Best-fit line')

    # Intersection point
    # if has_intersection:
    #     ax.scatter(*intersection, color='gold', s=120, zorder=10,
    #                edgecolors='black', linewidths=0.8, label='Intersection')
        
    ax.set_xlim( -1,-0.8 )
    ax.set_ylim( 1.5, 2)
    ax.set_zlim(9.78,9.82)
    ax.set_xlabel('Magnetisation')
    ax.set_ylabel('Angular Momentum')
    ax.set_zlabel('Energy')
    ax.set_title('Best-Fit Plane vs Line — Intersection Search')
    ax.legend()

    plt.tight_layout()
    plt.show()
    plt.cla()
    
def plotMagByFileType(planarFolder, linearFiles):

    # ── Extract data ──────────────────────────────────────────────────────────
    def extract(files):
        mags, angMoms = [], []
        for file in files:
            values = valuesByFilename(file)
            mags.append(values[0])
            angMoms.append(values[1])
        return np.array([mags, angMoms]).T  # shape (N, 2)
    
    planarFiles = os.scandir( planarFolder )

    points1 = extract(planarFiles)   # → best-fit PLANE
    points2 = extract(linearFiles)   # → best-fit LINE

    # ── Plot ──────────────────────────────────────────────────────────────────
    fig = plt.figure(figsize=(10, 5))
    ax = fig.add_subplot()

    

    # Planar dataset → best-fit plane
    ax.scatter( *points1.T )

    # Linear dataset → best-fit line
    ax.scatter(*points2.T)

    mags = np.linspace( -1, -0.8, 100 )
    ax.plot( mags, -2* mags)
    ax.plot( mags, 1-mags)
    
        
    ax.set_xlim( -1,-0.8 )
    ax.set_ylim( 1.5, 2)
    ax.set_xlabel('Magnetisation')
    ax.set_ylabel('Angular Momentum')
    ax.legend(['PCV Pair', 'Skyrmion'])

    plt.tight_layout()
    plt.show()
    plt.cla()


def renormalisedMagnetisation( psi, scalars ):
    psiPlus = psi['psi_plus'][()]
    psiZero = psi['psi_zero'][()]
    psiMinus = psi['psi_minus'][()]

    density = abs(psiPlus)**2+abs(psiZero)**2+abs(psiMinus)**2
    validMask = density > 1e-2

    fz = abs(psiPlus)**2 - abs(psiMinus)**2
    # We want to integrate fz+1 over the entire domain where there is fluid (ignoring the trap)
    dxdy = scalars['dx'] * scalars['dy']
    total = np.sum((fz+1)*dxdy, where=validMask, axis=(1,2))
    area = validMask.sum(axis=(1, 2)) * dxdy
    print( area )
    print( total/area)
    return total

def renormalisedMagnetisationByFile( filePath ):
    file = h5py.File( filePath, 'r')
    psi = file['wavefunction']
    scalars = hdf5ReadScalars( file )
    return renormalisedMagnetisation( psi, scalars )

def main(fileName, distance, radius):

    power2 = 8
    # Generate grid object
    points = (2**power2, 2**power2)
    grid_spacings = (0.5,0.5)
    grid = gpe.Grid(points, grid_spacings)
    trapRadii = ( 2**(power2-2) - 2**(power2-5) ) * grid_spacings[0]*2

    # trap = infinitePotential( grid, 2**(power2-1) - 2 * (power2-5), 2**(power2-1) - 2 * (power2-5) )
    circularTrap = circularInfinitePotential( grid, trapRadii, value=100 )
    # Condensate parameters
    params = {
        "c0": 20, # 1 is about right for lithium while 108 is for rubidium
        "c2": -0.5,
        "trap": circularTrap,
        # Time params
        "dt": (1) * 1e-2,
        "nt": 1000,
        "t":0,
        "q":0,
        'n0':1,
        'nx':points[0],
        'ny':points[1],
        'dx':grid_spacings[0],
        'dy':grid_spacings[1],
        'frameRate': 1
    }

    # psi = skyrmionInitial( grid, (distance/2,0), (-distance/2,0), radius, winding=1 )
    psi = singleSkyrmion( grid, (0,0), radius, charge=1 )
    psi = z2Object( grid, (0,0), radius )
    # psi = vortexPairInitial( grid, (distance/2,0), (-distance/2,0), radius=radius )
    # psi = gpe.SpinOneWavefunction(grid)
    # mag = 0.8
    # psi.set_wavefunction(np.sqrt(0.5+mag/2), 0, np.sqrt(0.5-mag/2) )

    # psi.set_wavefunction(0,1,0)

    psi.add_noise("all", 0.0, 1e-4)
    psi.plus_component[params['trap'] != 0] = 0 
    psi.zero_component[params['trap'] != 0] = 0
    psi.minus_component[params['trap'] != 0] = 0

    psi._update_atom_numbers()

    start_time = time.time()

    spinors, (mu, lam) = getData( grid, params, Spinor( psi.plus_component, psi.zero_component, psi.minus_component ), tolerance=1e-8 )
    params.update({'mu':mu, 'lambda': lam })

    

    # magFilm( spinors, params, 'initialSkyrme/dualSkyrmionImagTimeExtraMag.mp4', 'frames', frameRate=params['frameRate'] )

        # radialFilm( spinors, params, 'initialSkyrme/imagTanhRad.mp4', 'frames')

    filePath = 'dataSpin1' # dataInitialSkyrme for skyrme things
    os.makedirs(filePath, exist_ok=True )

    extractStructure( spinors, params, filePath + f'/{fileName}', frameRate=params['frameRate'] )

    # getRelaxation( grid, params, Spinor( psi.plus_component, psi.zero_component, psi.minus_component ), fileName, filePath )

    print(f'Evolution of {params["nt"]} steps took {time.time() - start_time}!')
    

if __name__ == '__main__':
    radius = 4
    distance = 20
    # name = f'pcvD={distance}R={radius}'
    name = f'singleSkyrmionR={radius}'
    # name = f'skyrmionPairD={distance}R={radius}TRIAL'
    # name = 'spin1BAMag'
    # name = 'distance20'
    fileName = name + '.hdf5'
    # main( fileName, distance, radius )
    plotStructureFromFile('dataInitialSkyrme/singleSkyrmionR=4.hdf5')
    # plotSpeedComparison('dataInitialSkyrme/'+fileName)
    # plot_skyrmion([f'dataInitialSkyrme/{name}.hdf5', f'dataInitialSkyrme/{name}Rotated.hdf5'])

    # createFilmFromFile( f'dataSpin1/{name}.hdf5', f'initialSkyrme/{name}AllComp.mp4', 'frames', 'ALL_COMP' )

    skyrmeString = f'dataInitialSkyrme/singleSkyrmionR={radius}.hdf5'
    # pcvString = 'dataInitialSkyrme/pcvD={distance}R={radius}.hdf5'
    # print( valuesByFilename( f'pcvPair/D=20R=1.hdf5' )
    # plotEnergyByFileType('/Users/pny24snu/Documents/GitHub/pcvPair',[ skyrmeString.format(radius=i) for i in range(2,11) ])
    # plotMagByFileType('/Users/pny24snu/Documents/GitHub/pcvPair',[ f'dataInitialSkyrme/singleSkyrmionR={i}.hdf5' for i in range(2,11) ])
    # print( renormalisedMagnetisationByFile(skyrmeString) )
