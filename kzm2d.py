import time
import os
os.environ["IMAGEIO_FFMPEG_EXE"] = "/Applications/ffmpeg"
import h5py

try:
    import cupy as cp  # type: ignore
    cupyImport = True
except ImportError:
   import numpy as cp
   cupyImport = False

from pygpe.shared.utils import handle_array
from pygpe.shared.vortices import add_dipole_pair
import matplotlib.pyplot as plt
import matplotlib as mpl
from mpl_toolkits.axes_grid1.inset_locator import inset_axes

import pygpe.spinone as gpe
import correlation as corr
import animation as ani


######################################################Data helper functions###################################################################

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

def countRegions( waveFunc, scalars, orderFunc, frame:int, threshold=0.7, takePicture=False ) -> int:
    
    def mask( coord, scalars ):
        ( x, y ) = coord
        nx = scalars["nx"]
        ny = scalars["ny"]
        return [((x-1) % nx,y),((x+1) % nx,y),(x,(y-1) % ny),(x,(y+1) % ny)]
    

    orderParam = orderFunc( waveFunc, frame )
    regions = set( map( lambda x: tuple(x), handle_array( cp.argwhere( abs( orderParam ) > threshold ) ) ) )
    if takePicture:
        coords = cp.array(list(regions))
    
        # Extract x and y coordinates
        x = ( coords[:, 0] - scalars['nx']/2 )* scalars['dx'] 
        y = ( coords[:, 1] - scalars['ny']/2 )* scalars['dy']

        return x, y
    count = 0
    while len( regions ) > 0:
        startCoord = regions.pop()
        regions.add( startCoord )
        currentRegion = { startCoord }
        foundCoords = set()
        while len( currentRegion ) > 0:
            currentCoord = currentRegion.pop()
            foundCoords.add( currentCoord )
            regions.remove( currentCoord )
            for item in mask( currentCoord, scalars ):
                if item in regions and item not in currentRegion:
                    currentRegion.add( item )
        if len( foundCoords ) > 100:
            count += 1
    return count
        

def domainSize( radii, correlator, transitionIndex ):
    domainsize = []
    for i in range( correlator.shape[0] ):
        if i < transitionIndex:
            domainsize.append(cp.nan)
            continue
        try:
            domainsize.append( radii[ corr.firstZero( correlator[i,:] ) ] )
        except ValueError:
            return cp.array(domainsize)
    return cp.array(domainsize)



######################################################Initial conditions###################################################################

def phaseBoundary( grid, params ):
    psi = gpe.SpinOneWavefunction( grid )
    shape = grid.shape
    phaseWidth = shape[0] // 2
    phaseHeight = shape[1]
    upPhase = cp.concatenate( ( cp.zeros( ( phaseWidth, phaseHeight ), dtype="complex128" ), cp.ones( ( phaseWidth, phaseHeight ), dtype="complex128" ) ) ) * cp.sqrt( params[ "n0" ] )
    downPhase = cp.concatenate( ( cp.ones( ( phaseWidth, phaseHeight ), dtype="complex128" ), cp.zeros( ( phaseWidth, phaseHeight ), dtype="complex128" ) ) ) * cp.sqrt( params[ "n0" ] )
    psi.set_wavefunction(plus_component=upPhase, minus_component=downPhase)
    return psi 

def vortexBoundaryPair( grid, params, threshold ):
    psi = phaseBoundary( grid, params )
    phase = add_dipole_pair( grid, threshold )
    psi.apply_phase( phase, [ "plus", "minus"] )
    psi.add_noise( "all", 0, 1e-4 )
    return psi


######################################################Data generation and visualisation###################################################################

def getData( psi:gpe.SpinOneWavefunction, params:dict, fileName:str, dataPath:str ) -> None:
    data = gpe.DataManager(fileName, dataPath, psi, params)
    for i in range(params["nt"]):

        if i % params["frameRate"] == 0:  # Save wavefunction data and create a frame
            data.save_wavefunction(psi)
            print( round( params["t"] ) )
        

        # Evolve wavefunction
        gpe.step_wavefunction(psi, params)

        params["t"] += params["dt"]  # Increment time count

        if params["dq"] < 0:
            params["q"] = ( params["Q_0"] - ( params["t"].real / params["tau_q"] ) ) * abs( params["c2"] ) * params["n0"]
            if params["t"] >= params["tau_q"] * 5:
                params["dq"] = 0



def chartCorrelator( psi, scalars, fileName, scale = False ) -> None:
    zeroTime = 0 # int( scalars["tau_q"] / ( scalars["dt"] * scalars['frameRate'] ) )
    freezingTime = 10 #int( cp.sqrt( scalars["tau_q"] ) )
    correlation = corr.correlatorFM( psi, scalars )
    (xs, averageCorrelation ) = corr.radialAverage( correlation, scalars )
    times = list( filter( lambda x: x < averageCorrelation.shape[ 1 ], [ zeroTime + i for i in range( 0, 6 * freezingTime, freezingTime // 3 ) ] ) )
    firstZeroValues = []
    for t in times:
        if scale:
            endpoint = min( enumerate( averageCorrelation[ :,t ] ), key=lambda x: x[ 1 ] )[ 0 ]
            try:
                firstZero = corr.firstZero( averageCorrelation[ :, t ], endpoint )
                divider = xs[ firstZero ]
            except AssertionError:
                divider = 1
            firstZeroValues.append( divider )
            plt.plot( handle_array( xs / divider ), handle_array( averageCorrelation / averageCorrelation[0,:] )[:,t] )
            plt.xlim( 0, 6 )
            plt.xlabel('Radial Distance x/L(t)')
        else:
            plt.plot( handle_array( xs ), handle_array( averageCorrelation[:,t] ) )
            plt.xlabel('Radial distance x')
    
    
    plt.ylabel('Correlation')
    plt.legend( [ 't= ' + str( ( t - zeroTime ) * ( scalars["dt"] * scalars["frameRate"] ) )  for t in times ] )
    plt.title('Correlation vs normalised radius\nTime since transition: ' + ani.prettyString(scalars, ['Q_0','tau_q', 'p'] ) )
    plt.show()
    # plt.savefig( fileName )
    plt.cla()
    if scale:
        mindex = min( enumerate( firstZeroValues ), key = lambda x: x[1] )[0] + 1
        xs = cp.array( [ ( t - zeroTime ) * ( scalars["dt"] * scalars["frameRate"] ) for t in times[mindex:] ] )
        plt.loglog( xs, firstZeroValues[mindex:] )
        ( b, m ) = corr.bestFitLine( cp.log10(xs), cp.log10(firstZeroValues[mindex:]) )
        plt.loglog( xs, ( 10 ** b ) * ( xs ** m ) )
        plt.legend([ 'data', f'b={b}, m={m}' ])
        plt.ylabel('L(t)')
        plt.xlabel('t - tau')
        plt.title('L(t) vs time since transition')
        plt.show()
        plt.cla()


def chartAtomNumber( psi, scalars, fileName ) -> None:
    zeroTime = scalars["tau_q"]
    times =  cp.linspace( 0, scalars["nt"] * scalars["dt"], scalars["nt"] // scalars["frameRate"] ) 
    analytic = ( scalars["Q_0"] - ( times ) / scalars["tau_q"] ) / 4 + 0.5
    normalisedTimes = list( filter( lambda x: x < 1, ( times - zeroTime ) / scalars["tau_q"] ) )
    plt.plot( normalisedTimes,  analytic[:len(normalisedTimes)] )
    shape = psi["psi_zero"][()].shape
    normalisedNumberDensity = cp.sum( abs( psi["psi_zero"][()] ) ** 2, axis=( 0, 1 ) )[:len(normalisedTimes)] / ( shape[0] * shape[1] )
    plt.plot( normalisedTimes, normalisedNumberDensity )
    plt.xlabel( 't/tau_Q' )
    plt.ylabel( '0-Comp atom No.' )
    plt.title( 'Atom Number' )
    plt.legend(['Analytic', f'tau_q={scalars["tau_q"]}'])
    plt.show()
    plt.cla()
    
def countDomains( psi, scalars, givenFrame, threshold=0.7, takePicture=False ):

    def magnetisation( waveFunc, frame ):
        return cp.array( abs( waveFunc["psi_plus"][ :, :, frame ] ) ** 2 - abs( waveFunc["psi_minus"][ :, :, frame ] ) ** 2 )
    
    # Need to find the frame at which the transition has just occured so that we can count domains
    # This should occur approximatly 1 freezing time after the zeroTime.
    return countRegions( psi, scalars, magnetisation, givenFrame, threshold=threshold, takePicture=takePicture )

def maxDomains( psi, scalars ):
    totalFrames = int( scalars["nt"] / scalars['frameRate'] )
    currMax = 0
    for frame in range( totalFrames ):
        domains = countDomains( psi, scalars, givenFrame=frame )
        if currMax > domains:
            # The global maxima is reached monotonically
            return currMax
        currMax = domains

def plotCoursening( psi, scalars, threshold ):
    totalFrames = int( scalars["nt"] / scalars['frameRate'] )
    
    domains = []
    flag = False
    for frame in range( totalFrames ):
        domains.append( countDomains( psi, scalars, givenFrame=frame ) )
        if domains[ -1 ] > threshold:
            flag = True
        if flag == True and domains[ -1 ] < threshold:
            break

    times = cp.linspace( 0, ( scalars["nt"] * scalars["dt"] ), totalFrames )[:len(domains)]
    transitionStartIndex = domains.index( next( filter( lambda x: x != 0, domains ) ) )
    print( transitionStartIndex )
    xs = times[transitionStartIndex:] - scalars["tau_q"]
    plt.loglog( xs, domains[transitionStartIndex:], base=10 )
    plt.title('Coursening')
    plt.xlabel('Time')
    plt.ylabel('Domains')
    bestFitCoeffs = corr.bestFitLine( cp.log10( xs ), cp.log10( domains[transitionStartIndex:] ))
    b, m = bestFitCoeffs
    plt.loglog( xs, ( 10 ** b ) * ( xs ** m )  )
    plt.legend( ['data', f'best fit b={b}, m={m}'] )
    plt.show()

def correlatorFM( psi:gpe.SpinOneWavefunction, scalars:dict ) -> cp.ndarray:
    # This is an integral for calculating the product of magnetisation over a given domain
    nx = scalars["nx"]
    ny = scalars["ny"]
    plusComp = cp.array( psi['psi_plus'][()] )
    minusComp = cp.array( psi['psi_minus'][()] )
    magnetisation = abs( plusComp ) ** 2 - abs( minusComp ) ** 2
    magFFT = cp.fft.fft2( magnetisation, axes=(0,1) )
    autoCorrelation = cp.fft.ifft2( abs( magFFT ) ** 2, axes=(0,1) ).real
    return autoCorrelation / ( nx * ny )

######################################################Main###################################################################



def main( recalculate:bool=False ):
	
    # tau_q = int( os.environ.get('SLURM_ARRAY_TASK_ID') ) ** 2
    tau_q = 3600
    # Generate grid object
    points = (512,512)
    grid_spacings = (0.5,0.5)
    grid = gpe.Grid(points, grid_spacings)


    # Condensate parameters
    params = {
        "c0": 1.085,
        "c2": -0.5,
        "p": 0,
        "q": 1.5,
        "trap": 0.0,
        "n0": 1,
        # Time params
        "dt": (1) * 1e-2,
        "dq": -1,
        "nt": 2_000_000,
        "t": 0,
        "tau_q":tau_q,
        "frameRate": 1000,
        "Q_0" : 3.0,
        'qSpace': 0
    }

    # Generate wavefunction object, set initial state and add noise
    psi = gpe.SpinOneWavefunction(grid)
    psi.set_ground_state("polar", params)
    psi.add_noise("all", 0.0, 1e-4)

    psi.fft()  # Ensures k-space wavefunction components are up-to-date before evolution
    start_time = time.time()

    
    # targetDirectory = "../scratch"
    # fileName = 'kzm_2d_t_'+ str(tau_q) +'.hdf5'
    # filePath = f"./{targetDirectory}/" + fileName

    targetDirectory = "data"
    fileName = 'kzm_2d_polar_3600.hdf5'
    filePath = './data/' + fileName

    if not os.path.exists( filePath ) or recalculate:
        getData( psi, params, fileName, targetDirectory )
        print(f'Evolution of {params["nt"]} steps took {time.time() - start_time}!')

    # file = h5py.File( filePath, "r" )
    # scalars = hdf5ReadScalars( file )
    # waveFunc = file[ "wavefunction" ]
    # ani.createFrames( waveFunc, scalars, 'frames', 'GRAD_DENS', ['tau_q'], gridSpacing=grid_spacings[0] )
    
    # if not cupyImport:
    #     chartName = 'correlators/kzm_correlator_instantDebug.png'
    #     chartCorrelator( waveFunc, scalars, chartName, True )

    # chartAtomNumber( waveFunc, scalars, 'potato' )

    # print( countDomains( waveFunc, scalars ) )
    # print( maxDomains( waveFunc, scalars ) )
    # plotCoursening( waveFunc, scalars, 10 )

    # with open( f'./dataFiles/domains{tau_q}.txt', 'a' ) as file:
    #     file.write('\n')
    #     file.write( str( countDomains( waveFunc, scalars ) ) )

if __name__ == "__main__":
    # main()

    file =  h5py.File( './data/kzm_2d_t_400.hdf5', 'r')
    wavefunc = file['wavefunction']
    scalars = hdf5ReadScalars( file )
    circles = corr.createCircles( ( scalars['nx'], scalars['ny'] ), stepsize=1, threshold=256 )

    correlations = []
    domains = []
    os.makedirs('frames', exist_ok=True)
    for frame in range(scalars["nt"]//scalars["frameRate"]):
        # ani.allComponentFrame( wavefuncPolar, scalars, frame, 'frames' )
        # ani.allArgsFrame( wavefunc, scalars, frame, 'frames')
        # ani.takeFrame( wavefuncPolar, scalars, 'frames', frame, 'MAG','')
        domains.append( countDomains( wavefunc, scalars, frame ) )
        pass
    # ani.movieFromFrames( 'testVideos/kzm3600PolarAllArgs.mp4', 'frames' )


    plt.plot(cp.linspace(0, scalars['dt']*scalars['nt'], scalars['nt']//scalars['frameRate']), scalars['nx']*scalars['dx']/cp.sqrt(domains) )
    plt.show()


    
    
    # file1 = h5py.File( './data/kzm_2d_t_400.hdf5', 'r')
    # file2 = h5py.File( './data/kzm_2d_t_900.hdf5', 'r')
    # file3 = h5py.File( './data/kzm_2d_t_1600.hdf5', 'r')
    # file4 = h5py.File( './data/kzm_2d_t_2500.hdf5', 'r')
    

    # waveFunc400 = file1['wavefunction']
    # waveFunc900 = file2['wavefunction']
    # waveFunc1600 = file3['wavefunction']
    # waveFunc2500 = file4['wavefunction']

    # scalars = hdf5ReadScalars( file1 )
    
    # xs = cp.arange( -scalars['nx']//2, scalars['nx']//2 ) * scalars['dx']   
    # ys = cp.arange( -scalars['ny']//2, scalars['ny']//2 ) * scalars['dy']   

    # xMesh, yMesh = cp.meshgrid( xs, ys, indexing='ij' )

    # # We want frames with index 0, 61, 305 and 599 for both the above wavefunctions
    # fig, axs = plt.subplots(nrows=3,ncols=2, figsize=(8,9))
    # for position, frame in enumerate( [61,305,599] ):
    #     mag = axs[position][0].pcolormesh(
    #             handle_array( xMesh ),
    #             handle_array( yMesh ),
    #             ( cp.angle( waveFunc400["psi_plus"][ :, :, frame ] ) - cp.angle( waveFunc400["psi_plus"][0,0,frame])) % (2*cp.pi), 
    #             vmin=0, vmax=2*cp.pi, cmap='jet' )
    #     axs[position][0].set_aspect('equal')
    #     mag = axs[position][1].pcolormesh(
    #             handle_array( xMesh ),
    #             handle_array( yMesh ),
    #             ( cp.angle( waveFunc2500["psi_plus"][ :, :, frame ] ) - cp.angle( waveFunc2500["psi_plus"][0,0,frame])) % (2*cp.pi), 
    #             vmin=0, vmax=2*cp.pi, cmap='jet' )
    #     axs[position][1].set_aspect('equal')
        
    # for position in range(3):
    #     axs[position][0].axes.get_yaxis().set_visible(False)
    #     axs[position][0].axes.get_xaxis().set_visible(False)
    #     axs[position][1].axes.get_yaxis().set_visible(False)
    #     axs[position][1].axes.get_xaxis().set_visible(False)
    
    # col_labels = [r'$\tau_Q=400t_s$', r'$\tau_Q=2500t_s$']
    # axs[0][0].set_title(col_labels[0], fontsize=16, fontweight='bold', loc='left')
    # axs[0][1].set_title(col_labels[1], fontsize=16, fontweight='bold', loc='left')

    # plt.tight_layout(rect=[0, 0, 0.85, 1])
    # # fig.subplots_adjust(left=0.1)
    # cbar_ax = fig.add_axes([0.85, 0.1, 0.05, 0.8])
    # cbar = fig.colorbar(mag, cax=cbar_ax)
    # cbar.ax.tick_params(labelsize=14, width=1.5, length=6)
    # plt.show()
    # # plt.savefig( './transitionPictures.png' )
    # plt.cla()



    # mpl.rcdefaults()  # Reset all rcParams to default
    # plt.style.use('default')  # Use default style
    # plt.rcParams['axes.grid'] = False
    # fig, axs = plt.subplots( nrows=3, ncols=2, figsize=(12, 18) )
    # for index, threshold in enumerate( [0.6,0.7,0.75] ):
    #     x, y = countDomains( waveFunc400, scalars, 61, threshold=threshold, takePicture=True )
    #     print( f'{threshold}: {countDomains(waveFunc400, scalars, 61, threshold=threshold)}')
        
    #     axs[index][0].set_facecolor('blue')
    #     # Plot the points
    #     axs[index][0].scatter( x, y, c='white', s=1, marker='.')

    #     # Set aspect ratio to be equal
    #     axs[index][0].set_aspect('equal')
    #     axs[index][0].set_xlim(min(x), max(x))
    #     axs[index][0].set_ylim(min(y), max(y))
    #     axs[index][0].grid(False)
    #     axs[index][0].axes.get_yaxis().set_visible(False)
    #     axs[index][0].axes.get_xaxis().set_visible(False)

    #     x, y = countDomains( waveFunc400, scalars, 305, threshold=threshold, takePicture=True )
    #     print( f'{threshold}: {countDomains(waveFunc400, scalars, 305, threshold=threshold)}')
    #     axs[index][1].set_facecolor('blue')
    #     # Plot the points
    #     axs[index][1].scatter(x, y, c='white', s=1, marker='.')
    #     # Set aspect ratio to be equal
    #     axs[index][1].set_aspect('equal')
    #     axs[index][1].set_xlim(min(x), max(x))
    #     axs[index][1].set_ylim(min(y), max(y))
    #     axs[index][1].grid(False)
    #     axs[index][1].axes.get_yaxis().set_visible(False)
    #     axs[index][1].axes.get_xaxis().set_visible(False)

    # labels = ['a)','b)','c)','d)','e)','f)']
    # for index, ax in enumerate(axs.flat):
    #     ax.annotate(labels[index], xy=(0, 1), xytext=(-20, 10), 
    #             xycoords='axes fraction', textcoords='offset points',
    #             fontsize=16, fontweight='bold', ha='left', va='bottom')

    # plt.tight_layout()
    # # plt.show()
    # # plt.savefig(f'./pointAlgorithm.png' )
    # plt.savefig('./pointAlgorithm.png', facecolor='white', edgecolor='none', 
    #         bbox_inches='tight', dpi=300)


    # mpl.rcdefaults()  # Reset all rcParams to default
    # plt.style.use('default')  # Use default style
    # plt.rcParams['axes.grid'] = False
    # fig, axs = plt.subplots( nrows=2, ncols=2, figsize=(8, 8) )
    # threshold = 0.7
    
    # x, y = countDomains( waveFunc400, scalars, 61, threshold=threshold, takePicture=True )
    # print( f'{threshold}: {countDomains(waveFunc400, scalars, 61, threshold=threshold)}')
    
    # axs[0][0].set_facecolor('blue')
    # # Plot the points
    # axs[0][0].scatter( x, y, c='white', s=1, marker='.')

    # # Set aspect ratio to be equal
    # axs[0][0].set_aspect('equal')
    # axs[0][0].set_xlim(min(x), max(x))
    # axs[0][0].set_ylim(min(y), max(y))
    # axs[0][0].grid(False)
    # axs[0][0].axes.get_yaxis().set_visible(False)
    # axs[0][0].axes.get_xaxis().set_visible(False)

    # x, y = countDomains( waveFunc400, scalars, 65, threshold=threshold, takePicture=True )
    # print( f'{threshold}: {countDomains(waveFunc400, scalars, 65, threshold=threshold)}')
    # axs[0][1].set_facecolor('blue')
    # # Plot the points
    # axs[0][1].scatter(x, y, c='white', s=1, marker='.')
    # # Set aspect ratio to be equal
    # axs[0][1].set_aspect('equal')
    # axs[0][1].set_xlim(min(x), max(x))
    # axs[0][1].set_ylim(min(y), max(y))
    # axs[0][1].grid(False)
    # axs[0][1].axes.get_yaxis().set_visible(False)
    # axs[0][1].axes.get_xaxis().set_visible(False)

    # x, y = countDomains( waveFunc400, scalars, 140, threshold=threshold, takePicture=True )
    # print( f'{threshold}: {countDomains(waveFunc400, scalars, 140, threshold=threshold)}')
    # axs[1][0].set_facecolor('blue')
    # # Plot the points
    # axs[1][0].scatter(x, y, c='white', s=1, marker='.')
    # # Set aspect ratio to be equal
    # axs[1][0].set_aspect('equal')
    # axs[1][0].set_xlim(min(x), max(x))
    # axs[1][0].set_ylim(min(y), max(y))
    # axs[1][0].grid(False)
    # axs[1][0].axes.get_yaxis().set_visible(False)
    # axs[1][0].axes.get_xaxis().set_visible(False)

    # x, y = countDomains( waveFunc400, scalars, 305, threshold=threshold, takePicture=True )
    # print( f'{threshold}: {countDomains(waveFunc400, scalars, 305, threshold=threshold)}')
    # axs[1][1].set_facecolor('blue')
    # # Plot the points
    # axs[1][1].scatter(x, y, c='white', s=1, marker='.')
    # # Set aspect ratio to be equal
    # axs[1][1].set_aspect('equal')
    # axs[1][1].set_xlim(min(x), max(x))
    # axs[1][1].set_ylim(min(y), max(y))
    # axs[1][1].grid(False)
    # axs[1][1].axes.get_yaxis().set_visible(False)
    # axs[1][1].axes.get_xaxis().set_visible(False)

    # labels = ['a)','b)','c)','d)']
    # for index, ax in enumerate(axs.flat):
    #     ax.annotate(labels[index], xy=(0, 1), xytext=(-20, 10), 
    #             xycoords='axes fraction', textcoords='offset points',
    #             fontsize=16, fontweight='bold', ha='left', va='bottom')

    # plt.tight_layout()
    # # plt.show()
    # # plt.savefig(f'./pointAlgorithm.png' )
    # plt.savefig('./pointAlgorithmOverTime.png', facecolor='white', edgecolor='none', 
    #         bbox_inches='tight', dpi=300)



    # fig, ax = plt.subplots()
    # area = scalars['nx'] * scalars['ny']

    # densities1 = corr.componentDensity( waveFunc400, 'psi_zero' )  / area  
    # times1 = cp.linspace( -1, (scalars['nt'] * scalars['dt'] )/400 - 1, scalars['nt']//scalars['frameRate'] )
    # plt.plot( times1[:100], densities1[:100] )

    # densities2 = corr.componentDensity( waveFunc900, 'psi_zero' )  / area  
    # times2 = cp.linspace( -1, (scalars['nt'] * scalars['dt'] )/900 - 1, scalars['nt']//scalars['frameRate'] )
    # plt.plot( times2[:200], densities2[:200] )

    # densities3 = corr.componentDensity( waveFunc1600, 'psi_zero' )  / area  
    # times3 = cp.linspace( -1, (scalars['nt'] * scalars['dt'] )/1600 - 1, scalars['nt']//scalars['frameRate'] )
    # plt.plot( times3[:300], densities3[:300] )

    # densities4 = corr.componentDensity( waveFunc2500, 'psi_zero' ) / area   
    # times4 = cp.linspace( -1, (scalars['nt'] * scalars['dt'] )/2500 - 1, scalars['nt']//scalars['frameRate'] )
    # plt.plot( times4[:500], densities4[:500] )

    # ax.set_xlabel(r'$t/\tau_Q$', fontsize=16)
    # ax.set_ylabel(r'$N_0/N$', fontsize=16)
    # ax.legend([r'$\tau_Q=400$', r'$\tau_Q=900$', r'$\tau_Q=1600$', r'$\tau_Q=2500$'],
    #       loc='lower left', fontsize=13)
    # ax.tick_params(axis='both', labelsize=14)

    # sub_ax = inset_axes(
    # parent_axes=ax,
    # width="40%",
    # height="30%",
    # borderpad=1
    # )

    # densities1 = corr.componentDensity( waveFunc400, 'psi_plus' )  / area  
    # times1 = cp.linspace( -1, (scalars['nt'] * scalars['dt'] )/400 - 1, scalars['nt']//scalars['frameRate'] )
    # plt.plot( times1[:100], densities1[:100] )

    # densities2 = corr.componentDensity( waveFunc900, 'psi_plus' )  / area  
    # times2 = cp.linspace( -1, (scalars['nt'] * scalars['dt'] )/900 - 1, scalars['nt']//scalars['frameRate'] )
    # plt.plot( times2[:200], densities2[:200] )

    # densities3 = corr.componentDensity( waveFunc1600, 'psi_plus' )  / area  
    # times3 = cp.linspace( -1, (scalars['nt'] * scalars['dt'] )/1600 - 1, scalars['nt']//scalars['frameRate'] )
    # plt.plot( times3[:300], densities3[:300] )

    # densities4 = corr.componentDensity( waveFunc2500, 'psi_plus' ) / area   
    # times4 = cp.linspace( -1, (scalars['nt'] * scalars['dt'] )/2500 - 1, scalars['nt']//scalars['frameRate'] )
    # plt.plot( times4[:500], densities4[:500] )
    
    # sub_ax.set_yticks([0.2, 0.5])
    # sub_ax.set_xlabel(r'$t/\tau_Q$', fontsize=13)
    # sub_ax.set_ylabel(r'$N_1/N$', fontsize=13)
    # sub_ax.tick_params(axis='both', labelsize=11)
    # # plt.show()
    # plt.savefig('./paperCharts/zeroCompDensity.png',bbox_inches='tight')