# -*- coding: utf-8 -*-
"""
Last modified date 04/2025

@author: Peco, Benli


Can be used to do:
extract intensity vs time
extract amplification factors
linear theory analysis: first extract R and then fit them with long wave form and with orchard term
visualize the R vs q plots and fitting them
chi square optimization for the linear theory
Used for ROTATING imgs for ANY degrees

v3.0: 
updated for R extraction
major update: 
- Defining the critical angle has been moved out from this package!!!
- Is will be saved from visualize I vs t function
- R extraction will use the Is saved from the I vs t function
- R extraction is using two fits:
    first fit: determine the ideal linear behavior fit ending time
    second fit: actual R extraction fit
"""

from scipy import optimize #for curve fitting
from tqdm.notebook import trange, tqdm #for progress bar
from datetime import datetime #for timestamp
import os
from scipy.ndimage import rotate #for img rotation
import scipy as sp

from scipy import interpolate as sci_interpolate
from scipy.signal import savgol_filter as sg1

'''
The following code is use latex computer modern font for all plots and enable latex..
doesn't work on the CHX cluster but should work on your local computer
'''
# from matplotlib import rc
# import matplotlib.pylab as plt
# rc('font', **{'family': 'serif', 'serif': ['Computer Modern']})
# rc('text', usetex=True)
import matplotlib as mpl
mpl.rcParams.update(mpl.rcParamsDefault)
mpl.rcParams['font.family'] = "serif"
mpl.rcParams.update({'font.size': 12})
mpl.rcParams.update({'figure.figsize': (7.2,4.45)})
# rc('font', **{'family': 'serif', 'serif': ['Computer Modern']})
# rc('text', usetex=True)





mpl.rcParams.update({'xtick.labelsize': 15})

mpl.rcParams.update({'ytick.labelsize': 15})

mpl.rcParams.update({'font.size': 14})

mpl.rcParams.update({'figure.autolayout': True})

mpl.rcParams.update({'axes.titlesize': 15})

mpl.rcParams.update({'axes.labelsize': 15})

mpl.rcParams.update({'lines.linewidth': 2})

mpl.rcParams.update({'lines.markersize': 6})

mpl.rcParams.update({'legend.fontsize': 13})

mpl.rcParams.update({'legend.fontsize': 13})


# #define your sample's materials critical angle, be careful if defining the critical angle in the package here. Better to define it in the analysis pipeline!!!
# alpha_c = 0.185*(np.pi/180) #silicon .

##############################################################################################################
# #######   xxxxxxxxxxxxxxxxxxxxxxxxxxx  Unpacking hdf5 file start   xxxxxxxxxxxxxxxxxxxxxxxxxxxxx ############
# #############################################################################################################

# define functions

# functions from the ISR beamline

def createLUT(hdf5File): ### for unpacking the hdf5File (raw file from the detector) to LUT ###
    LUT = {}
    entry = hdf5File['entry']
    
    for datalink in list(entry['data']):
        if not(datalink[0:4] == 'data'): 
            continue
        
        ### open the link ###
        try:
            data = entry['data'][datalink] 
        except KeyError as exception: ### cannot open link, probably file does not exist
            continue

        
        ### read the image_nr_low and image_nr_high attributes ###
        image_nr_low  = data.attrs['image_nr_low']
        image_nr_high = data.attrs['image_nr_high']

        for imgNr in range(image_nr_low-1, image_nr_high):
            LUT[imgNr] = (datalink, imgNr-image_nr_low) 
    
    return LUT


def readImage(imgNr, LUT, hdf5File):
    datalink = ''
    try:
        (datalink,imageNrOffset) = LUT[imgNr]
    except KeyError as e:
        raise ImageReadException('imgNr ({0}) out of range'.format(imgNr))
    
    
    data = hdf5File['entry']['data'][datalink]
    ### use slicing access to get images with image number imageNrOffset ###
    image = data[imageNrOffset, : , : ] ## z / y / x
    return image ## is a numpy array

############################################################################################################
# #######   xxxxxxxxxxxxxxxxxxxxxxxxxxx  Unpacking hdf5 file end   xxxxxxxxxxxxxxxxxxxxxxxxxxxxx ############
# ###########################################################################################################





##############################################################################################################
# #######   xxxxxxxxxxxxxxxxxxxxxxxxxxx  Get bad frames start   xxxxxxxxxxxxxxxxxxxxxxxxxxxxx ############
# #############################################################################################################

## Based on pyCHX package


def ployfit(y, x=None, order=20):
    """
    fit data (one-d array) by a ploynominal function
    return the fitted one-d array
    """
    if x is None:
        x = range(len(y))
    pol = np.polyfit(x, y, order)
    return np.polyval(pol, x)

def get_bad_frame_list(imgsum, fit=True, polyfit_order=30, legend_size=12, plot=True, scale=1.0, good_start=None, good_end=None, path=None, return_ylim=False,
    **kwargs):
    """
    imgsum: the sum intensity of a time series
    scale: the scale of deviation
    fit: if True, use a ploynominal function to fit the imgsum, to get a mean-inten(array), then use the scale to get low and high threshold, it's good to remove bad frames/pixels on top of not-flatten curve
         else: use the mean (a value) of imgsum and scale to get low and high threshold, it's good to remove bad frames/pixels on top of  flatten curve

    """
    if good_start == None:
        good_start = 0
    if good_end == None:
        good_end = len(imgsum)
    bd1 = [i for i in range(0, good_start)]
    bd3 = [i for i in range(good_end, len(imgsum))]

    imgsum_ = imgsum[good_start:good_end]

    if fit:
        pfit = ployfit(imgsum_, order=polyfit_order)
        data = imgsum_ - pfit
    else:
        data = imgsum_
        pfit = np.ones_like(data) * data.mean()

    ymin = data.mean() - scale * data.std()
    ymax = data.mean() + scale * data.std()

    if plot:
        fig = plt.figure()
        ax = fig.add_subplot(2, 1, 1)
        plot1D(imgsum_, ax=ax, color="k", legend="data", legend_size=legend_size)
        if "ylim1" in kwargs.keys():
            ylim1 = kwargs["ylim1"]
            plot1D(pfit, ax=ax, color="b", legend="ploy-fit", title="imgsum", legend_size=legend_size, ylim=ylim1)
        else:
            plot1D(pfit, ax=ax, color="b", legend="ploy-fit", title="imgsum", legend_size=legend_size)

        ax2 = fig.add_subplot(2, 1, 2)
        plot1D(
            data,
            ax=ax2,
            legend="difference",
            marker="s",
            color="b",
        )

        # print('here')
        plot1D(
            x=[0, len(imgsum_)],
            y=[ymin, ymin],
            ax=ax2,
            ls="--",
            lw=3,
            marker="o",
            color="r",
            legend="low_thresh",
            legend_size=legend_size,
        )

        if "ylim2" in kwargs.keys():
            ylim2 = kwargs["ylim2"]
            plot1D(
                x=[0, len(imgsum_)],
                y=[ymax, ymax],
                ax=ax2,
                ls="--",
                lw=3,
                marker="o",
                color="r",
                legend="high_thresh",
                title="imgsum_to_find_bad_frame",
                legend_size=legend_size, ylim=ylim2
            )
        else:
            plot1D(
                x=[0, len(imgsum_)],
                y=[ymax, ymax],
                ax=ax2,
                ls="--",
                lw=3,
                marker="o",
                color="r",
                legend="high_thresh",
                title="imgsum_to_find_bad_frame",
                legend_size=legend_size,
            )

        if path != None:
            fp = path + "/imgsum_analysis" + ".png"
            plt.savefig(fp, dpi=fig.dpi)

    bd2 = list(np.where(np.abs(data - data.mean()) > scale * data.std())[0] + good_start)

    if return_ylim:
        return np.array(bd1 + bd2 + bd3), ymin, ymax
    else:
        return np.array(bd1 + bd2 + bd3)


    
def plot1D(
    y,
    x=None,
    yerr=None,
    ax=None,
    return_fig=False,
    ls="-",
    figsize=None,
    legend=None,
    legend_size=None,
    lw=None,
    markersize=None,
    tick_size=8,
    *argv,
    **kwargs,
):
    """a simple function to plot two-column data by using matplotlib.plot
    pass *argv,**kwargs to plot

    Parameters
    ----------
    y: column-y
    x: column-x, by default x=None, the plot will use index of y as x-axis
    the other paramaters are defined same as plt.plot
    Returns
    -------
    None
    """
    if ax == None:
        if RUN_GUI:
            fig = Figure()
            ax = fig.add_subplot(111)
        else:
            if figsize != None:
                fig, ax = plt.subplots(figsize=figsize)
            else:
                fig, ax = plt.subplots()

    if legend == None:
        legend = " "
    try:
        logx = kwargs["logx"]
    except:
        logx = False
    try:
        logy = kwargs["logy"]
    except:
        logy = False

    try:
        logxy = kwargs["logxy"]
    except:
        logxy = False

    if logx == True and logy == True:
        logxy = True

    try:
        marker = kwargs["marker"]
    except:
        try:
            marker = kwargs["m"]
        except:
            marker = next(markers_)
    try:
        color = kwargs["color"]
    except:
        try:
            color = kwargs["c"]
        except:
            color = next(colors_)

    if x == None:
        x = range(len(y))
    if yerr == None:
        ax.plot(
            x,
            y,
            marker=marker,
            color=color,
            ls=ls,
            label=legend,
            lw=lw,
            markersize=markersize,
        )  # ,*argv,**kwargs)
    else:
        ax.errorbar(
            x,
            y,
            yerr,
            marker=marker,
            color=color,
            ls=ls,
            label=legend,
            lw=lw,
            markersize=markersize,
        )  # ,*argv,**kwargs)
    if logx:
        ax.set_xscale("log")
    if logy:
        ax.set_yscale("log")
    if logxy:
        ax.set_xscale("log")
        ax.set_yscale("log")

    ax.tick_params(axis="both", which="major", labelsize=tick_size)
    ax.tick_params(axis="both", which="minor", labelsize=tick_size)

    if "xlim" in kwargs.keys():
        ax.set_xlim(kwargs["xlim"])
    if "ylim" in kwargs.keys():
        ax.set_ylim(kwargs["ylim"])
    if "xlabel" in kwargs.keys():
        ax.set_xlabel(kwargs["xlabel"])
    if "ylabel" in kwargs.keys():
        ax.set_ylabel(kwargs["ylabel"])

    if "title" in kwargs.keys():
        title = kwargs["title"]
    else:
        title = "plot"
    ax.set_title(title)
    # ax.set_xlabel("$Log(q)$"r'($\AA^{-1}$)')
    if (legend != "") and (legend != None):
        ax.legend(loc="best", fontsize=legend_size)
    if "save" in kwargs.keys():
        if kwargs["save"]:
            # dt =datetime.now()
            # CurTime = '%s%02d%02d-%02d%02d-' % (dt.year, dt.month, dt.day,dt.hour,dt.minute)
            # fp = kwargs['path'] + '%s'%( title ) + CurTime + '.png'
            fp = kwargs["path"] + "%s" % (title) + ".png"
            plt.savefig(fp, dpi=fig.dpi)
    if return_fig:
        return fig
    

##############################################################################################################
# #######   xxxxxxxxxxxxxxxxxxxxxxxxxxx  Get bad frames ends   xxxxxxxxxxxxxxxxxxxxxxxxxxxxx ############
# #############################################################################################################






############################################################################################################
# #######   xxxxxxxxxxxxxxxxxxxxxxxxxxxxx  q calculation start   xxxxxxxxxxxxxxxxxxxxxxxxxxxxxxx ############
# ###########################################################################################################

def convert_pixel_to_q(x,y):#,x0,y0,d,Energy,alpha_i):
    """Notice that x comes first here. sorry for inconsistency. normally Y is taken first because of 
    the way data is sliced. but for computing I would like to keep things in x and y order"""
    Psi = ((x - x0)*(75E-6)) / (d*1E-3)
    alpha_f = ((y - y0)*(75E-6)) / (d*1E-3)
    
    
    h = 6.62607 * 1E-34
    c = 3E8
    lambda_ = (h*c)/Energy
    q_x = ((2*np.pi)/lambda_)*(np.cos(alpha_f)*np.cos(Psi)-np.cos(alpha_i))
    q_y = ((2*np.pi)/lambda_)*(np.cos(alpha_f)*np.sin(Psi))
    q_z = ((2*np.pi)/lambda_)*(np.sin(alpha_f))#+ omitted  selecting qz = 0 at incident beam also sin i + sin f = sin if in small angle
    # q_z = ((2*np.pi)/lambda_)*(np.sin(alpha_f)+np.sin(alpha_i))#+ omitted  selecting qz = 0 at incident beam also sin i + sin f = sin if in small angle
    
    
    #fix the alpha_f since now you have to count pixels from the plane of sample. not from incident beam
    alpha_f = (((y - y0)*(75E-6)) / (d*1E-3)) - alpha_i
    
    #to calculate qprime
    if alpha_f < alpha_c:
        alpha_f_prime = 0
    else:
        alpha_f_prime = np.sqrt(alpha_f**2-alpha_c**2)
    alpha_i_prime = np.sqrt(alpha_i**2-alpha_c**2)
    
    #calcuate qprime
    qx_prime = ((2*np.pi)/lambda_)*(np.cos(alpha_f_prime)*np.cos(Psi)-np.cos(alpha_i))
    qy_prime = ((2*np.pi)/lambda_)*(np.cos(alpha_f_prime)*np.sin(Psi))
    qz_prime = ((2*np.pi)/lambda_)*(np.sin(alpha_f_prime) + np.sin(alpha_i_prime)) #np.sin(alpha_i)+ omitted  selecting qz = 0 at incident beam
    
#     print(alpha_f_prime,alpha_f )
    
    #convert m^-1 to nm^-1
    q_x,q_y,q_z,qx_prime,qy_prime,qz_prime = q_x*1E-9,q_y*1E-9,q_z*1E-9, qx_prime*1E-9,qy_prime*1E-9,qz_prime*1E-9
    #calculate q magnitude
    q = (q_x**2+q_y**2+q_z**2)**(0.5)
    
    
    return(q_x,q_y,q_z,q,alpha_f,qx_prime,qy_prime,qz_prime) 


############################################################################################################
# #######   xxxxxxxxxxxxxxxxxxxxxxxxxxxxx  q calculation end   xxxxxxxxxxxxxxxxxxxxxxxxxxxxxxx ############
# ###########################################################################################################





############################################################################################################
# ###########################################################################################################
# #######   xxxxxxxxx  Simple Intensity Retriaval codes for select pixel box start   xxxxxxxxxxx ############
# ###########################################################################################################
def get_intensity_for_pixel_box(yslicestart,ysliceend,xslicestart,xsliceend,startframe,endframe,img):
    """
    simple code to get I vs t for a known pixel ROI
    """
    Is=np.zeros((endframe-startframe,2))
    pos = 0
    for i in tqdm(range(startframe,endframe)):
        image = img[i]
        #img = FD.rdframe(i)#imgsa[i]#DD.FD.rdframe(i)#Peco's original code
        Is[pos,0] = pos*datatakingtime #labelling time since it will be useful for fitting with log later .. use either i or pos here
        #Is[pos,1] = (np.sum(img[yslicestart:ysliceend,xslicestart:xsliceend]))/((ysliceend-yslicestart)*(xsliceend-xslicestart))
        Is[pos,1] = (np.sum(image[yslicestart:ysliceend,xslicestart:xsliceend]))/((ysliceend-yslicestart)*(xsliceend-xslicestart))
        pos += 1
    return(Is)


def plot_intensity_for_pixel_box(Is, xlimmin, xlimmax, ylimmin=0, ylimmax=0, subtitle = '', save = 0, filetimestamp = True):
    """
    simple code to plot I vs t for a known pixel ROI
    """
    plt.figure()
    plt.scatter(Is[:,0], Is[:,1], color = 'blue', marker = '.', label='Data')
    plt.ylabel('Intensity [A.U.]')
    plt.xlabel('Time [s]')
    
    if ylimmin:
        plt.ylim(ylimmin, ylimmax)
    
    plt.xlim(xlimmin, xlimmax)
    # plt.legend(loc='best')
    
    if subtitle:
        # None
        plt.title('I vs t for ' + subtitle)
    
    if save == 1:
        if filetimestamp == True:
            # current date and time
            now = datetime.now()
            # timestamp = datetime.timestamp(now)
            now = np.str_(now)
            now = now.replace('-','')
            now = now.replace(':','')
            now = now.replace(' ','')
            index = now.index('.')
            now = now[:index]
        else:
            now = ''
        
        print('Saving in respective folder.')

        directory_exists = os.path.isdir(data_dir + '/I_vs_t/')
        if directory_exists == False:
            os.makedirs(data_dir + '/I_vs_t/')
            
        fp = data_dir + '/I_vs_t/I_vs_t_for_' + subtitle + '_' + now + '.png'
        
        plt.savefig(fp,bbox_inches='tight',transparent=True) # 
    plt.show()

    
def plot_intensity_adv_for_pixel_box(Is,yslicestart,ysliceend,xslicestart,xsliceend,startframe,endframe,ylimmin,ylimmax):
    """
    same as plot_intensity_for_pixel_box but can label things and save the output plot 
    plots the intensity that is given, plots the fitted function, save the image to the folder
    """
    plt.figure()
    plt.scatter(Is[:,0], Is[:,1], color = 'black', marker = '.', label='Data')
    plt.ylabel('Intensity [A.U.]')
    plt.xlabel('Time [s]')
    plt.legend(loc='best')
    plt.ylim(ylimmin, ylimmax)
    plt.suptitle(' \n yslicestart = {0}'.format(yslicestart) + 
                 ' \n ysliceend = {0}'.format(ysliceend) + 
                 ' \n xslicestart = {0}'.format(xslicestart) + 
                 ' \n xsliceend = {0}'.format(xsliceend) + 
                 ' \n startframe = {0}'.format(startframe) + 
                 ' endframe = {0}'.format(endframe) , fontsize=8)
    
    plt.show()
    plt.savefig(' yslicestart = {0}'.format(yslicestart) + 
                 ' ysliceend = {0}'.format(ysliceend) + 
                 ' xslicestart = {0}'.format(xslicestart) + 
                 ' xsliceend = {0}'.format(xsliceend) + 
                 ' startframe = {0}'.format(startframe) + 
                 ' endframe = {0}'.format(endframe))

    
def read_and_plot_intensity_along_q_parallel(yslicestart,ysliceend,xslicestart,xsliceend,delx,startframe,endframe,ylimmin,ylimmax):
    loop = np.arange(xslicestart,xsliceend,delx)
    Rs = np.zeros((len(loop),2))
    pos = 0
    for i in tqdm(loop):
        Is = get_intensity_for_pixel_box(yslicestart,ysliceend,i,i+delx,startframe,endframe)
        plot_intensity_adv_for_pixel_box(Is,yslicestart,ysliceend,i,i+delx,startframe,endframe,ylimmin,ylimmax)
        

############################################################################################################
# #######   xxxxxxxxxx  Simple Intensity Retriaval codes for select pixel box end   xxxxxxxxxxxx ############
# ###########################################################################################################





############################################################################################################
# ###########################################################################################################
# #######   xxxxxxxxx  Analysis for realtime data start   xxxxxxxxxxx ############
# ###########################################################################################################

############################################################################################################
# #######   xxxxxxxxxx  Plot & fit I vs t for different q// @given ROI start   xxxxxxxxxxxx ############
# ###########################################################################################################
def closest(lst, K):
    lst = np.asarray(lst)
    idx_closest = np.argmin(np.abs(lst - K))
    return idx_closest

""
def read_and_get_sq_peak_q_at_different_t(img, select_frames = [], startframe = 0 , endframe = 0, peak = 0, logframe_separate = False, frame_separation = 0,
                                          bin_num = 1, xslice = [0,2160], yslice = 1450, spline = False, SG = False, box_size  = 59, polynomial_order = 1,
                                          outlier_smooth = False, multiplier_mdev = 3, outlier_window = 3, outlier_plot = False,
                                          I0 = [], I0_normalization = False, logscale = False, tracking_move = False, y_pixel_deltas = [], save = 0, filetimestamp = True):
    """
    this is to plot the intensity along q// at different times.
    you have the abolity to apply SG here ... set SG = True and then box_size, polynomial_order will have to be specified.
    
   log scale = True will plot the intensity in y axis in log scale
   
   y slice is along horizontal axis of the detector
   you may want to specify xslice so that you are only looking around the peak. 
   
   if spline is enabled, spline fits will be done and 10 more data points are filled in between to find peaks with more precision
   
   eg if 
   start frame = 1, endframe = 10
   frame_separation = 3
   you will have 1st, 4th, 7th, 10th frames to look from
   then, if bin_num = 3 ||| 0,1,2 will be averaged for 1st ||| 3,4,5 will be avearged for 4th, etc
   
    """
    from scipy import interpolate as sci_interpolate
    from scipy.signal import savgol_filter as sg1
    if logframe_separate:
        loop = np.round(np.geomspace(startframe,endframe,((endframe-startframe)//frame_separation)),decimals=0).astype(int)
    else:
        loop = np.arange(startframe,endframe,frame_separation)
    times = []
    qs = []
    max_I_sq = []
    
    lowbounds = []
    highbounds = []
    if isinstance(yslice, list):
        y_avg = (yslice[1]-yslice[0])//2
    else:
        y_avg = yslice
    
    if tracking_move:
        for i in tqdm(loop):
            image = img[i]
            # for j in range(bin_num):
            #     img+=FD.rdframe(i+j-bin_num//2)
            pixelinfo = np.linspace(np.round(convert_pixel_to_q(xslice[0],y_avg-y_pixel_deltas[i])[1],decimals=2), np.round(convert_pixel_to_q(xslice[1],y_avg-y_pixel_deltas[i])[1],decimals=2),len(image[y_avg,xslice[0]:xslice[1]]))
            
            yslice_move = [np.rint(yslice[0] - y_pixel_deltas[i]).astype(int) , np.rint(yslice[1] - y_pixel_deltas[i]).astype(int)]
            # print(yslice_move)

            if SG:
                image = sgolay2d( image, window_size=box_size, order=polynomial_order)   

            if spline: # we will smoothened the splien fit again with SG if SG is enabled
                image = image[yslice[0]:yslice[1],xslice[0]:xslice[1]]
                img_shape = np.shape(image)
                x = np.arange(0, img_shape[1], 1)
                y = np.arange(0, img_shape[0], 1)
                xx, yy = np.meshgrid(x, y)
                img_raw = image[yy,xx] #np.sin(xx**2+yy**2)
                spline_f = sci_interpolate.interp2d(x, y, img_raw, kind='cubic')
                #yslice needs to be a list here!
                xnew = np.arange(0, img_shape[1], 0.08)
                ynew = np.arange(0, img_shape[0], 0.08)
    #                 print(centery)
                ROI = spline_f(xnew, ynew)
                pixelinfo = np.linspace(np.round(convert_pixel_to_q(xslice[0],y_avg)[1],decimals=2), np.round(convert_pixel_to_q(xslice[1],y_avg)[1],decimals=2),len(xnew))
                The_slice = np.sum(ROI,axis=0)
                if SG:
                    The_slice = sg1(The_slice, window_length = box_size, polyorder = polynomial_order)
    #                 print('splined and smoothened')
            else:    # if spline is not enabled ... img which will be smoothed if SG is enabled  will be used instead 
                if isinstance(yslice, list):
                    The_slice = np.average(image[yslice_move[0]:yslice_move[1],xslice[0]:xslice[1]],axis=0)
                else:
                    The_slice = image[yslice,xslice[0]:xslice[1]]
                # print(The_slice)   


            if peak == 0.00000:
                # print(len(The_slice))
                index_max_sq = np.argmax(The_slice)
            else:
                q_y = []
                The_slice_index = np.arange(1, len(The_slice), 1)

                for j in The_slice_index:
                    q_y.append(pixelinfo[j])
                    # print(q_y)
                    # print(closest(q_y, peak))

                index_max_sq = closest(q_y, peak)

                # index_max_sq = 22 #temporary for q=0.16 nm

            # index_max_sq = np.argmax(The_slice)
            ## print('index_max_sq:', index_max_sq)
            max_I = The_slice[index_max_sq]
            q = pixelinfo[index_max_sq]
            #write the peak information
            times.append(i*datatakingtime)
            qs.append(q)
            max_I_sq.append(max_I)

            #wrtie the half max information
            the_half_max_index_high_bound = find_nearest(The_slice[index_max_sq:], [max_I//2])[1]
            the_half_max_index_low_bound = find_nearest(The_slice[:index_max_sq], [max_I//2])[1]
            lowbound = pixelinfo[the_half_max_index_low_bound[0]]
            highbound = pixelinfo[the_half_max_index_high_bound[0]+index_max_sq]
            lowbounds.append(lowbound)
            highbounds.append(highbound)
        
    else:
        for i in tqdm(loop):
            image = img[i]
            # for j in range(bin_num):
            #     img+=FD.rdframe(i+j-bin_num//2)
            pixelinfo = np.linspace(np.round(convert_pixel_to_q(xslice[0],y_avg)[1],decimals=2), np.round(convert_pixel_to_q(xslice[1],y_avg)[1],decimals=2),len(image[y_avg,xslice[0]:xslice[1]]))


            if SG:
                image = sgolay2d( image, window_size=box_size, order=polynomial_order)   

            if spline: # we will smoothened the splien fit again with SG if SG is enabled
                image = image[yslice[0]:yslice[1],xslice[0]:xslice[1]]
                img_shape = np.shape(image)
                x = np.arange(0, img_shape[1], 1)
                y = np.arange(0, img_shape[0], 1)
                xx, yy = np.meshgrid(x, y)
                img_raw = image[yy,xx] #np.sin(xx**2+yy**2)
                spline_f = sci_interpolate.interp2d(x, y, img_raw, kind='cubic')
                #yslice needs to be a list here!
                xnew = np.arange(0, img_shape[1], 0.08)
                ynew = np.arange(0, img_shape[0], 0.08)
    #                 print(centery)
                ROI = spline_f(xnew, ynew)
                pixelinfo = np.linspace(np.round(convert_pixel_to_q(xslice[0],y_avg)[1],decimals=2), np.round(convert_pixel_to_q(xslice[1],y_avg)[1],decimals=2),len(xnew))
                The_slice = np.sum(ROI,axis=0)
                if SG:
                    The_slice = sg1(The_slice, window_length = box_size, polyorder = polynomial_order)
    #                 print('splined and smoothened')
 
            if isinstance(yslice, list):
                The_slice = np.average(image[yslice[0]:yslice[1],xslice[0]:xslice[1]],axis=0)
            else:
                The_slice = image[yslice,xslice[0]:xslice[1]]
            # print(The_slice)   
            
            if outlier_smooth:
                The_slice = outlier_smoother(The_slice,m=multiplier_mdev, win=outlier_window, plots=outlier_plot)


            if peak == 0:
                # print(len(The_slice))
                index_max_sq = np.argmax(The_slice)
            else:
                q_y = []
                The_slice_index = np.arange(1, len(The_slice), 1)

                for j in The_slice_index:
                    q_y.append(pixelinfo[j])
                    # print(q_y)
                    # print(closest(q_y, peak))

                index_max_sq = closest(q_y, peak)

                # index_max_sq = 22 #temporary for q=0.16 nm

            # index_max_sq = np.argmax(The_slice)
            ## print('index_max_sq:', index_max_sq)
            max_I = The_slice[index_max_sq]
            q = pixelinfo[index_max_sq]
            #write the peak information
            times.append(i*datatakingtime)
            qs.append(q)
            max_I_sq.append(max_I)

            #wrtie the half max information
            the_half_max_index_high_bound = find_nearest(The_slice[index_max_sq:], [max_I//2])[1]
            the_half_max_index_low_bound = find_nearest(The_slice[:index_max_sq], [max_I//2])[1]
            lowbound = pixelinfo[the_half_max_index_low_bound[0]]
            highbound = pixelinfo[the_half_max_index_high_bound[0]+index_max_sq]
            lowbounds.append(lowbound)
            highbounds.append(highbound)
    
    print("----------Peak position----------")
    print("median of q_peak = %0.2f $nm^{-1}$" % (np.median(qs)))
    print("---------------------------------")
    
    fig, ax = plt.subplots()
    if peak == 0:
        ax.scatter(times, qs, marker = '.', label=r'Position of the peak along $q_{//}$') 
    else:
        ax.scatter(times, qs, marker = '.', label = r'Half max of the $q_{//}$ = %s $nm^{-1}$'%(peak)) 
    ax.fill_between(np.asarray(times), np.asarray(lowbounds), np.asarray(highbounds), alpha=0.2, edgecolor='#1B2ACC', facecolor='#089FFF',linewidth=1, linestyle='dashdot', antialiased=True) 
    plt.title(r'$q_z$ = ' + np.str_(np.round(convert_pixel_to_q(0,y_avg)[2],decimals=2)) + r' $nm^{-1}$')
    ax.set_ylabel(r'$q_{//}$ [$nm^{-1}$]') 
    ax.set_xlabel(r'Time [s]')
    ax.legend(loc='best')
#     ax.xlim(times[0],times[-1])

    ##normalizing the data with I0######################################
    #autocorrelation...
    #cross-correlation...
    
    if I0_normalization:
        max_I_sq = max_I_sq / I0
    
    ##I0 normalization end##############################################
    

    
    
    from matplotlib.ticker import ScalarFormatter
    if logscale:
#         plt.gca().set_xlim(times[0],times[-1])
        ax.set_xscale('log')
        ax.xaxis.set_major_formatter(ScalarFormatter())
    
    
    if save == 1:
        if filetimestamp == True:
            # current date and time
            now = datetime.now()
            # timestamp = datetime.timestamp(now)
            now = np.str_(now)
            now = now.replace('-','')
            now = now.replace(':','')
            now = now.replace(' ','')
            index = now.index('.')
            now = now[:index]
        else:
            now = ''
        
        print('Saving in respective folder.')

        directory_exists = os.path.isdir(data_dir + '/I_vs_t/')
        if directory_exists == False:
            os.makedirs(data_dir + '/I_vs_t/')
        if peak == 0:
            fp = data_dir + '/I_vs_t/peak_pos_for_I_vs_t' + '_' + now + '.png'
        else:
            fp = data_dir + '/I_vs_t/q=%s_pos_for_I_vs_t'%(peak) + '_' + now + '.png'
        
        plt.savefig(fp,bbox_inches='tight') # 
        
    plt.show()
    
    plt.figure()
    plt.scatter(times, max_I_sq, marker = '.', label=r'Intensity of the peak along $q_{//}$') 
    plt.title(r'$q_z$ = ' + np.str_(np.round(convert_pixel_to_q(0,y_avg)[2],decimals=2)) + r' $nm^{-1}$')
    plt.ylabel('Intensity [A.U.]')
    plt.xlabel(r'Time [s]')
    plt.legend(loc='best')
#     plt.gca().set_ylim(1, 40000.0)
#     plt.yscale('log')
    
    if save == 1:
        
        print('Saving in respective folder.')

        directory_exists = os.path.isdir(data_dir + '/I_vs_t/')
        if directory_exists == False:
            os.makedirs(data_dir + '/I_vs_t/')
        if peak == 0:    
            fp = data_dir + '/I_vs_t/I_vs_t_@peak_%s'%master_filename + '_' + now + '.png'
        else:
            fp = data_dir + '/I_vs_t/I_vs_t_@q=%s_%s'%(peak,master_filename) + '_' + now + '.png'
        
        plt.savefig(fp,bbox_inches='tight') # 

    plt.show()
    return(times,qs,lowbounds,highbounds,max_I_sq)


""
def find_nearest(array, value):
    '''
    
    Insert an array and find the nearest value to the one you specified. it will return the found value and 
    its index
    
    '''
    q_select = []
    q_select_indexes = []
    for i in range(len(value)):
        array = np.asarray(array)
        idx = np.argmin(np.abs(array - value[i]))
        # idx = (np.abs(array - value[i])).argmin()
        q_select.append(array[idx])
        q_select_indexes.append(idx)
    return (np.asarray(q_select),np.asarray(q_select_indexes))

############################################################################################################
# #######   xxxxxxxxxx  Plot & fit I vs t for different q// @given ROI end   xxxxxxxxxxxx ############
# ###########################################################################################################






############################################################################################################
# #######   xxxxxxxxxx  Get R (by exp fit) & plot R vs q// @given ROI start   xxxxxxxxxxxx ############
# ###########################################################################################################
from scipy.stats import chisquare

def exponential_function(x, a, b, c):
    """
    used by functions for fitting R, b is R here. 
    """
    return a * np.exp(2*b*x) + c


def chi_squared_reduced(data, model, sigma, dof=None):
    """
    Calculate the reduced chi-squared value for a fit.

    If no dof is given, returns the chi-squared (non-reduced) value.

    Parameters
    ----------
    data : array_like
        The observed data.
    model : array_like
        The model data.
    sigma : array_like
        The uncertainty in the data.
    dof : int
        Degrees of freedom (len(data) - # of free parameters).
    """
    sq_residual = (data - model)**2
    chi_sq = np.sum(sq_residual / (sigma**2))
    if dof is None:
        return chi_sq
    else:
        nu = len(data) - dof
        return chi_sq / nu

# # Define our data, model, uncertainty, and degrees of freedom
# I_data = I.copy()  # observed data
# I_modeled = attenuation(dist, *popt) # model fitted result
# I_sigma = I_err.copy() # uncertainty in the data

# # Calculate the Chi-Squared value (no dof)
# chisq = chi_squared_reduced(I_data, I_modeled, I_sigma)
# print(f"chi-squared statistic = {chisq:1.2f}")

# # Calculate the Reduced Chi-Squared value (with dof)
# dof = 2  # We have two free parameters
# rechisq = chi_squared_reduced(I_data, I_modeled, I_sigma, dof)
# print(f"reduced chi-squared = {rechisq:1.2f}")


def visualize_intensity_vs_time_along_q_parallel_bin(img, yslicestart,ysliceend,xslicestart,xsliceend,delx,startframe,endframe, I0_bottom,I0_top,I0_left,I0_right,
                                                          bin_num=4,frame_separation=8,
                                                             p0_values = [1.3,0.04,0.1], I0_normalization = False,
                                                             q_number = 0, I0_factor = 1, I0 = [], deadpixelMaxI = 4294967295, N_deadpixel = 1, 
                                                             interpolate=False, Structure_factor_correction = 1, save = 0, filetimestamp = True, ylim = [], ion_flux_correct = False, ion_flux_p0_values = [0.67301054, -0.0014, 1.77E12], ion_flux_constant=0, sg = False, box_size = 59, polynomial_order = 1):
    '''
    Now this function serves as visualizing any modification/adjust/correction/.../raw of I vs time data, with bin and optional sg filter
    if bin# = 0, frame_separation=1, then it is the actual raw I vs time
    I0 correction (named as I0_normalization) is functional
    bad frame will be taken out through this function
    and return the modified or unmodified I vs t data as an array for finding the p0_values for the fitting next.
    tracking the movement of the yoneda is offline in this new function
    img fed to this function has already been pre-filtered, which means the bad frames have already been taken out. So, the end frame number here has to meet the number of frames after the bad frames being taken out
    '''

    # print(bad_frame_list_correct)
    
    import scipy as sp
    from scipy.optimize import least_squares
    
    
    loop = np.arange(xslicestart,xsliceend,delx)
    # if frame_separation == 1:
    #     Is=np.zeros((len(loop),endframe-startframe-len(bad_frame_list_correct),2))
    # else:
    #     Is=np.zeros((len(loop),len(np.arange(startframe,endframe,frame_separation)),2)) ##for bin frames, have chances running into problems with bad frames
    Is=np.zeros((len(loop),len(np.arange(startframe,endframe,frame_separation)),2))
    
    pos = 0
    y_avg = (ysliceend-yslicestart)//2
    # print(len(np.arange(startframe,endframe,frame_separation)))

    if ion_flux_correct:
        for i in tqdm(np.arange(startframe,endframe,frame_separation)):
            image = img[i]
            for k in range(bin_num):
                image+=img[i+k-bin_num//2]

            for j in range(len(loop)):
                if ion_flux_constant:
                    ion_flux = ion_flux_constant
                else:
                    # ion_flux = exponential_function(pos*datatakingtime, 1.70109471e-01, -1.20241197e-04, 0)
                    # ion_flux = exponential_function(pos*datatakingtime, 0.67301054, -0.00142613, 1.29166586)
                    ion_flux = exponential_function(pos*datatakingtime, ion_flux_p0_values[0], ion_flux_p0_values[1], ion_flux_p0_values[2])
                if pos == 0:
                    Is[j,pos,0] = datatakingtime*ion_flux #labelling time since it will be useful for fitting with log later .. use either i or pos here
                Is[j,pos,0] = Is[j,pos-1,0] + datatakingtime*ion_flux #labelling time since it will be useful for fitting with log later .. use either i or pos here
                Is[j,pos,1] = Structure_factor_correction*(np.sum(image[yslicestart:ysliceend,loop[j]:loop[j]+delx]))
                if Is[j,pos,1] > 1E9:
                    Is[j,pos,1] = Is[j,pos,1] - N_deadpixel * deadpixelMaxI * bin_num
                if I0_normalization:
                    Is[j,pos,1] = Is[j,pos,1]/(I0_factor*np.sum(image[I0_bottom:I0_top,I0_left:I0_right])/((I0_top-I0_bottom)*(I0_right-I0_left)))

            pos += 1
    else:
        for i in tqdm(np.arange(startframe,endframe,frame_separation)):
            image = img[i]
            for k in range(bin_num):
                image+=img[i+k-bin_num//2]

            for j in range(len(loop)):
                Is[j,pos,0] = i*datatakingtime #labelling time since it will be useful for fitting with log later .. use either i or pos here
                Is[j,pos,1] = Structure_factor_correction*(np.sum(image[yslicestart:ysliceend,loop[j]:loop[j]+delx]))
                if Is[j,pos,1] > 1E9:
                    Is[j,pos,1] = Is[j,pos,1] - N_deadpixel * deadpixelMaxI * bin_num
                    # print('Dead Pixel CORRECT Activated q// #:', j)
                if I0_normalization:
                    Is[j,pos,1] = Is[j,pos,1]/(I0_factor*np.sum(image[I0_bottom:I0_top,I0_left:I0_right])/((I0_top-I0_bottom)*(I0_right-I0_left)))
                # if pos == 0:
                #     print(Is[j,pos,1])
            # if pos == 0:
            #     print(Is[0,:,1])

            pos += 1
    # print('pos:',pos)
    if sg:
        for i in range(len(loop)):
            Is[i,:,1] = sg1(Is[i,:,1], window_length = box_size, polyorder = polynomial_order)
        
    
    # plt.figure()
    # plt.scatter(Is[q_number,:,0], Is[q_number,:,1], marker = '.', label=r'Intensity at $q_{//}$ in the unit of pixel = %s' %q_number*delx) 
    # plt.plot(Is[q_number,:,0], exponential_function(Is[q_number,:,0],p0_values[0],p0_values[1],p0_values[2]),label = 'Fitted function')
    # plt.ylabel('Intensity [A.U.]')
    # plt.xlabel('Time [s]')
    # plt.show()
    
    # Is_test = []
    # Is_test = np.float64(Is_test)
    # Is_test = exponential_function(Is[q_number,:,0],p0_values[0],p0_values[1],p0_values[2])
    # print(Is[q_number,:,0])
    # print(p0_values[0])
    # print(Is_test)
    # print (loop)
    
    for i in tqdm(range(len(loop))):
        # if i == 0:
        #     print(Is[i,:,1])
        plt.figure(figsize=(13,4))
        if ylim:
            plt.ylim(ylim[0],ylim[1])
        plt.scatter(Is[i,:,0], Is[i,:,1], marker = '.', label=r'Intensity at $q_{//}$ in the unit of pixel = %s' %i*delx) 
        
        plt.ylabel('Intensity [A.U.]')
        if ion_flux_correct:
            plt.xlabel('Fluence [ions cm$^{-2}$ s$^{-1}$]')
        else:
            plt.xlabel('Time [s]')
        plt.title('#'+ np.str_(i) + ' $q_{//}$:' + np.str_(np.round(convert_pixel_to_q(loop[i],y_avg)[1],decimals=2)))
        
        if save == 1:
            if filetimestamp == True:
                # current date and time
                now = datetime.now()
                # timestamp = datetime.timestamp(now)
                now = np.str_(now)
                now = now.replace('-','')
                now = now.replace(':','')
                now = now.replace(' ','')
                index = now.index('.')
                now = now[:index]
            else:
                now = ''

            print('Saving in respective folder.')

            directory_exists = os.path.isdir(data_dir + '/I_vs_t/' + np.str_(np.round(convert_pixel_to_q(loop[1],y_avg)[2],decimals=2)) + '/')
            if directory_exists == False:
                os.makedirs(data_dir + '/I_vs_t/' + np.str_(np.round(convert_pixel_to_q(loop[1],y_avg)[2],decimals=2)) + '/')

            fp = data_dir + '/I_vs_t/' + np.str_(np.round(convert_pixel_to_q(loop[1],y_avg)[2],decimals=2)) + '/I_vs_t_q=%s'%(np.str_(np.round(convert_pixel_to_q(loop[i],y_avg)[1],decimals=2))) + '_' + now + '.png'

            plt.savefig(fp,bbox_inches='tight', transparent=True) #
        
        plt.show()

#     for i in tqdm(range(len(loop))):
#         plt.figure()
#         plt.scatter(Is[i,:,0], Is[i,:,1], marker = '.', label=r'Intensity at $q_{//}$ in the unit of pixel = %s' %i*delx) 
        
#         plt.ylabel('Intensity [A.U.]')
#         plt.xlabel('Time [s]')
#         plt.title('$q_{//}$ slice number:' + np.str_(i))
#         plt.show()
        
        
        
        
    
    # plt.figure()
    # plt.plot(Is[q_number,:,0], exponential_function(Is[q_number,:,0],p0_values[0],p0_values[1],p0_values[2]),label = 'Fitted function')
    # plt.ylabel('Intensity [A.U.]')
    # plt.xlabel('Time [s]')
    # plt.show()
    
    return(Is)


### New version, V1
def read_and_get_R_along_q_parallel_simple(Is,yslicestart,ysliceend,xslicestart,xsliceend,delx,startframe,endframe, p0_values, interpolate=False, save = 0, filetimestamp = True, deadpixel_index=[]):
    """
     interpolating the modular gaps may yield better results
     
     this is a code where the R values are extracted by first plotting I vs t. here I vs t is for the same time frame for all wavenumbers

     the p0_values for the fitting are imported as an array, no need to restore the fitting p0_values
     
     in this:
     You will be able to get not only R, but also other fitting parameters. 
     it will save the final results as numpy files

     V0 UPDATED: *bad_frame_list_correct-startframe: now, if the startframe is not zero, it will correct the bad frame list accordingly

     V1 UPDATED:
     Data is not calculated in this function, but being calculated by the visualize function and delivered as Is into this function
     So, all the potential data corrections (bin, smooth, filter, ...) are handled in the visualize function, here is just focusing on fitting and R extraction
     Introduced a dead pixel index to skip the dead pixel for the R extraction
     params_new and params_std_new are stored as an array
    
    """
    #define an empty list for params, params-std and chi. those will correspond to R. the outputs will have the same data structure as the read_and_get_R_along_q_parallel_chi_optimized
    import scipy as sp
    from scipy.optimize import least_squares
    
    
    loop = np.arange(xslicestart,xsliceend,delx)
    Rs = np.zeros((len(loop),4))
    qs = np.zeros((len(loop),1))
    params_new = []
    
    # Array to store fitting results
    params_new = [0] * len(loop)  # Create an array of the same length as loop
    params_std_new = [0] * len(loop)

    if deadpixel_index:
        for l in range(len(deadpixel_index)):
            params_new[deadpixel_index[l]] = [0,0,0]
            params_std_new[deadpixel_index[l]] = [0,0,0]
        
    chi_new = []
    to_delete_ = [] # for R
    pos = 0
    y_avg = (ysliceend-yslicestart)//2
    params_init = p0_values

########Exponential fit start#############################################
    for j in tqdm(np.delete(range(len(loop)),deadpixel_index)):
        # Loading p0_values for the fitting
############################################################
#####################for p0 reset###########################
############################################################
        # Check each row to see if its last element matches `j`
        print('j:',j)
        for row in params_init:
            if row[-1] == j:
                p0_values = row[:3]
#####################p0 reset ends#######################################
        
        # Load data
        y = Is[j,:,1]
        x = Is[j,:,0]
        
        # Fit exponential model to data
        print(p0_values)
        params, params_covariance = optimize.curve_fit(exponential_function, x, y, sigma = np.sqrt(y), p0=p0_values, maxfev=50000)
        std_deviations = np.sqrt(np.diag(params_covariance))
        Rs[pos,1] = params[1]
        Rs[pos,0] = convert_pixel_to_q(loop[j]+(delx)/2,(ysliceend-yslicestart)/2)[1]#(i+(delx)/2) #extract q... select the center pixel of the box to calculate q
        Rs[pos,2] = std_deviations[1]
            
        # params_new.append(params)
        # params_std_new.append(std_deviations)
        params_new[j] = params
        params_std_new[j] = std_deviations
        expected_frequences= exponential_function(x, params[0], params[1], params[2])
        I_data = y
        I_modeled = expected_frequences
        I_sigma = np.sqrt(y)
        chi_sq = chi_squared_reduced(I_data, I_modeled, I_sigma)
        print(f"chi-squared statistic = {chi_sq:1.2f}")
        dof = 3
        re_chi_sq = chi_squared_reduced(I_data, I_modeled, I_sigma, dof)
        print(f"reduced chi-squared = {re_chi_sq:1.2f}")
        chi_sq_sp = sp.stats.chisquare(I_data, np.sum(I_data)/np.sum(I_modeled)*I_modeled)
        print(f"chi-squared scipy = {chi_sq_sp[0]:1.2f}")
        # normalized_chi = (sp.stats.chisquare(y[:cutoff+1], f_exp=expected_frequences)[0])/(len(x[:cutoff+1]])-3)
        # chi_new.append(normalized_chi)
        pos += 1
        Rs[0,3] = yslicestart
        p0_values = params_new[j]
        
        
        ############################################################
        ############################################################
        
        plt.figure()
        plt.scatter(x, y, marker = '.', label=r'Intensity at $q_{//}$ in the unit of pixel = %s' %j*delx) 
        plt.plot(x, exponential_function(x,params[0], params[1], params[2]),color = 'r', label = 'Fitted function')
        plt.ylabel('Intensity [A.U.]')
        plt.xlabel('Time [s]')
        plt.title('$q_{//}$:' + np.str_(np.round(convert_pixel_to_q(loop[j],y_avg)[1],decimals=2)))
    
    
        if save == 1:
            if filetimestamp == True:
                # current date and time
                now = datetime.now()
                # timestamp = datetime.timestamp(now)
                now = np.str_(now)
                now = now.replace('-','')
                now = now.replace(':','')
                now = now.replace(' ','')
                index = now.index('.')
                now = now[:index]
            else:
                now = ''
        
            print('Saving in respective folder.')
        
            directory_exists = os.path.isdir(data_dir + '%s_'%(uid) +'/' + 'static_analysis/' + '/I_vs_t/' + np.str_(np.round(convert_pixel_to_q(loop[1],y_avg)[2],decimals=2)) + '_fits/')
            if directory_exists == False:
                os.makedirs(data_dir + '%s_'%(uid) +'/' + 'static_analysis/' + '/I_vs_t/' + np.str_(np.round(convert_pixel_to_q(loop[1],y_avg)[2],decimals=2)) + '_fits/')
        
            fp = data_dir + '%s_'%(uid) +'/' + 'static_analysis/' + '/I_vs_t/' + np.str_(np.round(convert_pixel_to_q(loop[1],y_avg)[2],decimals=2)) + '_fits/I_vs_t_q=%s'%(np.str_(np.round(convert_pixel_to_q(loop[j],y_avg)[1],decimals=2))) + '_fits_' + now + '.png'
        
            plt.savefig(fp,bbox_inches='tight') #
        
        plt.show()
#########Exponential fit end#############################################



    #write the set parameters into your Rs
    Rs[0,3] = yslicestart
    Rs[1,3] = ysliceend
    Rs[2,3] = xslicestart
    Rs[3,3] = xsliceend
    Rs[4,3] = delx
    Rs[5,3] = startframe
    Rs[6,3] = endframe
    Rs[7,3] = interpolate*1
    
######Plot R vs q// start############################
    R_copy = Rs
    print(R_copy)
    to_delete = []
    # for i in tqdm(range(int(len(R_copy[:,1])))):
    #     # if (np.abs(R_copy[:,1][i]))/4 < np.abs(R_copy[:,2][i]): #delete those with high errors here choosing 1/3 
    #     if (np.abs(R_copy[:,1][i]))/2 < np.abs(R_copy[:,2][i]): #delete those with high errors here choosing 1/3 
    #         to_delete.append(i)
    #     print(to_delete)

    R_copy = np.delete(R_copy,to_delete,0)
    print(R_copy)
    
    plt.figure()
    plt.errorbar(R_copy[:,0], R_copy[:,1]*1E3,yerr=R_copy[:,2]*1E3, color='black', fmt='.k', ecolor='lightgray', elinewidth=1, 
                 capsize=3, label= 'R at ' + r'$q_z$ = ' + np.str_(np.round(convert_pixel_to_q(xslicestart,yslicestart+np.absolute(ysliceend-yslicestart)//2)[2],decimals=3))
                 + r' $nm^{-1}$' )
#     plt.ylim(-50, 40)
    plt.ylabel(r'R($q_{y}$) $10^{-3}$ [$s^{-1}$]')
    plt.xlabel(r'$q_{//}$ [$nm^{-1}$]')
    plt.legend(loc='best')
    
    if save == 1:
        if filetimestamp == True:
            # current date and time
            now = datetime.now()
            # timestamp = datetime.timestamp(now)
            now = np.str_(now)
            now = now.replace('-','')
            now = now.replace(':','')
            now = now.replace(' ','')
            index = now.index('.')
            now = now[:index]
        else:
            now = ''

        print('Saving in respective folder.')

        directory_exists = os.path.isdir(data_dir)
        if directory_exists == False:
            os.makedirs(data_dir)

        fp = data_dir + '/R_vs_q@qz_prime=' + np.str_(np.round(convert_pixel_to_q(loop[1],y_avg)[2],decimals=2)) +  '_' + now + '.png'

        plt.savefig(fp,bbox_inches='tight') #
    
    plt.show()
######Plot R vs q// end##############################
    
    directory_exists = os.path.isdir(data_dir)
    if directory_exists == False:
        os.makedirs(data_dir)
    
    
    # from datetime import datetime
    # current date and time
    now = datetime.now()
    # timestamp = datetime.timestamp(now)
    now = str(now)
    now = now.replace('-','')
    now = now.replace(':','')
    now = now.replace(' ','')
    index = now.index('.')
    now = now[:index]
    
    fp = data_dir + '/'
    np.save(fp + 'Rs_' + now, Rs)
    np.save(fp + 'Is_' + now, Is)
    np.save(fp + 'qs_' + now, qs)
    np.save(fp + 'params_' + now, np.asarray(params_new))
    np.save(fp + 'params_std_' + now, np.asarray(params_std_new))
    np.save(fp + 'chi_' + now, np.asarray(chi_new))
    return(Rs,Is,qs,np.asarray(params_new),np.asarray(params_std_new),np.asarray(chi_new))




### New version, V1 based, using chi_sq to determine the fit ending frame
def read_and_get_R_along_q_parallel_tfinal_linfit_adv(Is,yslicestart,ysliceend,xslicestart,xsliceend,delx,startframe,endframe, p0_values, interpolate=False, save = 0, filetimestamp = True, deadpixel_index=[], linfit_start=200, linfit_step=100, linfit_end=2000, threshold_chi_sq = 5):
    """
     interpolating the modular gaps may yield better results
     
     this is a code where the R values are extracted by first plotting I vs t. here I vs t is for the same time frame for all wavenumbers

     the p0_values for the fitting are imported as an array, no need to restore the fitting p0_values
     
     in this:
     You will be able to get not only R, but also other fitting parameters. 
     it will save the final results as numpy files
     - Need to run visualize the data first!!! Here the start/end frame# is just for metadata storage.
     - First search the best fit ending time, by doing a linear exp. fit with an increasing fitting ending time
     - Using the chi_sq value to determine the good fitting ending time
     - linfit_start/step/end are the actual frame # for the search of good fitting ending time, step needs to be no smaller than the frame_separation value
     - Once the chi_sq of the search exceeds the threshold, the search stops. The cutoff index and the p0_values will rewind back to the time right before exceeding the threshold
     - BIG CHANGE: Introducing one more column for Rs (from 4 columns to 5). This column [4] is for storing the good fit ending frame (cutoff).
     - For q// range covering both negative and positive side, R extraction always try to start from high abs(q//) value to low value

     V0 UPDATED: *bad_frame_list_correct-startframe: now, if the startframe is not zero, it will correct the bad frame list accordingly

     V1 UPDATED:
     Data is not calculated in this function, but being calculated by the visualize function and delivered as Is into this function
     So, all the potential data corrections (bin, smooth, filter, ...) are handled in the visualize function, here is just focusing on fitting and R extraction
     Introduced a dead pixel index to skip the dead pixel for the R extraction
     params_new and params_std_new are stored as an array
    
    """

    import scipy as sp
    from scipy.optimize import least_squares
    
    
    loop = np.arange(xslicestart,xsliceend,delx)
    Rs = np.zeros((len(loop),5))
    qs = np.zeros((len(loop),1))
    params_new = []
    
    # Array to store fitting results
    params_new = [0] * len(loop)  # Create an array of the same length as loop
    params_std_new = [0] * len(loop)

    if deadpixel_index:
        for l in range(len(deadpixel_index)):
            params_new[deadpixel_index[l]] = [0,0,0]
            params_std_new[deadpixel_index[l]] = [0,0,0]
        
    chi_new = []
    to_delete_ = [] # for R
    pos = 0
    y_avg = (ysliceend-yslicestart)//2
    params_init = p0_values

    t_start = linfit_start//frame_separation #frame #
    skip = linfit_step//frame_separation #frame #
    t_final = linfit_end//frame_separation #frame #

########Exponential fit start#############################################
    for j in tqdm(np.delete(range(len(loop)),deadpixel_index)):
        # Loading p0_values for the fitting
############################################################
#####################for p0 reset###########################
############################################################
        # Check each row to see if its last element matches `j`
        print('j:',j)
        for row in params_init:
            if row[-1] == j:
                p0_values = row[:3]
#####################p0 reset ends#######################################
        
        # Load data
        y = Is[j,:,1]
        x = Is[j,:,0]

        #reset p0_values reservoir for good end-time search fit
        p0_values_tfinal = []
        p0_values_tfinal.append(p0_values)

        # Step 1: Calculate Exp. Fits w/ Increasing Final Time
        for i in range(t_start, t_final, skip):
            params_tfinal, params_covariance_tfinal = optimize.curve_fit(exponential_function, x[:i], y[:i], sigma = np.sqrt(y[:i]), p0=p0_values, maxfev=50000)
            std_deviations_tfinal = np.sqrt(np.diag(params_covariance_tfinal))
        
            # plt.figure()
            # plt.scatter(x[:i], y[:i], marker = '.', label=r'Intensity at $q_{//}$ in the unit of pixel = %s' %j*delx) 
            # plt.plot(x[:i], exponential_function(x[:i],params_tfinal[0], params_tfinal[1], params_tfinal[2]),color = 'r', label = 'Fitted function')
            # plt.ylabel('Intensity [A.U.]')
            # plt.xlabel('Time [s]')
            # plt.show()

            # Step 2: Calculate Chi_sq
            expected_frequences_tfinal = exponential_function(x[:i], params_tfinal[0], params_tfinal[1], params_tfinal[2])
            I_data_tfinal = y[:i]
            I_modeled_tfinal = expected_frequences_tfinal
            I_sigma_tfinal = np.sqrt(y[:i])
            chi_sq_tfinal = chi_squared_reduced(I_data_tfinal, I_modeled_tfinal, I_sigma_tfinal)
            # print(f"frame# = {i*frame_separation}, chi-squared statistic = {chi_sq_tfinal:1.2f}")
            # dof = 3
            # re_chi_sq = chi_squared_reduced(I_data, I_modeled, I_sigma, dof)
            # print(f"reduced chi-squared = {re_chi_sq:1.2f}")

            # print('p0 values:',p0_values)
            # print('params:',params_tfinal)
            p0_values = params_tfinal # for using the fitting params from the 1st iteration as the p0_values for the next iteration
            p0_values_tfinal.append(params_tfinal) ## store the params_tfinal into an array to access the params before the cutoff frames, p0_values_tfinal[-3] will be the frame before chi_sq exceeding the threshold
            # print('test',p0_values)

            # Step 3: Find cutoff index using Chi_sq
            cutoff = None
            threshold = threshold_chi_sq
            if chi_sq_tfinal>threshold:
                if i == t_start:
                    cutoff = i
                else:
                    cutoff = i-skip 
                print(f"frame# = {cutoff*frame_separation}, chi-squared statistic = {chi_sq_tfinal:1.2f}")
                break


        if cutoff is None:
            cutoff = len(y)  # Use all data if no cutoff found

        
        if cutoff == t_start:
            p0_values_R = p0_values_tfinal[-2]
        else:
            p0_values_R = p0_values_tfinal[-3]
            

        
        # Step 5: Fit exponential model to extract R to data up to cutoff
        print('p0 values for actual R extraction fit:', p0_values_R)
        params, params_covariance = optimize.curve_fit(exponential_function, x[:cutoff], y[:cutoff], sigma = np.sqrt(y[:cutoff]), p0=p0_values_R, maxfev=50000)
        std_deviations = np.sqrt(np.diag(params_covariance))
        Rs[pos,1] = params[1]
        Rs[pos,0] = convert_pixel_to_q(loop[j]+(delx)/2,(ysliceend-yslicestart)/2)[1]#(i+(delx)/2) #extract q... select the center pixel of the box to calculate q
        Rs[pos,2] = std_deviations[1]
        Rs[pos,4] = cutoff*frame_separation #good fit ending frame#
            
        # params_new.append(params)
        # params_std_new.append(std_deviations)
        params_new[j] = params
        params_std_new[j] = std_deviations
        expected_frequences= exponential_function(x[:cutoff], params[0], params[1], params[2])
        I_data = y[:cutoff]
        I_modeled = expected_frequences
        I_sigma = np.sqrt(y[:cutoff])
        chi_sq = chi_squared_reduced(I_data, I_modeled, I_sigma)
        print(f"chi-squared statistic = {chi_sq:1.2f}")
        dof = 3
        re_chi_sq = chi_squared_reduced(I_data, I_modeled, I_sigma, dof)
        print(f"reduced chi-squared = {re_chi_sq:1.2f}")
        chi_sq_sp = sp.stats.chisquare(I_data, np.sum(I_data)/np.sum(I_modeled)*I_modeled)
        print(f"chi-squared scipy = {chi_sq_sp[0]:1.2f}")
        # normalized_chi = (sp.stats.chisquare(y[:cutoff+1], f_exp=expected_frequences)[0])/(len(x[:cutoff+1]])-3)
        # chi_new.append(normalized_chi)
        pos += 1
        Rs[0,3] = yslicestart
        p0_values = params_new[j]
        print(f"q// number: {j}, Cutoff index: {cutoff*frame_separation}")
        
        
        ############################################################
        ############################################################
        
        plt.figure()
        plt.scatter(x[:cutoff], y[:cutoff], marker = '.', label=r'Intensity at $q_{//}$ in the unit of pixel = %s' %j*delx) 
        plt.plot(x[:cutoff], exponential_function(x[:cutoff],params[0], params[1], params[2]),color = 'r', label = 'Fitted function')
        plt.ylabel('Intensity [A.U.]')
        plt.xlabel('Time [s]')
        plt.title('$q_{//}$:' + np.str_(np.round(convert_pixel_to_q(loop[j],y_avg)[1],decimals=2)))
    
    
        if save == 1:
            if filetimestamp == True:
                # current date and time
                now = datetime.now()
                # timestamp = datetime.timestamp(now)
                now = np.str_(now)
                now = now.replace('-','')
                now = now.replace(':','')
                now = now.replace(' ','')
                index = now.index('.')
                now = now[:index]
            else:
                now = ''
        
            print('Saving in respective folder.')
        
            directory_exists = os.path.isdir(data_dir + '%s_'%(uid) +'/' + 'static_analysis/' + '/I_vs_t/' + np.str_(np.round(convert_pixel_to_q(loop[1],y_avg)[2],decimals=2)) + '_fits/')
            if directory_exists == False:
                os.makedirs(data_dir + '%s_'%(uid) +'/' + 'static_analysis/' + '/I_vs_t/' + np.str_(np.round(convert_pixel_to_q(loop[1],y_avg)[2],decimals=2)) + '_fits/')
        
            fp = data_dir + '%s_'%(uid) +'/' + 'static_analysis/' + '/I_vs_t/' + np.str_(np.round(convert_pixel_to_q(loop[1],y_avg)[2],decimals=2)) + '_fits/I_vs_t_q=%s'%(np.str_(np.round(convert_pixel_to_q(loop[j],y_avg)[1],decimals=2))) + '_fits_' + now + '.png'
        
            plt.savefig(fp,bbox_inches='tight') #
        
        plt.show()
#########Exponential fit end#############################################



    #write the set parameters into your Rs
    Rs[0,3] = yslicestart
    Rs[1,3] = ysliceend
    Rs[2,3] = xslicestart
    Rs[3,3] = xsliceend
    Rs[4,3] = delx
    Rs[5,3] = startframe
    Rs[6,3] = endframe
    Rs[7,3] = interpolate*1
    
######Plot R vs q// start############################
    R_copy = Rs
    print(R_copy)
    to_delete = []
    # for i in tqdm(range(int(len(R_copy[:,1])))):
    #     # if (np.abs(R_copy[:,1][i]))/4 < np.abs(R_copy[:,2][i]): #delete those with high errors here choosing 1/3 
    #     if (np.abs(R_copy[:,1][i]))/2 < np.abs(R_copy[:,2][i]): #delete those with high errors here choosing 1/3 
    #         to_delete.append(i)
    #     print(to_delete)

    R_copy = np.delete(R_copy,to_delete,0)
    print(R_copy)
    
    plt.figure()
    plt.errorbar(R_copy[:,0], R_copy[:,1]*1E3,yerr=R_copy[:,2]*1E3, color='black', fmt='.k', ecolor='lightgray', elinewidth=1, 
                 capsize=3, label= 'R at ' + r'$q_z$ = ' + np.str_(np.round(convert_pixel_to_q(xslicestart,yslicestart+np.absolute(ysliceend-yslicestart)//2)[2],decimals=3))
                 + r' $nm^{-1}$' )
#     plt.ylim(-50, 40)
    plt.ylabel(r'R($q_{y}$) $10^{-3}$ [$s^{-1}$]')
    plt.xlabel(r'$q_{//}$ [$nm^{-1}$]')
    plt.legend(loc='best')
    
    if save == 1:
        if filetimestamp == True:
            # current date and time
            now = datetime.now()
            # timestamp = datetime.timestamp(now)
            now = np.str_(now)
            now = now.replace('-','')
            now = now.replace(':','')
            now = now.replace(' ','')
            index = now.index('.')
            now = now[:index]
        else:
            now = ''

        print('Saving in respective folder.')

        directory_exists = os.path.isdir(data_dir)
        if directory_exists == False:
            os.makedirs(data_dir)

        fp = data_dir + '/R_vs_q@qz_prime=' + np.str_(np.round(convert_pixel_to_q(loop[1],y_avg)[2],decimals=2)) +  '_' + now + '.png'

        plt.savefig(fp,bbox_inches='tight') #
    
    plt.show()
######Plot R vs q// end##############################
    
    directory_exists = os.path.isdir(data_dir)
    if directory_exists == False:
        os.makedirs(data_dir)
    
    
    # from datetime import datetime
    # current date and time
    now = datetime.now()
    # timestamp = datetime.timestamp(now)
    now = str(now)
    now = now.replace('-','')
    now = now.replace(':','')
    now = now.replace(' ','')
    index = now.index('.')
    now = now[:index]
    
    fp = data_dir + '/'
    np.save(fp + 'Rs_' + now, Rs)
    np.save(fp + 'Is_' + now, Is)
    np.save(fp + 'qs_' + now, qs)
    np.save(fp + 'params_' + now, np.asarray(params_new))
    np.save(fp + 'params_std_' + now, np.asarray(params_std_new))
    np.save(fp + 'chi_' + now, np.asarray(chi_new))
    return(Rs,Is,qs,np.asarray(params_new),np.asarray(params_std_new),np.asarray(chi_new))


    

### Old version, V0
def read_and_get_R_along_q_parallel(img,yslicestart,ysliceend,xslicestart,xsliceend,delx,startframe,endframe, I0_bottom,I0_top,I0_left,I0_right, p0_values, interpolate=False, Structure_factor_correction = 1, robust_fit = False, save = 0, filetimestamp = True, sg = False, box_size = 59, polynomial_order = 1, I0_normalization = True, ion_flux_normalization_factor=1e0,ion_flux_correct = False, ion_flux_p0_values = [0.67301054, -0.0014, 1.77E12], deadpixelMaxI = 4294967295, N_deadpixel = 1, I0=[], I0_factor=1):
    """
     interpolating the modular gaps may yield better results
     
     this is a code where the R values are extracted by first plotting I vs t. here I vs t is for the same time frame for all wavenumbers

     the p0_values for the fitting are imported as an array, no need to restore the fitting p0_values
     
     in this:
     You will be able to get not only R, but also other fitting parameters. 
     it will save the final results as numpy files

     UPDATED: *bad_frame_list_correct-startframe: now, if the startframe is not zero, it will correct the bad frame list accordingly
    
    """
    #define an empty list for params, params-std and chi. those will correspond to R. the outputs will have the same data structure as the read_and_get_R_along_q_parallel_chi_optimized
    import scipy as sp
    from scipy.optimize import least_squares
    
    
    loop = np.arange(xslicestart,xsliceend,delx)
    Is=np.zeros((len(loop),endframe-startframe-len(bad_frame_list_correct),2))
    pos = 0
    y_avg = (ysliceend-yslicestart)//2

    if ion_flux_correct:
        if bad_frame_list_correct.any():
            for i in tqdm(np.delete(range(startframe,endframe),bad_frame_list_correct-startframe)):
            # for i in tqdm(range(startframe,endframe)):
                image = img[i]
                
                #interpolate the gaps
                if interpolate:
                    import pandas
                    df = pandas.DataFrame(image)
                    mask_df = pandas.DataFrame(mask)
                    mask_df = mask_df.replace(0,np.nan)
                    df = df*mask_df
                    df = df.interpolate(method='linear', limit_direction='forward', limit = 15, axis=1) #along x
                    df = df.interpolate(method='linear', limit_direction='backward', axis=0) #along y
                    df = df.replace(np.nan,0)
                    image = df.values
                
                for j in range(len(loop)):
                    ion_flux = exponential_function(pos*datatakingtime, ion_flux_p0_values[0], ion_flux_p0_values[1], ion_flux_p0_values[2])
                    if pos == 0:
                        Is[j,pos,0] = datatakingtime*ion_flux #labelling time since it will be useful for fitting with log later .. use either i or pos here
                    Is[j,pos,0] = Is[j,pos-1,0] + datatakingtime*ion_flux #labelling time since it will be useful for fitting with log later .. use either i or pos here
                    Is[j,pos,1] = Structure_factor_correction*(np.sum(image[yslicestart:ysliceend,loop[j]:loop[j]+delx]))
                    if Is[j,pos,1] > 1E9:
                        Is[j,pos,1] = Is[j,pos,1] - N_deadpixel * deadpixelMaxI
                    if I0_normalization:
                        Is[j,pos,1] = Is[j,pos,1]/(I0_factor*np.sum(image[I0_bottom:I0_top,I0_left:I0_right])/((I0_top-I0_bottom)*(I0_right-I0_left)))
                pos += 1
        else:
            for i in tqdm(range(startframe,endframe)):
                image = img[i]
                
                #interpolate the gaps
                if interpolate:
                    import pandas
                    df = pandas.DataFrame(image)
                    mask_df = pandas.DataFrame(mask)
                    mask_df = mask_df.replace(0,np.nan)
                    df = df*mask_df
                    df = df.interpolate(method='linear', limit_direction='forward', limit = 15, axis=1) #along x
                    df = df.interpolate(method='linear', limit_direction='backward', axis=0) #along y
                    df = df.replace(np.nan,0)
                    image = df.values
                
                for j in range(len(loop)):
                    ion_flux = exponential_function(pos*datatakingtime, ion_flux_p0_values[0], ion_flux_p0_values[1], ion_flux_p0_values[2])
                    if pos == 0:
                        Is[j,pos,0] = datatakingtime*ion_flux #labelling time since it will be useful for fitting with log later .. use either i or pos here
                    Is[j,pos,0] = Is[j,pos-1,0] + datatakingtime*ion_flux #labelling time since it will be useful for fitting with log later .. use either i or pos here
                    Is[j,pos,1] = Structure_factor_correction*(np.sum(image[yslicestart:ysliceend,loop[j]:loop[j]+delx]))
                    if Is[j,pos,1] > 1E9:
                        Is[j,pos,1] = Is[j,pos,1] - N_deadpixel * deadpixelMaxI
                    if I0_normalization:
                        Is[j,pos,1] = Is[j,pos,1]/(I0_factor*np.sum(image[I0_bottom:I0_top,I0_left:I0_right])/((I0_top-I0_bottom)*(I0_right-I0_left)))
                pos += 1
    else:
        if bad_frame_list_correct.any():
            for i in tqdm(np.delete(range(startframe,endframe),bad_frame_list_correct-startframe)):
            # for i in tqdm(range(startframe,endframe)):
                image = img[i]
                
                #interpolate the gaps
                if interpolate:
                    import pandas
                    df = pandas.DataFrame(image)
                    mask_df = pandas.DataFrame(mask)
                    mask_df = mask_df.replace(0,np.nan)
                    df = df*mask_df
                    df = df.interpolate(method='linear', limit_direction='forward', limit = 15, axis=1) #along x
                    df = df.interpolate(method='linear', limit_direction='backward', axis=0) #along y
                    df = df.replace(np.nan,0)
                    image = df.values
                
                for j in range(len(loop)):
                    Is[j,pos,0] = pos*datatakingtime #labelling time since it will be useful for fitting with log later .. use either i or pos here
                    Is[j,pos,1] = Structure_factor_correction*(np.sum(image[yslicestart:ysliceend,loop[j]:loop[j]+delx]))
                    if Is[j,pos,1] > 1E9:
                        Is[j,pos,1] = Is[j,pos,1] - N_deadpixel * deadpixelMaxI
                    if I0_normalization:
                        Is[j,pos,1] = Is[j,pos,1]/(I0_factor*np.sum(image[I0_bottom:I0_top,I0_left:I0_right])/((I0_top-I0_bottom)*(I0_right-I0_left)))

                pos += 1
        else:
            for i in tqdm(range(startframe,endframe)):
                image = img[i]
                
                #interpolate the gaps
                if interpolate:
                    import pandas
                    df = pandas.DataFrame(image)
                    mask_df = pandas.DataFrame(mask)
                    mask_df = mask_df.replace(0,np.nan)
                    df = df*mask_df
                    df = df.interpolate(method='linear', limit_direction='forward', limit = 15, axis=1) #along x
                    df = df.interpolate(method='linear', limit_direction='backward', axis=0) #along y
                    df = df.replace(np.nan,0)
                    image = df.values
                
                for j in range(len(loop)):
                    Is[j,pos,0] = pos*datatakingtime #labelling time since it will be useful for fitting with log later .. use either i or pos here
                    Is[j,pos,1] = Structure_factor_correction*(np.sum(image[yslicestart:ysliceend,loop[j]:loop[j]+delx]))
                    if Is[j,pos,1] > 1E9:
                        Is[j,pos,1] = Is[j,pos,1] - N_deadpixel * deadpixelMaxI
                    if I0_normalization:
                        Is[j,pos,1] = Is[j,pos,1]/(I0_factor*np.sum(image[I0_bottom:I0_top,I0_left:I0_right])/((I0_top-I0_bottom)*(I0_right-I0_left)))

                pos += 1
        
    if sg:
        for i in range(len(loop)):
            Is[i,:,1] = sg1(Is[i,:,1], window_length = box_size, polyorder = polynomial_order)
            
    Rs = np.zeros((len(loop),4))
    qs = np.zeros((len(loop),1))
    params_new = []
    params_std_new = []
    chi_new = []
    to_delete_ = []
    pos = 0
    # params_init = [1.3, 0.04,0.1]
    params_init = p0_values

############################################################
#####################old version start######################
############################################################
#     for i in tqdm(range(len(loop))):
#         qs[pos,0] = convert_pixel_to_q(loop[i]+(delx)/2,(ysliceend-yslicestart)/2)[1]#(i+(delx)/2) #extract q... select the center pixel of the box to calculate q
#         try:
#             if robust_fit == True:
#                 res_soft_l1 = least_squares(Residual_expfun, np.array(p0_values), loss='soft_l1', f_scale=0.8, args=(Is[i,:,0], Is[i,:,1])) #for loss choose either 'soft_l1' or 'cauchy'
#                 params, std_deviations = [*res_soft_l1.x], [0,0] # can't compute error by fitting this way
#             else:
#                 params, params_covariance = optimize.curve_fit(exponential_function, Is[i,:,0], Is[i,:,1], sigma = np.sqrt(Is[i,:,1]), p0=p0_values)
#                 std_deviations = np.sqrt(np.diag(params_covariance))
#             Rs[pos,1] = params[1]
#             Rs[pos,0] = convert_pixel_to_q(loop[i]+(delx)/2,(ysliceend-yslicestart)/2)[1]#(i+(delx)/2) #extract q... select the center pixel of the box to calculate q
#             Rs[pos,2] = std_deviations[1]
            
#             params_new.append(params)
#             params_std_new.append(std_deviations)
#             expected_frequences= exponential_function(Is[i,:,0], params[0], params[1], params[2])
#             normalized_chi = (sp.stats.chisquare(Is[i,:,1], f_exp=expected_frequences)[0])/(len(Is[i,:,0])-3)
#             chi_new.append(normalized_chi)
# #             p0_values = params # use the previous result
            
#             pos +=  1
#         except RuntimeError:
#             try:
#                 if robust_fit == True:
#                     res_soft_l1 = least_squares(Residual_expfun, np.array([p0_values[0], (-1)*p0_values[1],p0_values[2]]), loss='soft_l1', f_scale=0.8, args=(Is[i,:,0], Is[i,:,1])) #for loss choose either 'soft_l1' or 'cauchy'
#                     params, std_deviations = [*res_soft_l1.x], [0,0] # can't compute error by fitting this way
#                 else:
#                     params, params_covariance = optimize.curve_fit(exponential_function, Is[i,:,0], Is[i,:,1], sigma = np.sqrt(Is[i,:,1]), p0=[p0_values[0], (-1)*p0_values[1],p0_values[2]])
#                     std_deviations = np.sqrt(np.diag(params_covariance))
#                 Rs[pos,1] = params[1]
#                 Rs[pos,0] = convert_pixel_to_q(loop[i]+(delx)/2,(ysliceend-yslicestart)/2)[1]#(i+(delx)/2) #extract q... select the center pixel of the box to calculate q
#                 Rs[pos,2] = std_deviations[1]
                
#                 params_new.append(params)
#                 params_std_new.append(std_deviations)
#                 expected_frequences= exponential_function(Is[i,:,0], params[0], params[1], params[2])
#                 normalized_chi = (sp.stats.chisquare(Is[i,:,1], f_exp=expected_frequences)[0])/(len(Is[i,:,0])-3)
#                 chi_new.append(normalized_chi)
# #                 p0_values = params # use the previous result
                
#                 pos +=  1
#             except RuntimeError:
# #                 None #let's not delete the Rs so that we keep the same dimension for Rs, Is, qs
#                 to_delete_.append(pos)
#                 pos +=  1
#     Is = np.delete(Is, to_delete_, 0)# delete at last to avoid interfering with the loop
#     Rs = np.delete(Rs, to_delete_, 0)
#     qs = np.delete(qs, to_delete_, 0)
############################################################
#####################old version end########################
############################################################


##Exponential fit start#############################################
    for i in tqdm(range(len(loop))):
############################################################
#####################for p0 reset###########################
############################################################
        # Check each row to see if its last element matches `i`
        print('i:',i)
        for row in params_init:
            if row[-1] == i:
                p0_values = row[:3]
        
#####Old version starts#####
#         if i == fit_param_reset_number:
#             if custom_fit_param_reset:
#                 p0_values = p0_values_custom
#             else:
#                 p0_values = params_init
#         else:
#             p0_values = params_new[i]
        
#         # if i == 14:
#         #     # p0_values = [-10.96383363e+01, -0.38337995e-04,  1.94469993e+02]
#         #     p0_values = [ -10.96383363e+01, -0.38337995e-16,  1.94469993e+02]
        
# #         ##applying a new initial guess, when q changes sign start, manually picked##########
# #         if i == 8:
# #             p0_values = [200.37,-0.003, 170]
            
# #         if i == 17:
# #             p0_values = [7.37, -0.001, 38]
#         ##end##########
#####Old version ends########

#####################p0 reset ends#######################################
        
        print(p0_values)
        params, params_covariance = optimize.curve_fit(exponential_function, Is[i,:,0], Is[i,:,1], sigma = np.sqrt(Is[i,:,1]), p0=p0_values, maxfev=50000)
        std_deviations = np.sqrt(np.diag(params_covariance))
        Rs[pos,1] = params[1]
        Rs[pos,0] = convert_pixel_to_q(loop[i]+(delx)/2,(ysliceend-yslicestart)/2)[1]#(i+(delx)/2) #extract q... select the center pixel of the box to calculate q
        Rs[pos,2] = std_deviations[1]
            
        params_new.append(params)
        params_std_new.append(std_deviations)
        expected_frequences= exponential_function(Is[i,:,0], params[0], params[1], params[2])
        I_data = Is[i,:,1]
        I_modeled = expected_frequences
        I_sigma = np.sqrt(Is[i,:,1])
        chi_sq = chi_squared_reduced(I_data, I_modeled, I_sigma)
        print(f"chi-squared statistic = {chi_sq:1.2f}")
        dof = 3
        re_chi_sq = chi_squared_reduced(I_data, I_modeled, I_sigma, dof)
        print(f"reduced chi-squared = {re_chi_sq:1.2f}")
        chi_sq_sp = sp.stats.chisquare(I_data, np.sum(I_data)/np.sum(I_modeled)*I_modeled)
        print(f"chi-squared scipy = {chi_sq_sp[0]:1.2f}")
        # normalized_chi = (sp.stats.chisquare(Is[i,:,1], f_exp=expected_frequences)[0])/(len(Is[i,:,0])-3)
        # chi_new.append(normalized_chi)
        pos += 1
        Rs[0,3] = yslicestart
        p0_values = params_new[i]
        print(i)
        # print(params_new)
        # print(params_new[i])


############################################################
############################################################
        
        plt.figure()
        plt.scatter(Is[i,:,0], Is[i,:,1], marker = '.', label=r'Intensity at $q_{//}$ in the unit of pixel = %s' %i*delx) 
        plt.plot(Is[i,:,0], exponential_function(Is[i,:,0],params[0], params[1], params[2]),color = 'r', label = 'Fitted function')
        plt.ylabel('Intensity [A.U.]')
        plt.xlabel('Time [s]')
        plt.title('$q_{//}$:' + np.str_(np.round(convert_pixel_to_q(loop[i],y_avg)[1],decimals=2)))
        
        if save == 1:
            if filetimestamp == True:
                # current date and time
                now = datetime.now()
                # timestamp = datetime.timestamp(now)
                now = np.str_(now)
                now = now.replace('-','')
                now = now.replace(':','')
                now = now.replace(' ','')
                index = now.index('.')
                now = now[:index]
            else:
                now = ''

            print('Saving in respective folder.')

            directory_exists = os.path.isdir(data_dir + '/I_vs_t/' + np.str_(np.round(convert_pixel_to_q(loop[1],y_avg)[2],decimals=2)) + '_fits/')
            if directory_exists == False:
                os.makedirs(data_dir + '/I_vs_t/' + np.str_(np.round(convert_pixel_to_q(loop[1],y_avg)[2],decimals=2)) + '_fits/')

            fp = data_dir + '/I_vs_t/' + np.str_(np.round(convert_pixel_to_q(loop[1],y_avg)[2],decimals=2)) + '_fits/I_vs_t_q=%s'%(np.str_(np.round(convert_pixel_to_q(loop[i],y_avg)[1],decimals=2))) + '_fits_' + now + '.png'

            plt.savefig(fp,bbox_inches='tight') #
        
        plt.show()
    
    ##Exponential fit end#############################################


    #write the set parameters into your Rs
    Rs[0,3] = yslicestart
    Rs[1,3] = ysliceend
    Rs[2,3] = xslicestart
    Rs[3,3] = xsliceend
    Rs[4,3] = delx
    Rs[5,3] = startframe
    Rs[6,3] = endframe
    Rs[7,3] = interpolate*1
    
    ##Plot R vs q// start############################
    R_copy = Rs
    print(R_copy)
    to_delete = []
    # for i in tqdm(range(int(len(R_copy[:,1])))):
    #     # if (np.abs(R_copy[:,1][i]))/4 < np.abs(R_copy[:,2][i]): #delete those with high errors here choosing 1/3 
    #     if (np.abs(R_copy[:,1][i]))/2 < np.abs(R_copy[:,2][i]): #delete those with high errors here choosing 1/3 
    #         to_delete.append(i)
    #     print(to_delete)

    R_copy = np.delete(R_copy,to_delete,0)
    print(R_copy)
    
    plt.figure()
    plt.errorbar(R_copy[:,0], R_copy[:,1]*1E3,yerr=R_copy[:,2]*1E3, color='black', fmt='.k', ecolor='lightgray', elinewidth=1, 
                 capsize=3, label= 'R at ' + r'$q_z$ = ' + np.str_(np.round(convert_pixel_to_q(xslicestart,yslicestart+np.absolute(ysliceend-yslicestart)//2)[2],decimals=3))
                 + r' $nm^{-1}$' )
#     plt.ylim(-50, 40)
    plt.ylabel(r'R($q_{y}$) $10^{-3}$ [$s^{-1}$]')
    plt.xlabel(r'$q_{//}$ [$nm^{-1}$]')
    plt.legend(loc='best')
    
    if save == 1:
        if filetimestamp == True:
            # current date and time
            now = datetime.now()
            # timestamp = datetime.timestamp(now)
            now = np.str_(now)
            now = now.replace('-','')
            now = now.replace(':','')
            now = now.replace(' ','')
            index = now.index('.')
            now = now[:index]
        else:
            now = ''

        print('Saving in respective folder.')

        directory_exists = os.path.isdir(data_dir)
        if directory_exists == False:
            os.makedirs(data_dir)

        fp = data_dir + '/R_vs_q@qz_prime=' + np.str_(np.round(convert_pixel_to_q(loop[1],y_avg)[2],decimals=2)) +  '_' + now + '.png'

        plt.savefig(fp,bbox_inches='tight') #
    
    plt.show()
    ##Plot R vs q// end##############################
    
    directory_exists = os.path.isdir(data_dir)
    if directory_exists == False:
        os.makedirs(data_dir)
    
    
    # from datetime import datetime
    # current date and time
    now = datetime.now()
    # timestamp = datetime.timestamp(now)
    now = str(now)
    now = now.replace('-','')
    now = now.replace(':','')
    now = now.replace(' ','')
    index = now.index('.')
    now = now[:index]
    
    fp = data_dir + '/'
    np.save(fp + 'Rs_' + now, Rs)
    np.save(fp + 'Is_' + now, Is)
    np.save(fp + 'qs_' + now, qs)
    np.save(fp + 'params_' + now, np.asarray(params_new))
    np.save(fp + 'params_std_' + now, np.asarray(params_std_new))
    np.save(fp + 'chi_' + now, np.asarray(chi_new))
    return(Rs,Is,qs,np.asarray(params_new),np.asarray(params_std_new),np.asarray(chi_new))


############################################################################################################
# #######   xxxxxxxxxx  Get R (by exp fit) & plot R vs q// @given ROI end   xxxxxxxxxxxx ############
# ###########################################################################################################



############################################################################################################
# #######   xxxxxxxxxx Plot & fit R vs q// @given ROI start   xxxxxxxxxxxx ############
# ###########################################################################################################

def long_wave_form(q,Sy,B):
    return -B*(q**4)-Sy*(q**2)

def Rwithorchard(q,Sy,A,h0):
    Q = q*h0
    return -Sy*(q**2)-A*((Q*(np.sinh(2*Q)-2*Q))/(1+2*(Q**2)+np.cosh(2*Q)))

def plotandfit_R(Rs_list,name_list = [], colors_select = [], manual_name = '', use_errors = True, long_wave=True, long_wave_restrict=False,long_wave_sy = -11.2, param_lw_bounds = ([-np.inf, 0],[np.inf, np.inf]), param_lw_restrict_bounds=([0],[np.inf]), orchard=True,orchard_restrict=False,orchard_sy= 0,orchard_h0=0, orchard_po = [300.03,0.2],orchard_bounds=([-np.inf,0,0],[np.inf,np.inf,np.inf]), param_orchard_restrict_bounds=([0,0],[np.inf,np.inf]),savefigure=0,params_decimal=2,label_qmax=False):    
    length_oflist = len(Rs_list)
    plt.figure()
    
    for j in range(length_oflist):
        Rs = Rs_list[j]
        #write the set parameters into your Rs
        yslicestart,ysliceend,xslicestart,xsliceend,delx,startframe,endframe,interpolate, chi_end_frame, increment = 0,0,0,0,0,0,0,0,0,0
        yslicestart = Rs[0,3]
        ysliceend = Rs[1,3]
        xslicestart = Rs[2,3] 
        xsliceend = Rs[3,3] 
        delx = Rs[4,3] 
        startframe = Rs[5,3] 
        endframe = Rs[6,3] 
        interpolate = Rs[7,3] 
        chi_end_frame = Rs[8,3]  # won't be included in all Rs
        increment = Rs[9,3]  # won't be included in all Rs


        R_copy = Rs
        to_delete = []
        for i in range(int(len(R_copy[:,1]))):
            if (np.abs(R_copy[:,1][i]))/4 < np.abs(R_copy[:,2][i]): #delete those with high errors here choosing 1/3 
                to_delete.append(i)

        R_copy = np.delete(R_copy,to_delete,0)

        R = R_copy
        
        
        #pick different colors for each error bar plot
        if len(colors_select) == 0:
            colors_select = plt.cm.rainbow(np.linspace(0, 1, len(Rs_list)))

        if len(name_list) == 0:
            plt.errorbar(R[:,0], R[:,1]*1E3,yerr=R[:,2]*1E3, fmt='.k', color='black', ecolor='lightgray', elinewidth=1, capsize=3, label= r'R($q_{||}$) at $q_z$ = ' + np.str_(np.round(convert_pixel_to_q(xslicestart,yslicestart+np.absolute(ysliceend-yslicestart)//2)[2],decimals=3)) + ' ' + r'nm$^{-1}$' ) #
        else:
            plt.errorbar(R[:,0], R[:,1]*1E3,yerr=R[:,2]*1E3,color=colors_select[j], fmt='.', ecolor='lightgray', elinewidth=1, capsize=3,label= name_list[j] + r'R($q_{||}$) at $q_z$ = ' + np.str_(np.round(convert_pixel_to_q(xslicestart,yslicestart+np.absolute(ysliceend-yslicestart)//2)[2],decimals=3)) + ' ' + r'nm$^{-1}$' ) #, 
            print('here')
    #     param_orchard_bounds=([-np.inf,0,0],[np.inf,np.inf,2])
    #     param_orchard_bounds_2=([0,0],[np.inf,100])

    #     param_lw_bounds = ([-np.inf, 0],[np.inf, np.inf])
    #     param_lw_bounds_2=([0],[np.inf])


        if use_errors:
            errors = R[:,2]
        else:
            errors = None
        param_orchard_bounds = orchard_bounds 





    #     param_bounds=([-np.inf,-np.inf,-np.inf],[np.inf,np.inf,np.inf])
    
    
        # now replace R[:,0] with a more finely spaced array for better plotting
        q_pll = np.linspace(R[:,0][0],R[:,0][-1],num=100)
        if long_wave:
            if long_wave_restrict:
                Sy = long_wave_sy #here setting things brute force
                params, params_covariance = optimize.curve_fit(lambda q, B: long_wave_form(q, B, Sy), R[:,0], R[:,1], sigma = errors, bounds= param_lw_restrict_bounds) 
                params_covariance_std_deviations = np.sqrt(np.diag(params_covariance))
                plt.plot(q_pll, long_wave_form(q_pll, params[0],Sy)*1E3,label=r'$- S_{y}q^{2} - Bq^{4}$ fit:' + '\n'+ r'$S_y$ = {0}'.format(np.round(Sy,decimals=params_decimal)) + r' nm$^2$/s, B = {0}'.format(np.round(params,decimals=params_decimal))+ r' nm$^4$/s.')
                text = ' \n Sy = {0}'.format(Sy) + ', B = {0}'.format(params)+ ' nm^2/s nm^4/s. 1std = {0}'.format(params_covariance_std_deviations)
            else:

                params, params_covariance = optimize.curve_fit(long_wave_form, R[:,0], R[:,1], sigma = errors, bounds = param_lw_bounds )#, p0=[1.4,21]) #lambda q, B: long_wave_form(q, B, Sy), R[:,0], R[:,1], p0=[2]) 
                params_covariance_std_deviations = np.sqrt(np.diag(params_covariance))
                plt.plot(q_pll, long_wave_form(q_pll, params[0],params[1])*1E3,label=r'$- S_{y}q^{2} - Bq^{4}$ fit:' + '\n'+ r'$S_y$ = {0} $\pm$ {1:.2f}'.format(np.round(params[0],decimals=params_decimal),params_covariance_std_deviations[0]) + r' nm$^2$/s, '+ '\n'+'B = {0} $\pm$ {1:.2f}'.format(np.round(params[1],decimals=params_decimal),params_covariance_std_deviations[1])+ r' nm$^4$/s') 
                text = ' \n [Sy, B] = {0}'.format(params)+ 'nm^2/s nm^4/s. 1std = {0}'.format(params_covariance_std_deviations)

        if orchard:
            if orchard_restrict:
                
                if orchard_h0 == 0 and orchard_sy !=0:
                    Sy = orchard_sy #here setting things brute force
                    paramsOrchard, params_covarianceOrchard = optimize.curve_fit(lambda q, A, h0: Rwithorchard(q,Sy,A,h0), R[:,0], R[:,1], sigma = errors, p0=orchard_po, bounds = param_orchard_restrict_bounds) 
                    params_covarianceOrchard_std_deviations = np.sqrt(np.diag(params_covarianceOrchard))
                    plt.plot(q_pll, Rwithorchard(q_pll, Sy, paramsOrchard[0], paramsOrchard[1])*1E3,label= r'Orchard Term fit: $S_y$ = {0}'.format(np.round(orchard_sy,decimals=params_decimal)) + r' nm$^2/s$' +', A = {0}'.format(np.round(paramsOrchard[0],decimals=params_decimal)) + r' s^${-1}$, $h_0$ =' + ' {0}'.format(np.round(paramsOrchard[1],decimals=2)) + ' nm')
                    text += '\n Sy = {0}'.format(orchard_sy) + ' , [A, h0] = {0}'.format(paramsOrchard) + 'nm^2/s  s^-1  nm. 1std = {0}'.format(params_covarianceOrchard_std_deviations)
                
                if orchard_h0 != 0 and orchard_sy ==0:
                    h0 = orchard_h0 #here setting things brute force
                    paramsOrchard, params_covarianceOrchard = optimize.curve_fit(lambda q, Sy, A: Rwithorchard(q,Sy,A,h0), R[:,0], R[:,1], sigma = errors, p0=orchard_po, bounds = param_orchard_restrict_bounds) 
                    params_covarianceOrchard_std_deviations = np.sqrt(np.diag(params_covarianceOrchard))
                    plt.plot(q_pll, Rwithorchard(q_pll, paramsOrchard[0], paramsOrchard[1],h0)*1E3,label= r'Orchard Term fit: $S_y$ = {0}'.format(np.round(paramsOrchard[0],decimals=params_decimal)) + r' $nm^2/s$' +', A = {0}'.format(np.round(paramsOrchard[1],decimals=params_decimal)) + r' $s^{-1}$, $h_0$ =' + ' {0}'.format(np.round(h0,decimals=2)) + ' nm')
                    text += '\n h0 = {0}'.format(h0) + ' , [Sy, A] = {0}'.format(paramsOrchard) + 'nm nm^2/s  s^-1. 1std = {0}'.format(params_covarianceOrchard_std_deviations)
                
                
            else:
                paramsOrchard, params_covarianceOrchard = optimize.curve_fit(Rwithorchard, R[:,0], R[:,1], sigma = errors, bounds = param_orchard_bounds) #, p0=[10.29, 10.84,0.51]
                params_covarianceOrchard_std_deviations = np.sqrt(np.diag(params_covarianceOrchard))
                plt.plot(q_pll, Rwithorchard(q_pll, paramsOrchard[0], paramsOrchard[1],paramsOrchard[2] )*1E3,label=r'Orchard Term fit: $S_y$ = {0}'.format(np.round(paramsOrchard[0],decimals=params_decimal)) + r' $nm^2/s$' +', A = {0}'.format(np.round(paramsOrchard[1],decimals=params_decimal)) + r' $s^{-1}$, $h_0$ =' + ' {0}'.format(np.round(paramsOrchard[2],decimals=2)) + ' nm')
                text += '\n [Sy, A, h0] = {0}'.format(paramsOrchard) + 'nm^2/s  s^-1  nm. 1std = {0}'.format(params_covarianceOrchard_std_deviations)

        #compute q_max
        q_max = np.sqrt(np.abs(params[0])/(2*params[1]))
        
        if label_qmax:
            #label on the right positive region 
            plt.annotate(r'$q_{max}$ = ' + np.str_(np.round(q_max,decimals=2)) + r' nm$^{-1}$' +'\nR = ' + np.str_(np.round(long_wave_form(q_max,params[0],params[1])*1E3,decimals=2)) + r' $\times$ $10^{-3}$ s$^{-1}$',xy=(q_max, long_wave_form(q_max,params[0],params[1])*1E3), xycoords='data',xytext=(-80, -90), textcoords='offset points', fontsize=13,arrowprops=dict(arrowstyle="->", connectionstyle="arc3,rad=.1"))
            #label on the left -- negative region 
            plt.annotate(r'$q_{max}$ = ' + np.str_(np.round(-1*q_max,decimals=2)) + r' nm$^{-1}$' +'\nR = ' + np.str_(np.round(long_wave_form(q_max,params[0],params[1])*1E3,decimals=2)) + r' $\times$ $10^{-3}$ s$^{-1}$',xy=(-1*q_max, long_wave_form(q_max,params[0],params[1])*1E3), xycoords='data',xytext=(-50, -90), textcoords='offset points', fontsize=13,arrowprops=dict(arrowstyle="->", connectionstyle="arc3,rad=.1")) # = \sqrt{\frac{\left| S_y \right|}{2B}} 
        plt.ylabel(r'R($q_{||}$) $10^{-3}$ [s$^{-1}$]')
        plt.xlabel(r'$q_{||}$ [nm$^{-1}$]')
        
        # if length_oflist > 1:
        #     plt.legend(loc='center left', bbox_to_anchor=(1, 0.5))
        # else:
        #     plt.legend(loc='best')
        
        # Place a legend to the right of this smaller subplot.
        plt.legend(bbox_to_anchor=(1.01, 1),loc='upper left', borderaxespad=0.)
        
        if length_oflist == 1:
            if long_wave==False and orchard==False:
                text = None
#             if chi_end_frame != 0:
#                 more_label = '\n chi_end_frame = {0}'.format(chi_end_frame) + ', increment = {0}'.format(increment)
#                 plt.suptitle('yslicestart = {0}'.format(yslicestart) + 
#                              ', ysliceend = {0}'.format(ysliceend) + 
#                              ' xslicestart = {0}'.format(xslicestart) + 
#                              ', xsliceend = {0}'.format(xsliceend) + 
#                              ' delx = {0}'.format(delx) + 
#                              ' startframe = {0}'.format(startframe) + 
#                              ', endframe = {0}'.format(endframe) + text + more_label, fontsize=8, y = 1.1)
#             else:
#                 plt.suptitle('yslicestart = {0}'.format(yslicestart) + 
#                              ', ysliceend = {0}'.format(ysliceend) + 
#                              ' xslicestart = {0}'.format(xslicestart) + 
#                              ', xsliceend = {0}'.format(xsliceend) + 
#                              ' delx = {0}'.format(delx) + 
#                              ' startframe = {0}'.format(startframe) + 
#                              ', endframe = {0}'.format(endframe) + text, fontsize=8, y = 1.1)
        from datetime import datetime
        # current date and time
        now = datetime.now()
        # timestamp = datetime.timestamp(now)
        now = np.str_(now)
        now = now.replace('-','')
        now = now.replace(':','')
        now = now.replace(' ','')
        index = now.index('.')
        now = now.replace('.','')
        now = now[:index+2]
    
    if len(name_list) >1:
        print("well, uid WASN'T defined! saving in primary folder")
        fp = '/home/pmyint/fits_plots/'+ manual_name +'_Rs_fitted_at_qz_'+ np.str_(np.round(convert_pixel_to_q(xslicestart,yslicestart+(ysliceend-yslicestart)//2)[2],decimals=3)) + '_' + now + '.pdf'
    else:
        try:
            uid
        except NameError:
            print("well, uid WASN'T defined! saving in primary folder")
            fp = '/home/pmyint/fits_plots/'+ manual_name +'_Rs_fitted_at_qz_'+ np.str_(np.round(convert_pixel_to_q(xslicestart,yslicestart+(ysliceend-yslicestart)//2)[2],decimals=3)) + '_' + now + '.pdf'
        else:
            print("uid was defined. Saving in respective folder")
            directory_exists = os.path.isdir('/home/pmyint/' + '%s_'%(uid) +'/')
            if directory_exists == False:
                os.makedirs('/home/pmyint/' + '%s_'%(uid) +'/')
            ion_angle = md['ion angle'].replace(' ', '_')
            name = md['sample'] +'_'+ ion_angle +'_' + md['gas'] + '_'+'Energy'+  md['beam voltage']  +'_%s_'%(uid)
            fp = '/home/pmyint/' + '%s_'%(uid) +'/' + name +'_Rs_fitted_at_qz_'+ np.str_(np.round(convert_pixel_to_q(xslicestart,yslicestart+(ysliceend-yslicestart)//2)[2],decimals=3))  + '_' + now + '.pdf'
    if savefigure == 1:
        plt.savefig(fp,bbox_inches='tight')
    plt.show()

def plotandfit_R_constraint(R,yslicestart,ysliceend,xslicestart,xsliceend,delx,startframe,endframe):
    """
    here we constarint one parameter with brute force while fitting Rs
    for example, we can also set h0 as a certain value 
    """
    Sy = 0 #here setting something as bruteforce
    params, params_covariance = optimize.curve_fit(lambda q, B: long_wave_form(q, B, Sy), R[:,0], R[:,1], p0=[2]) 
    paramsOrchard, params_covarianceOrchard = optimize.curve_fit(lambda q, A, h0: Rwithorchard(q,Sy,A,h0), R[:,0], R[:,1], p0=[0.203,3.4]) 
    plt.figure()
    plt.scatter(R[:,0], R[:,1]*1E3, color = 'black', marker = '.', label='data') #multiplied by 0.1*1e3/1e3 which mean it is per 1000 seconds
    plt.plot(R[:,0], Rwithorchard(R[:,0], Sy, paramsOrchard[0],paramsOrchard[1] )*1E3,label='Orchard Term fit')
    plt.plot(R[:,0], long_wave_form(R[:,0], params[0],Sy)*1E3,label=r'$- S_{y}q^{2} - Bq^{4}$ fit') 
    plt.ylabel(r'R($q_{y}$) ($10^{-3} s^{-1}$)')
    plt.xlabel(r'q ($nm^{-1}$)')
    plt.legend(loc='best')
    plt.suptitle('yslicestart = {0}'.format(yslicestart) + 
                 ' ysliceend = {0}'.format(ysliceend) + 
                 ' \n xslicestart = {0}'.format(xslicestart) + 
                 ' xsliceend = {0}'.format(xsliceend) + 
                 ' delx = {0}'.format(delx) + 
                 ' \n startframe = {0}'.format(startframe) + 
                 ' endframe = {0}'.format(endframe) + 
                 ' \n Sy = 0, B = {0}'.format(params)+ 
                 ' Sy = 0, A, h0 = {0}'.format(paramsOrchard), fontsize=8)

    plt.show()
    plt.savefig(DD.DD['filename'][-4] + '_R_fitted')
    

############################################################################################################
# #######   xxxxxxxxxx Plot & fit R vs q// @given ROI end   xxxxxxxxxxxx ############
# ###########################################################################################################



############################################################################################################
# #######   xxxxxxxxxx  Plot & fit I vs q// for different t @given ROI start   xxxxxxxxxxxx ############
# ###########################################################################################################
def func_powlaw(x, a, b):
    return a * np.power(x, b)
def func_linlaw(x, a, b):
    return a + x * b



def curve_fit_log(xdata, ydata, xdata_extended):
    """Fit data to a power law with weights according to a log scale"""
    # Weights according to a log scale
    # Apply fscalex
    xdata_log = np.log10(xdata)
    xdata_extended_log = np.log10(xdata_extended)
    # Apply fscaley
    ydata_log = np.log10(ydata)
    # Fit linear
    popt_log, pcov_log = curve_fit(func_linlaw, xdata_log, ydata_log)
    #print(popt_log, pcov_log)
    # Apply fscaley^-1 to fitted data
    ydatafit_log = np.power(10, func_linlaw(xdata_extended_log, *popt_log))
    # There is no need to apply fscalex^-1 as original data is already available
    return (popt_log, pcov_log, ydatafit_log)

def read_and_get_sq_q_at_different_t(img, select_frames = [], startframe = 0 , endframe = 0, frame_separation = 0, xslice = [0,2160], yslice = 1450, 
                                     logscale = True, logscale_q = False, symlogscale_q = False, norm_corrector = 1, background_constant = 0, ylim = [], 
                                     pixelinfo = np.zeros(2),sqs = [], i_s = [], q_z = 0, pwrlawfit = False, start_q = 0, end_q = 0.39, spline = False, SG = False, 
                                     box_size  = 59, polynomial_order = 1,
                                     tracking_move = False, I0 = [], I0_normalization = False, y_pixel_deltas = [], save = 0, filetimestamp = True, legend_switch = True):
    sqs=[]
    i_s = []
    loop = np.arange(startframe,endframe,frame_separation)
        
    if isinstance(yslice, list):
        y_avg = (yslice[1]+yslice[0])//2
    else:
        y_avg = yslice
    # fig, ax = plt.subplots()
    fig, ax = plt.subplots(figsize=(16,5))
    ax.grid(color='grey', linestyle='-', which='both', axis = 'y', linewidth=1, alpha=0.2)

    if tracking_move:
        for i in tqdm(loop):
            image = img[i]

            pixelinfo = np.linspace(np.round(convert_pixel_to_q(xslice[0],y_avg-y_pixel_deltas[i])[1],decimals=2), np.round(convert_pixel_to_q(xslice[1],y_avg-y_pixel_deltas[i])[1],decimals=2),len(image[y_avg,xslice[0]:xslice[1]])) #- 0.017

            # #get the mask
            # masker = np.average(mask[yslice[0]:yslice[1],xslice[0]:xslice[1]],axis=0).tolist() 
            # masker = np.asarray(masker)
            # masker[:] = 1
            # masker[990:1030] = 0
            masker = 1
            
            yslice_move = [np.rint(yslice[0] - y_pixel_deltas[i]).astype(int) , np.rint(yslice[1] - y_pixel_deltas[i]).astype(int)]
            print(yslice_move)
            
# #            print(np.where(masker==0)[0])  ....then multiply 
            if isinstance(yslice, list):
                if I0_normalization:
                    sq = np.average(image[yslice_move[0]:yslice_move[1],xslice[0]:xslice[1]],axis=0)
                    ax.scatter(pixelinfo, sq/I0[i]*norm_corrector*masker-background_constant, marker = '.', label='t = ' + np.str_(int(i*datatakingtime)) + ' s.') #subtract the background (assume the background intensity is a contant)
                else:
                    sq = np.average(image[yslice_move[0]:yslice_move[1],xslice[0]:xslice[1]],axis=0)
                    ax.scatter(pixelinfo, sq*norm_corrector*masker-background_constant, marker = '.', label='t = ' + np.str_(int(i*datatakingtime)) + ' s.') #subtract the background (assume the background intensity is a contant)
            else:
                sq = image[yslice,xslice[0]:xslice[1]]
                ax.scatter(pixelinfo, sq*norm_corrector*masker-background_constant, marker = '.', label='t = ' + np.str_(int(i*datatakingtime)) + ' s.')
                # sqs.append(sq*norm_corrector*masker)
            sqs.append(sq*norm_corrector*masker-background_constant)
            i_s.append(i)
    else:
        for i in tqdm(loop):
            image = img[i]

            pixelinfo = np.linspace(np.round(convert_pixel_to_q(xslice[0],y_avg)[1],decimals=2), np.round(convert_pixel_to_q(xslice[1],y_avg)[1],decimals=2),len(image[y_avg,xslice[0]:xslice[1]])) #- 0.017
            
            if SG:
                image = sgolay2d( image, window_size=box_size, order=polynomial_order)

            # #get the mask
            # masker = np.average(mask[yslice[0]:yslice[1],xslice[0]:xslice[1]],axis=0).tolist() 
            # masker = np.asarray(masker)
            # masker[:] = 1
            # masker[990:1030] = 0
            masker = 1
            
# #            print(np.where(masker==0)[0])  ....then multiply 
            if isinstance(yslice, list):
                if I0_normalization:
                    sq = np.average(image[yslice[0]:yslice[1],xslice[0]:xslice[1]],axis=0)
                    ax.scatter(pixelinfo, sq/I0[i]*norm_corrector*masker-background_constant, marker = '.', label='t = ' + np.str_(int(i*datatakingtime)) + ' s.') #subtract the background (assume the background intensity is a contant)
                else:
                    sq = np.average(image[yslice[0]:yslice[1],xslice[0]:xslice[1]],axis=0)
                    ax.scatter(pixelinfo, sq*norm_corrector*masker-background_constant, marker = '.', s=100, label='t = ' + np.str_(int(i*datatakingtime)) + ' s') #subtract the background (assume the background intensity is a contant)
            else:
                sq = image[yslice,xslice[0]:xslice[1]]
                ax.scatter(pixelinfo, sq*norm_corrector*masker-background_constant, marker = '.', label='t = ' + np.str_(int(i*datatakingtime)) + ' s.')
                # sqs.append(sq*norm_corrector*masker)
            sqs.append(sq*norm_corrector*masker-background_constant)
            i_s.append(i)

    if ylim == [5,3.3E3]:
        ax.set_title(r'$q_z′$ = ' + '0.21' + r' $nm^{-1}$')
    else:
        ax.set_title(r'$q_z′$ = ' + np.str_(np.round(convert_pixel_to_q(0,y_avg)[7],decimals=2)) + r' $nm^{-1}$')
    q_z = np.str_(np.round(convert_pixel_to_q(0,y_avg)[2],decimals=2))
    print('qz and y_avg are %s %s' %(q_z,y_avg))
    ax.set_ylabel(r'Normalized Intensity [$nm^4$]')
    ax.set_ylabel(r'Normalized Intensity [a.u.]')
    
    ax.set_xlabel(r'$q_{//}$ [$nm^{-1}$]')
    
    
    # ax.set_xlim(pixelinfo[30],pixelinfo[-25])
    
##  power law fitting ##########################
    if pwrlawfit:
        index_start_q = closest(pixelinfo, start_q)
        index_end_q = closest(pixelinfo, end_q)
        index_q_0 = closest(pixelinfo, 0)
        index_q_max = closest(pixelinfo, 1)

        #sliced data
        sliced_q = pixelinfo[index_start_q : index_end_q]

        loop_powfit = range(0, len(i_s))
        for i in tqdm(loop_powfit):
            sliced_sqs = sqs[i][index_start_q : index_end_q]
            popt_log,pcov_log,ydatafit_log = curve_fit_log(sliced_q, sliced_sqs, pixelinfo[index_q_0:index_q_max]) ##only positive q
            ax.plot(pixelinfo[index_q_0:index_q_max], ydatafit_log, '--', label = 'fit: a=%5.3f, b=%5.3f' % tuple(popt_log))
            perr = np.sqrt(np.diag(pcov_log))
            print(perr)
            # print('standard deviation errors: %' % tuple(pcov_log))
        
## end fitting #################################

    if logscale:
        if ylim:
            ax.set_ylim(ylim[0], ylim[1])
        ax.set_yscale('log')
        
    if logscale_q:
        ax.set_xscale('log')
        ax.set_xlim(pixelinfo[253],pixelinfo[499])
    else:
        ax.set_xlim(pixelinfo[0],pixelinfo[-1])
    
    if symlogscale_q:
        ax.set_xscale('symlog', linthresh = 0.01)
    if legend_switch:
        # ax.legend(loc='best', ncol=2)
        # Place a legend to the right of this smaller subplot.
        ax.legend(bbox_to_anchor=(1.05, 1),loc='upper left', borderaxespad=0.)
        ax.legend(ncols = 3, labelspacing=0.6, columnspacing=-0.5,loc='upper left', handletextpad=-0.3, borderpad=0.3, alignment = 'center')
    
    if save == 1:
        if filetimestamp == True:
            # current date and time
            now = datetime.now()
            # timestamp = datetime.timestamp(now)
            now = np.str_(now)
            now = now.replace('-','')
            now = now.replace(':','')
            now = now.replace(' ','')
            index = now.index('.')
            now = now[:index]
        else:
            now = ''
        
        print('Saving in respective folder.')

        directory_exists = os.path.isdir(data_dir + '/I_vs_q/')
        if directory_exists == False:
            os.makedirs(data_dir + '/I_vs_q/')
            
        fp = data_dir + '/I_vs_q/I_vs_q_timeslice_%s'%master_filename + '_' + now + '.png'  #svg#
        
        plt.savefig(fp,bbox_inches='tight',transparent=True) # 
    
    plt.show()
    metadata = select_frames + [startframe, endframe, frame_separation, xslice, yslice]
    return(pixelinfo,sqs, i_s, q_z,metadata)

############################################################################################################
# #######   xxxxxxxxxx  Plot & fit I vs q// for different t @given ROI end   xxxxxxxxxxxx ############
# ###########################################################################################################

############################################################################################################
# ###########################################################################################################
# #######   xxxxxxxxx  Analysis for realtime data end   xxxxxxxxxxx ############
# ###########################################################################################################
# ###########################################################################################################









############################################################################################################
# ###########################################################################################################
# #######   xxxxxxxxx  Analysis for non-realtime data start   xxxxxxxxxxx ############
# ###########################################################################################################

############################################################################################################
# #######   xxxxxx  Plot & fit I vs t for different q// @given ROI start (non-realtime)   xxxxxx ############
# ###########################################################################################################

def get_intensity_for_pixel_box_nonrealtime(yslicestart,ysliceend,xslicestart,xsliceend):
    """
    simple code to get I vs t for a known pixel ROI (non-realtime data)
    """
    Is=np.zeros((slice_number,2))
    pos = 0
    for i in np.arange(slice_number):
        img = image[i]
        #img = FD.rdframe(i)#imgsa[i]#DD.FD.rdframe(i)#Peco's original code
        Is[pos,0] = pos*datatakingtime #labelling time since it will be useful for fitting with log later .. use either i or pos here
        #Is[pos,1] = (np.sum(img[yslicestart:ysliceend,xslicestart:xsliceend]))/((ysliceend-yslicestart)*(xsliceend-xslicestart))
        Is[pos,1] = (np.sum(img[yslicestart:ysliceend,xslicestart:xsliceend]))/((ysliceend-yslicestart)*(xsliceend-xslicestart))
        pos += 1
    return(Is)

def read_and_get_sq_peak_q_at_different_t_nonrealtime(NrImg = 0, peak = 0, xslice = [0,2160], yslice = 1450, I0 = [], I0_normalization = False, logscale = False, save = 0):

    from scipy import interpolate as sci_interpolate
    from scipy.signal import savgol_filter as sg1
    
    loop = np.arange(NrImg)
    
    times = []
    qs = []
    max_I_sq = []
    
    lowbounds = []
    highbounds = []
    if isinstance(yslice, list):
        y_avg = (yslice[1]-yslice[0])//2
    else:
        y_avg = yslice
    
    for i in tqdm(loop):
        image_sum = np.zeros((1030,1065))
        for j in np.arange(50):
            image_sum += np.rot90(np.flip(readImage(j,LUT[i],hdf5File[i]),axis=0))
        img = image_sum
        pixelinfo = np.linspace(np.round(convert_pixel_to_q(xslice[0],y_avg)[1],decimals=2), np.round(convert_pixel_to_q(xslice[1],y_avg)[1],decimals=2),len(img[y_avg,xslice[0]:xslice[1]]))
        # print(xslice[0])
        # print(xslice[1])
        # print(len(img[y_avg,xslice[0]:xslice[1]]))
        # print(pixelinfo)
                  

        if isinstance(yslice, list):
            The_slice = np.average(img[yslice[0]:yslice[1],xslice[0]:xslice[1]],axis=0)
        else:
            The_slice = img[yslice,xslice[0]:xslice[1]]
        # print(The_slice)   

        
        if peak == 0:
            # print(len(The_slice))
            index_max_sq = np.argmax(The_slice)
        else:
            q_y = []
            The_slice_index = np.arange(1, len(The_slice), 1)
            
            for j in The_slice_index:
                q_y.append(pixelinfo[j])
                # print(q_y)
                # print(closest(q_y, peak))
            
            index_max_sq = closest(q_y, peak)
            print(index_max_sq)
            
            # index_max_sq = 22 #temporary for q=0.16 nm
            
        # index_max_sq = np.argmax(The_slice)
        print('index_max_sq:', index_max_sq)
        max_I = The_slice[index_max_sq]
        q = pixelinfo[index_max_sq]
        #write the peak information
        times.append(i*datatakingtime)
        qs.append(q)
        max_I_sq.append(max_I)
        
        #wrtie the half max information
        the_half_max_index_high_bound = find_nearest(The_slice[index_max_sq:], [max_I//2])[1]
        the_half_max_index_low_bound = find_nearest(The_slice[:index_max_sq], [max_I//2])[1]
        lowbound = pixelinfo[the_half_max_index_low_bound[0]]
        highbound = pixelinfo[the_half_max_index_high_bound[0]+index_max_sq]
        lowbounds.append(lowbound)
        highbounds.append(highbound)
    fig, ax = plt.subplots()
    ax.scatter(times, qs, marker = '.', label=r'Position of the peak along $q_{//}$') 
    ax.fill_between(np.asarray(times), np.asarray(lowbounds), np.asarray(highbounds), alpha=0.2, edgecolor='#1B2ACC', facecolor='#089FFF',linewidth=1, linestyle='dashdot', antialiased=True) 
    plt.title(r'$q_z$ = ' + np.str_(np.round(convert_pixel_to_q(0,y_avg)[2],decimals=2)) + r' $nm^{-1}$')
    ax.set_ylabel(r'$q_{//}$ [$nm^{-1}$]') 
    ax.set_xlabel(r'Time [s]')
    ax.legend(loc='best')
#     ax.xlim(times[0],times[-1])

    ##normalizing the data with I0######################################
    #autocorrelation...
    #cross-correlation...
    
    if I0_normalization:
        max_I_sq = max_I_sq / I0
    
    ##I0 normalization end##############################################
    
    from matplotlib.ticker import ScalarFormatter
    if logscale:
#         plt.gca().set_xlim(times[0],times[-1])
        ax.set_xscale('log')
        ax.xaxis.set_major_formatter(ScalarFormatter())
    plt.show()
    
    plt.figure()
    plt.scatter(times, max_I_sq, marker = '.', label=r'Intensity of the peak along $q_{//}$') 
    plt.title(r'$q_z$ = ' + np.str_(np.round(convert_pixel_to_q(0,y_avg)[2],decimals=2)) + r' $nm^{-1}$')
    plt.ylabel('Intensity [A.U.]')
    plt.xlabel(r'Time [s]')
    plt.legend(loc='best')
#     plt.gca().set_ylim(1, 40000.0)
#     plt.yscale('log')
    if save == 1:
        plt.savefig('S_vs_t_%s.pdf'%master_filename)

    plt.show()
    return(times,qs,lowbounds,highbounds,max_I_sq)

############################################################################################################
# #######   xxxxxxx  Plot & fit I vs t for different q// @given ROI end (non-realtime)  xxxxxxxx ############
# ###########################################################################################################




############################################################################################################
# #######   xxxxxxx  Get R (by exp fit) & plot R vs q// @given ROI start (non-realtime)  xxxxxxx ############
# ###########################################################################################################

def visualize_expfunc_for_intensity_vs_time_along_q_parallel_nonrealtime(yslicestart,ysliceend,xslicestart,xsliceend,delx,NrImg, I0_bottom,I0_top,I0_left,I0_right, 
                                                                         p0_values = [1.3,0.04,0.1],  q_number = 0, I0_factor = 1, I0 = [], interpolate=False, 
                                                                         Structure_factor_correction = 1, robust_fit = False):
    import scipy as sp
    from scipy.optimize import least_squares
    
    
    loop = np.arange(xslicestart,xsliceend,delx)
    Is=np.zeros((len(loop),NrImg,2))
    pos = 0
    for i in tqdm(np.arange(NrImg)):
        image_sum = np.zeros((1030,1065))
        for j in np.arange(50):
            image_sum += np.rot90(np.flip(readImage(j,LUT[i],hdf5File[i]),axis=0))
        img = image_sum
        
        for j in range(len(loop)):
            Is[j,pos,0] = pos*datatakingtime #labelling time since it will be useful for fitting with log later .. use either i or pos here
            #Is[j,pos,1] = Structure_factor_correction*(np.sum(img[yslicestart:ysliceend,loop[j]:loop[j]+delx]))/(I0_factor*np.sum(img[I0_bottom:I0_top,I0_left:I0_right])/((I0_top-I0_bottom)*(I0_right-I0_left)))#/((ysliceend-yslicestart)*((loop[j]+delx)-loop[j]))
            Is[j,pos,1] = Structure_factor_correction*(np.sum(img[yslicestart:ysliceend,loop[j]:loop[j]+delx]))/(I0_factor*np.sum(img[I0_bottom:I0_top,I0_left:I0_right])/((I0_top-I0_bottom)*(I0_right-I0_left)))
            #Is[j,pos,1] = Structure_factor_correction*(np.sum(img[yslicestart:ysliceend,loop[j]:loop[j]+delx]))
        pos += 1
        
        
        
    # Is[q_number,:,1] = Is[q_number,:,1] / I0
    
    plt.figure()
    plt.scatter(Is[q_number,:,0], Is[q_number,:,1], marker = '.', label=r'Intensity at $q_{//}$ in the unit of pixel = %s' %q_number*delx) 
    # plt.plot(Is[q_number,:,0], exponential_function(Is[q_number,:,0],p0_values[0],p0_values[1],p0_values[2]),label = 'Fitted function')
    plt.ylabel('Intensity [A.U.]')
    plt.xlabel('Time [s]')
    plt.show()
    
    # Is_test = []
    # Is_test = np.float64(Is_test)
    # Is_test = exponential_function(Is[q_number,:,0],p0_values[0],p0_values[1],p0_values[2])
    # print(Is[q_number,:,0])
    # print(p0_values[0])
    # print(Is_test)
    
    for i in tqdm(range(len(loop))):
        plt.figure()
        plt.scatter(Is[i,:,0], Is[i,:,1], marker = '.', label=r'Intensity at $q_{//}$ in the unit of pixel = %s' %i*delx) 
        
        plt.ylabel('Intensity [A.U.]')
        plt.xlabel('Time [s]')
        plt.show()
        
    
    # plt.figure()
    # plt.plot(Is[q_number,:,0], exponential_function(Is[q_number,:,0],p0_values[0],p0_values[1],p0_values[2]),label = 'Fitted function')
    # plt.ylabel('Intensity [A.U.]')
    # plt.xlabel('Time [s]')
    # plt.show()
    
    return(Is)




def read_and_get_R_along_q_parallel_nonrealtime(yslicestart,ysliceend,xslicestart,xsliceend,delx,NrImg, I0_bottom,I0_top,I0_left,I0_right, p0_values = [1.3,0.04,0.1], 
                                                I0_factor = 1, I0 = [], interpolate=False, Structure_factor_correction = 1, robust_fit = False, save = 0):
    """
     interpolating the modular gaps may yield better results
     
     this is a code where the R values are extracted by first plotting I vs t. here I vs t is for the same time frame for all wavenumbers
     
     in this:
     You will be able to get not only R, but also other fitting parameters. 
     it will save the final results as numpy files
    
    """
    #define an empty list for params, params-std and chi. those will correspond to R. the outputs will have the same data structure as the read_and_get_R_along_q_parallel_chi_optimized
    import scipy as sp
    from scipy.optimize import least_squares
    
    loop = np.arange(xslicestart,xsliceend,delx)
    Is=np.zeros((len(loop),NrImg,2))
    pos = 0
    for i in tqdm(np.arange(NrImg)):
        image_sum = np.zeros((1030,1065))
        for j in np.arange(50):
            image_sum += np.rot90(np.flip(readImage(j,LUT[i],hdf5File[i]),axis=0))
        img = image_sum
        
        for j in range(len(loop)):
            Is[j,pos,0] = pos*datatakingtime #labelling time since it will be useful for fitting with log later .. use either i or pos here
            #Is[j,pos,1] = Structure_factor_correction*(np.sum(img[yslicestart:ysliceend,loop[j]:loop[j]+delx]))/np.sum(img[I0_bottom:I0_top,I0_left:I0_right])#/((ysliceend-yslicestart)*((loop[j]+delx)-loop[j]))
            Is[j,pos,1] = Structure_factor_correction*(np.sum(img[yslicestart:ysliceend,loop[j]:loop[j]+delx]))/(I0_factor*np.sum(img[I0_bottom:I0_top,I0_left:I0_right])/((I0_top-I0_bottom)*(I0_right-I0_left)))
            #Is[j,pos,1] = Structure_factor_correction*(np.sum(img[yslicestart:ysliceend,loop[j]:loop[j]+delx]))#/((ysliceend-yslicestart)*((loop[j]+delx)-loop[j]))
        pos += 1
    
    Rs = np.zeros((len(loop),4))
    qs = np.zeros((len(loop),1))
    params_new = []
    params_std_new = []
    chi_new = []
    to_delete_ = []
    pos = 0
    params_init = [1.3, 0.04,0.1]

    ##Exponential fit start#############################################
    for i in tqdm(range(len(loop))):
        print(p0_values)
        params, params_covariance = curve_fit(exponential_function, Is[i,:,0], Is[i,:,1], sigma = np.sqrt(Is[i,:,1]), p0=p0_values, maxfev=5000)
        std_deviations = np.sqrt(np.diag(params_covariance))
        Rs[pos,1] = params[1]
        Rs[pos,0] = convert_pixel_to_q(loop[i]+(delx)/2,(ysliceend-yslicestart)/2)[1]#(i+(delx)/2) #extract q... select the center pixel of the box to calculate q
        Rs[pos,2] = std_deviations[1]
            
        params_new.append(params)
        params_std_new.append(std_deviations)
        expected_frequences= exponential_function(Is[i,:,0], params[0], params[1], params[2])
        # normalized_chi = (sp.stats.chisquare(Is[i,:,1], f_exp=expected_frequences)[0])/(len(Is[i,:,0])-3)
        # chi_new.append(normalized_chi)
        pos += 1
        Rs[0,3] = yslicestart
        
        print(i)
        print(params_new)
        print(params_new[i])
        p0_values = params_new[i]
        
#         ##applying a new initial guess, when q changes sign start, manually picked##########
#         if i == 8:
#             p0_values = [200.37,-0.003, 170]
            
#         if i == 17:
#             p0_values = [7.37, -0.001, 38]
#         ##end##########
        
        plt.figure()
        plt.scatter(Is[i,:,0], Is[i,:,1], marker = '.', label=r'Intensity at $q_{//}$ in the unit of pixel = %s' %i*delx) 
        plt.plot(Is[i,:,0], exponential_function(Is[i,:,0],params[0], params[1], params[2]),label = 'Fitted function')
        plt.ylabel('Intensity [A.U.]')
        plt.xlabel('Time [s]')
        plt.show()
    
    ##Exponential fit end###############################################
    
    Rs[1,3] = ysliceend
    Rs[2,3] = xslicestart
    Rs[3,3] = xsliceend
    Rs[4,3] = delx
    Rs[5,3] = NrImg
    Rs[6,3] = NrImg
    Rs[7,3] = interpolate*1
    
    ##Plot R vs q// start############################
    R_copy = Rs
    print(R_copy)
    to_delete = []
    # for i in tqdm(range(int(len(R_copy[:,1])))):
    #     # if (np.abs(R_copy[:,1][i]))/4 < np.abs(R_copy[:,2][i]): #delete those with high errors here choosing 1/3 
    #     if (np.abs(R_copy[:,1][i]))/2 < np.abs(R_copy[:,2][i]): #delete those with high errors here choosing 1/3 
    #         to_delete.append(i)
    #     print(to_delete)

    R_copy = np.delete(R_copy,to_delete,0)
    print(R_copy)
    
    plt.figure()
    plt.errorbar(R_copy[:,0], R_copy[:,1]*1E3,yerr=R_copy[:,2]*1E3, color='black', fmt='.k', ecolor='lightgray', elinewidth=1, 
                 capsize=3, label= 'R at ' + r'$q_z$ = ' + np.str_(np.round(convert_pixel_to_q(xslicestart,yslicestart+np.absolute(ysliceend-yslicestart)//2)[2],decimals=3))
                 + r' $nm^{-1}$' )
#     plt.ylim(-50, 40)
    plt.ylabel(r'R($q_{y}$) $10^{-3}$ [$s^{-1}$]')
    plt.xlabel(r'$q_{//}$ [$nm^{-1}$]')
    plt.legend(loc='best')
    
    if save == 1:
        plt.savefig('R_vs_q_%s.pdf'%master_filename)
    
    plt.show()
    ##Plot R vs q// end##############################
    
    return(Rs,Is,qs,np.asarray(params_new),np.asarray(params_std_new),np.asarray(chi_new))

############################################################################################################
# #######   xxxxxxxx  Get R (by exp fit) & plot R vs q// @given ROI end (non-realtime)  xxxxxxxx ############
# ###########################################################################################################




############################################################################################################
# #######   xxxxxxx  Plot & fit I vs q// for different t @given ROI start (non-realtime)  xxxxxx ############
# ###########################################################################################################
def read_and_get_sq_q_at_different_t_nonrealtime(NrImg = 0, xslice = [0,2160], yslice = 1450,logscale = True, norm_corrector = 1, background_constant = 0, ylim = [],  
                                                 pixelinfo = np.zeros(2),sqs = [], i_s = [], I0 = [], I0_normalization = False, q_z = 0, save = 0):

    sqs = []
    i_s = []
    loop = np.arange(NrImg)
    
    if isinstance(yslice, list):
        y_avg = (yslice[1]+yslice[0])//2
    else:
        y_avg = yslice
   
    fig, ax = plt.subplots()
    ax.grid(color='grey', linestyle='-', which='both', axis = 'y', linewidth=1, alpha=0.2)

    for i in tqdm(loop):
        image_sum = np.zeros((1030,1065))
        for j in np.arange(50):
            image_sum += np.rot90(np.flip(readImage(j,LUT[i],hdf5File[i]),axis=0))
        img = image_sum

        pixelinfo = np.linspace(np.round(convert_pixel_to_q(xslice[0],y_avg)[1],decimals=2), np.round(convert_pixel_to_q(xslice[1],y_avg)[1],decimals=2)
                                ,len(img[y_avg,xslice[0]:xslice[1]])) #- 0.017
        masker = 1
        if isinstance(yslice, list):
            if I0_normalization:
                sq = np.average(img[yslice[0]:yslice[1],xslice[0]:xslice[1]],axis=0)/I0[i]
            else:
                sq = np.average(img[yslice[0]:yslice[1],xslice[0]:xslice[1]],axis=0)
            ax.scatter(pixelinfo, sq*norm_corrector*masker, marker = '.', label='t = ' + np.str_(int(i*datatakingtime)) + ' s.')
        else:
            if I0_normalization:
                sq = img[yslice,xslice[0]:xslice[1]]/I0[i]
            else:
                sq = img[yslice,xslice[0]:xslice[1]]
            ax.scatter(pixelinfo, sq*norm_corrector*masker, marker = '.', label='t = ' + np.str_(int(i*datatakingtime)) + ' s.')
        sqs.append(sq*norm_corrector)
        i_s.append(i)
    if ylim == [5,3.3E3]:
        ax.set_title(r'$q_z′$ = ' + '0.21' + r' $nm^{-1}$')
    else:
        ax.set_title(r'$q_z′$ = ' + np.str_(np.round(convert_pixel_to_q(0,y_avg)[7],decimals=2)) + r' $nm^{-1}$')
    q_z = np.str_(np.round(convert_pixel_to_q(0,y_avg)[2],decimals=2))
    print('qz and y_avg are %s %s' %(q_z,y_avg))
    
    ax.set_ylabel(r'Normalized Intensity [$nm^4$]')
    ax.set_xlabel(r'$q_{//}$ [$nm^{-1}$]')
    ax.legend(loc='best', ncol=1)
    
    ax.set_xlim(pixelinfo[30],pixelinfo[-25])
    
    if logscale:
        if ylim:
            ax.set_ylim(ylim[0], ylim[1])
        ax.set_yscale('log')
    else:
        if ylim:
            ax.set_ylim(ylim[0],ylim[1])
    
    if save == 1:
        plt.savefig('S_vs_q_timeslice_%s.pdf'%master_filename)
    
    plt.show()
    return(pixelinfo,sqs, i_s, q_z)

############################################################################################################
# #######   xxxxxxxx  Plot & fit I vs q// for different t @given ROI end (non-realtime)  xxxxxxx ############
# ###########################################################################################################

############################################################################################################
# ###########################################################################################################
# #######   xxxxxxxxx  Analysis for non-realtime data end   xxxxxxxxxxx ############
# ###########################################################################################################
# ###########################################################################################################



############################################################################################################
# #######   xxxxxxxxx  CHX XPCS pipeline lib   xxxxxxxxxxx ############
# ###########################################################################################################



"""
Dec 10, 2015 Developed by Y.G.@CHX
yuzhang@bnl.gov
This module is for the necessary packages for the XPCS analysis
"""
## Import all the required packages for  Data Analysis
from databroker import Broker
from databroker.assets.path_only_handlers import RawHandler

# edit handlers here to switch to PIMS or dask
# this does the databroker import
# from chxtools.handlers import EigerHandler
from eiger_io.fs_handler import EigerHandler
from IPython.core.magics.display import Javascript
from modest_image import imshow
from skbeam.core.utils import multi_tau_lags
from skimage.draw import disk, ellipse, line, line_aa, polygon

db = Broker.named("chx")
import collections
import copy
import getpass
import itertools
import os
import pickle
import random
import sys
import time
import warnings
from datetime import datetime

import h5py
import matplotlib as mpl
import matplotlib.cm as mcm
import matplotlib.pyplot as plt
import numpy as np
import pims
import skbeam.core.correlation as corr
import skbeam.core.roi as roi
import skbeam.core.utils as utils

# * scikit-beam - data analysis tools for X-ray science
#    - https://github.com/scikit-beam/scikit-beam
# * xray-vision - plotting helper functions for X-ray science
#    - https://github.com/Nikea/xray-vision
import xray_vision
import xray_vision.mpl_plotting as mpl_plot
from lmfit import Model, Parameter, Parameters, minimize, report_fit
from matplotlib import gridspec
from matplotlib.colors import LogNorm
from matplotlib.figure import Figure
from mpl_toolkits.axes_grid1 import make_axes_locatable
from pandas import DataFrame
from PIL import Image
# from tqdm import tqdm
from xray_vision.mask.manual_mask import ManualMask
from xray_vision.mpl_plotting import speckle

mcolors = itertools.cycle(
    [
        "b",
        "g",
        "r",
        "c",
        "m",
        "y",
        "k",
        "darkgoldenrod",
        "oldlace",
        "brown",
        "dodgerblue",
    ]
)
markers = itertools.cycle(list(plt.Line2D.filled_markers))
lstyles = itertools.cycle(["-", "--", "-.", ".", ":"])
colors = itertools.cycle(
    [
        "blue",
        "darkolivegreen",
        "brown",
        "m",
        "orange",
        "hotpink",
        "darkcyan",
        "red",
        "gray",
        "green",
        "black",
        "cyan",
        "purple",
        "navy",
    ]
)
colors_copy = itertools.cycle(
    [
        "blue",
        "darkolivegreen",
        "brown",
        "m",
        "orange",
        "hotpink",
        "darkcyan",
        "red",
        "gray",
        "green",
        "black",
        "cyan",
        "purple",
        "navy",
    ]
)
markers = itertools.cycle(
    [
        "o",
        "2",
        "p",
        "1",
        "s",
        "*",
        "4",
        "+",
        "8",
        "v",
        "3",
        "D",
        "H",
        "^",
    ]
)
markers_copy = itertools.cycle(
    [
        "o",
        "2",
        "p",
        "1",
        "s",
        "*",
        "4",
        "+",
        "8",
        "v",
        "3",
        "D",
        "H",
        "^",
    ]
)
RUN_GUI = False  # if True for gui setup; else for notebook; the main code difference is the Figure() or plt.figure(figsize=(8, 6))
markers = [
    "o",
    "D",
    "v",
    "^",
    "<",
    ">",
    "p",
    "s",
    "H",
    "h",
    "*",
    "d",
    "$I$",
    "$L$",
    "$O$",
    "$V$",
    "$E$",
    "$c$",
    "$h$",
    "$x$",
    "$b$",
    "$e$",
    "$a$",
    "$m$",
    "$l$",
    "$i$",
    "$n$",
    "$e$",
    "8",
    "1",
    "3",
    "2",
    "4",
    "+",
    "x",
    "_",
    "|",
    ",",
    "1",
]
markers = np.array(markers * 100)
markers = [
    "o",
    "D",
    "v",
    "^",
    "<",
    ">",
    "p",
    "s",
    "H",
    "h",
    "*",
    "d",
    "8",
    "1",
    "3",
    "2",
    "4",
    "+",
    "x",
    "_",
    "|",
    ",",
    "1",
]
markers = np.array(markers * 100)
colors = np.array(
    [
        "darkorange",
        "mediumturquoise",
        "seashell",
        "mediumaquamarine",
        "darkblue",
        "yellowgreen",
        "mintcream",
        "royalblue",
        "springgreen",
        "slategray",
        "yellow",
        "slateblue",
        "darkslateblue",
        "papayawhip",
        "bisque",
        "firebrick",
        "burlywood",
        "dodgerblue",
        "dimgrey",
        "chartreuse",
        "deepskyblue",
        "honeydew",
        "orchid",
        "teal",
        "steelblue",
        "limegreen",
        "antiquewhite",
        "linen",
        "saddlebrown",
        "grey",
        "khaki",
        "hotpink",
        "darkslategray",
        "forestgreen",
        "lightsalmon",
        "turquoise",
        "navajowhite",
        "darkgrey",
        "darkkhaki",
        "slategrey",
        "indigo",
        "darkolivegreen",
        "aquamarine",
        "moccasin",
        "beige",
        "ivory",
        "olivedrab",
        "whitesmoke",
        "paleturquoise",
        "blueviolet",
        "tomato",
        "aqua",
        "palegoldenrod",
        "cornsilk",
        "navy",
        "mediumvioletred",
        "palevioletred",
        "aliceblue",
        "azure",
        "orangered",
        "lightgrey",
        "lightpink",
        "orange",
        "wheat",
        "darkorchid",
        "mediumslateblue",
        "lightslategray",
        "green",
        "lawngreen",
        "mediumseagreen",
        "darksalmon",
        "pink",
        "oldlace",
        "sienna",
        "dimgray",
        "fuchsia",
        "lemonchiffon",
        "maroon",
        "salmon",
        "gainsboro",
        "indianred",
        "crimson",
        "mistyrose",
        "lightblue",
        "darkgreen",
        "lightgreen",
        "deeppink",
        "palegreen",
        "thistle",
        "lightcoral",
        "lightgray",
        "lightskyblue",
        "mediumspringgreen",
        "mediumblue",
        "peru",
        "lightgoldenrodyellow",
        "darkseagreen",
        "mediumorchid",
        "coral",
        "lightyellow",
        "chocolate",
        "lavenderblush",
        "darkred",
        "lightseagreen",
        "darkviolet",
        "lightcyan",
        "cadetblue",
        "blanchedalmond",
        "midnightblue",
        "lightsteelblue",
        "darkcyan",
        "floralwhite",
        "darkgray",
        "lavender",
        "sandybrown",
        "cornflowerblue",
        "gray",
        "mediumpurple",
        "lightslategrey",
        "seagreen",
        "silver",
        "darkmagenta",
        "darkslategrey",
        "darkgoldenrod",
        "rosybrown",
        "goldenrod",
        "darkturquoise",
        "plum",
        "purple",
        "olive",
        "gold",
        "powderblue",
        "peachpuff",
        "violet",
        "lime",
        "greenyellow",
        "tan",
        "skyblue",
        "magenta",
        "black",
        "brown",
        "green",
        "cyan",
        "red",
        "blue",
    ]
    * 100
)

colors = colors[::-1]
colors_ = itertools.cycle(colors)
# colors_ = itertools.cycle(sorted_colors_ )
markers_ = itertools.cycle(markers)
# Custom colormaps
################################################################################
# ROYGBVR but with Cyan-Blue instead of Blue
color_list_cyclic_spectrum = [
    [1.0, 0.0, 0.0],
    [1.0, 165.0 / 255.0, 0.0],
    [1.0, 1.0, 0.0],
    [0.0, 1.0, 0.0],
    [0.0, 0.2, 1.0],
    [148.0 / 255.0, 0.0, 211.0 / 255.0],
    [1.0, 0.0, 0.0],
]
cmap_cyclic_spectrum = mpl.colors.LinearSegmentedColormap.from_list(
    "cmap_cyclic_spectrum", color_list_cyclic_spectrum
)

# classic jet, slightly tweaked
# (bears some similarity to mpl.cm.nipy_spectral)
color_list_jet_extended = [
    [0, 0, 0],
    [0.18, 0, 0.18],
    [0, 0, 0.5],
    [0, 0, 1],
    [0.0, 0.38888889, 1.0],
    [0.0, 0.83333333, 1.0],
    [0.3046595, 1.0, 0.66308244],
    [0.66308244, 1.0, 0.3046595],
    [1.0, 0.90123457, 0.0],
    [1.0, 0.48971193, 0.0],
    [1.0, 0.0781893, 0.0],
    [1, 0, 0],
    [0.5, 0.0, 0.0],
]
cmap_jet_extended = mpl.colors.LinearSegmentedColormap.from_list("cmap_jet_extended", color_list_jet_extended)

# Tweaked version of "view.gtk" default color scale
color_list_vge = [
    [0.0 / 255.0, 0.0 / 255.0, 0.0 / 255.0],
    [0.0 / 255.0, 0.0 / 255.0, 254.0 / 255.0],
    [188.0 / 255.0, 2.0 / 255.0, 107.0 / 255.0],
    [254.0 / 255.0, 55.0 / 255.0, 0.0 / 255.0],
    [254.0 / 255.0, 254.0 / 255.0, 0.0 / 255.0],
    [254.0 / 255.0, 254.0 / 255.0, 254.0 / 255.0],
]
cmap_vge = mpl.colors.LinearSegmentedColormap.from_list("cmap_vge", color_list_vge)

# High-dynamic-range (HDR) version of VGE
color_list_vge_hdr = [
    [255.0 / 255.0, 255.0 / 255.0, 255.0 / 255.0],
    [0.0 / 255.0, 0.0 / 255.0, 0.0 / 255.0],
    [0.0 / 255.0, 0.0 / 255.0, 255.0 / 255.0],
    [188.0 / 255.0, 0.0 / 255.0, 107.0 / 255.0],
    [254.0 / 255.0, 55.0 / 255.0, 0.0 / 255.0],
    [254.0 / 255.0, 254.0 / 255.0, 0.0 / 255.0],
    [254.0 / 255.0, 254.0 / 255.0, 254.0 / 255.0],
]
cmap_vge_hdr = mpl.colors.LinearSegmentedColormap.from_list("cmap_vge_hdr", color_list_vge_hdr)

# Simliar to Dectris ALBULA default color-scale
color_list_hdr_albula = [
    [255.0 / 255.0, 255.0 / 255.0, 255.0 / 255.0],
    [0.0 / 255.0, 0.0 / 255.0, 0.0 / 255.0],
    [255.0 / 255.0, 0.0 / 255.0, 0.0 / 255.0],
    [255.0 / 255.0, 255.0 / 255.0, 0.0 / 255.0],
    # [ 255.0/255.0, 255.0/255.0, 255.0/255.0],
]
cmap_hdr_albula = mpl.colors.LinearSegmentedColormap.from_list("cmap_hdr_albula", color_list_hdr_albula)
cmap_albula = cmap_hdr_albula
cmap_albula_r = mpl.colors.LinearSegmentedColormap.from_list("cmap_hdr_r", color_list_hdr_albula[::-1])

# Ugly color-scale, but good for highlighting many features in HDR data
color_list_cur_hdr_goldish = [
    [255.0 / 255.0, 255.0 / 255.0, 255.0 / 255.0],  # white
    [0.0 / 255.0, 0.0 / 255.0, 0.0 / 255.0],  # black
    [100.0 / 255.0, 127.0 / 255.0, 255.0 / 255.0],  # light blue
    [0.0 / 255.0, 0.0 / 255.0, 127.0 / 255.0],  # dark blue
    # [ 0.0/255.0, 127.0/255.0, 0.0/255.0], # dark green
    [127.0 / 255.0, 60.0 / 255.0, 0.0 / 255.0],  # orange
    [255.0 / 255.0, 255.0 / 255.0, 0.0 / 255.0],  # yellow
    [200.0 / 255.0, 0.0 / 255.0, 0.0 / 255.0],  # red
    [255.0 / 255.0, 255.0 / 255.0, 255.0 / 255.0],  # white
]
cmap_hdr_goldish = mpl.colors.LinearSegmentedColormap.from_list("cmap_hdr_goldish", color_list_cur_hdr_goldish)


""
def sgolay2d ( z, window_size, order, derivative=None):
    """
    """
    # number of terms in the polynomial expression
    n_terms = ( order + 1 ) * ( order + 2)  / 2.0

    if  window_size % 2 == 0:
        raise ValueError('window_size must be odd')

    if window_size**2 < n_terms:
        raise ValueError('order is too high for the window size')

    half_size = window_size // 2

    # exponents of the polynomial. 
    # p(x,y) = a0 + a1*x + a2*y + a3*x^2 + a4*y^2 + a5*x*y + ... 
    # this line gives a list of two item tuple. Each tuple contains 
    # the exponents of the k-th term. First element of tuple is for x
    # second element for y.
    # Ex. exps = [(0,0), (1,0), (0,1), (2,0), (1,1), (0,2), ...]
    exps = [ (k-n, n) for k in range(order+1) for n in range(k+1) ]

    # coordinates of points
    ind = np.arange(-half_size, half_size+1, dtype=np.float64)
    dx = np.repeat( ind, window_size )
    dy = np.tile( ind, [window_size, 1]).reshape(window_size**2, )

    # build matrix of system of equation
    A = np.empty( (window_size**2, len(exps)) )
    for i, exp in enumerate( exps ):
        A[:,i] = (dx**exp[0]) * (dy**exp[1])

    # pad input array with appropriate values at the four borders
    new_shape = z.shape[0] + 2*half_size, z.shape[1] + 2*half_size
    Z = np.zeros( (new_shape) )
    # top band
    band = z[0, :]
    Z[:half_size, half_size:-half_size] =  band -  np.abs( np.flipud( z[1:half_size+1, :] ) - band )
    # bottom band
    band = z[-1, :]
    Z[-half_size:, half_size:-half_size] = band  + np.abs( np.flipud( z[-half_size-1:-1, :] )  -band )
    # left band
    band = np.tile( z[:,0].reshape(-1,1), [1,half_size])
    Z[half_size:-half_size, :half_size] = band - np.abs( np.fliplr( z[:, 1:half_size+1] ) - band )
    # right band
    band = np.tile( z[:,-1].reshape(-1,1), [1,half_size] )
    Z[half_size:-half_size, -half_size:] =  band + np.abs( np.fliplr( z[:, -half_size-1:-1] ) - band )
    # central band
    Z[half_size:-half_size, half_size:-half_size] = z

    # top left corner
    band = z[0,0]
    Z[:half_size,:half_size] = band - np.abs( np.flipud(np.fliplr(z[1:half_size+1,1:half_size+1]) ) - band )
    # bottom right corner
    band = z[-1,-1]
    Z[-half_size:,-half_size:] = band + np.abs( np.flipud(np.fliplr(z[-half_size-1:-1,-half_size-1:-1]) ) - band )

    # top right corner
    band = Z[half_size,-half_size:]
    Z[:half_size,-half_size:] = band - np.abs( np.flipud(Z[half_size+1:2*half_size+1,-half_size:]) - band )
    # bottom left corner
    band = Z[-half_size:,half_size].reshape(-1,1)
    Z[-half_size:,:half_size] = band - np.abs( np.fliplr(Z[-half_size:, half_size+1:2*half_size+1]) - band )

    # solve system and convolve
    if derivative == None:
        m = np.linalg.pinv(A)[0].reshape((window_size, -1))
        return sp.signal.fftconvolve(Z, m, mode='valid')
    elif derivative == 'col':
        c = np.linalg.pinv(A)[1].reshape((window_size, -1))
        return sp.signal.fftconvolve(Z, -c, mode='valid')
    elif derivative == 'row':
        r = np.linalg.pinv(A)[2].reshape((window_size, -1))
        return sp.signal.fftconvolve(Z, -r, mode='valid')
    elif derivative == 'both':
        c = np.linalg.pinv(A)[1].reshape((window_size, -1))
        r = np.linalg.pinv(A)[2].reshape((window_size, -1))
        return sp.signal.fftconvolve(Z, -r, mode='valid'), scipy.signal.fftconvolve(Z, -c, mode='valid')
    
    

    
def outlier_smoother(x, m=3, win=3, plots=False):
    ''' finds outliers in x, points > m*mdev(x) [mdev:median deviation] 
    and replaces them with the median of win points around them '''
    x_corr = np.copy(x)
    d = np.abs(x - np.median(x))
    mdev = np.median(d)
    idxs_outliers = np.nonzero(d > m*mdev)[0]
    for i in idxs_outliers:
        if i-win < 0:
            x_corr[i] = np.median(np.append(x[0:i], x[i+1:i+win+1]))
        elif i+win+1 > len(x):
            x_corr[i] = np.median(np.append(x[i-win:i], x[i+1:len(x)]))
        else:
            x_corr[i] = np.median(np.append(x[i-win:i], x[i+1:i+win+1]))
    if plots:
        plt.figure('outlier_smoother', clear=True)
        plt.plot(x, label='orig.', lw=5)
        plt.plot(idxs_outliers, x[idxs_outliers], 'ro', label='outliers')                                                                                                                    
        plt.plot(x_corr, '-o', label='corrected')
        plt.legend()
    
    return x_corr

def get_median_filtered(signal, threshold=3):
    signal = signal.copy()
    difference = np.abs(signal - np.median(signal))
    median_difference = np.median(difference)
    if median_difference == 0:
        s = 0
    else:
        s = difference / float(median_difference)
    mask = s > threshold
    signal[mask] = np.median(signal)
    return signal
