# -*- coding: utf-8 -*-
"""
Last modified date 06/2023

@author: Peco, Benli


Can be used to do:
same function as the normal function package for ISR
just overwriting some functions in the package to be compatible with the numpy array after stitching the data
NEED to load the normal static analysis ISR function package first, before loading this!!!
"""


############################################################################################################
############################################################################################################
########   xxxxxxxxx  Simple Intensity Retriaval codes for select pixel box start   xxxxxxxxxxx ############
############################################################################################################
def get_intensity_for_pixel_box(yslicestart,ysliceend,xslicestart,xsliceend,startframe,endframe):
    """
    simple code to get I vs t for a known pixel ROI
    """
    Is=np.zeros((endframe-startframe,2))
    pos = 0
    for i in tqdm(range(startframe,endframe)):
        img = np.rot90(np.flip(img_full[i],axis=0))
        #img = FD.rdframe(i)#imgsa[i]#DD.FD.rdframe(i)#Peco's original code
        Is[pos,0] = pos*datatakingtime #labelling time since it will be useful for fitting with log later .. use either i or pos here
        #Is[pos,1] = (np.sum(img[yslicestart:ysliceend,xslicestart:xsliceend]))/((ysliceend-yslicestart)*(xsliceend-xslicestart))
        Is[pos,1] = (np.sum(img[yslicestart:ysliceend,xslicestart:xsliceend]))/((ysliceend-yslicestart)*(xsliceend-xslicestart))
        pos += 1
    return(Is)


############################################################################################################
########   xxxxxxxxxx  Simple Intensity Retriaval codes for select pixel box end   xxxxxxxxxxxx ############
############################################################################################################





############################################################################################################
############################################################################################################
########   xxxxxxxxx  Analysis for realtime data start   xxxxxxxxxxx ############
############################################################################################################

############################################################################################################
########   xxxxxxxxxx  Plot & fit I vs t for different q// @given ROI start   xxxxxxxxxxxx ############
############################################################################################################

# def read_and_get_sq_peak_q_at_different_t(select_frames = [], startframe = 0 , endframe = 0, peak = 0, logframe_separate = False, frame_separation = 0,
#                                           bin_num = 1, xslice = [0,2160], yslice = 1450, spline = False, SG = False, box_size  = 59, polynomial_order = 1,
#                                           I0 = [], I0_normalization = False, logscale = False, tracking_move = False, y_pixel_deltas = [], save = 0):
#     """
#     this is to plot the intensity along q// at different times.
#     you have the abolity to apply SG here ... set SG = True and then box_size, polynomial_order will have to be specified.
    
#    log scale = True will plot the intensity in y axis in log scale
   
#    y slice is along horizontal axis of the detector
#    you may want to specify xslice so that you are only looking around the peak. 
   
#    if spline is enabled, spline fits will be done and 10 more data points are filled in between to find peaks with more precision
   
#    eg if 
#    start frame = 1, endframe = 10
#    frame_separation = 3
#    you will have 1st, 4th, 7th, 10th frames to look from
#    then, if bin_num = 3 ||| 0,1,2 will be averaged for 1st ||| 3,4,5 will be avearged for 4th, etc
   
#     """
#     from scipy import interpolate as sci_interpolate
#     from scipy.signal import savgol_filter as sg1
#     if logframe_separate:
#         loop = np.round(np.geomspace(startframe,endframe,((endframe-startframe)//frame_separation)),decimals=0).astype(int)
#     else:
#         loop = np.arange(startframe,endframe,frame_separation)
#     times = []
#     qs = []
#     max_I_sq = []
    
#     lowbounds = []
#     highbounds = []
#     if isinstance(yslice, list):
#         y_avg = (yslice[1]-yslice[0])//2
#     else:
#         y_avg = yslice
    
#     if tracking_move:
#         for i in tqdm(loop):
#             img = np.rot90(np.flip(img_full[i],axis=0))
#             # for j in range(bin_num):
#             #     img+=FD.rdframe(i+j-bin_num//2)
#             pixelinfo = np.linspace(np.round(convert_pixel_to_q(xslice[0],y_avg-y_pixel_deltas[i])[1],decimals=2), np.round(convert_pixel_to_q(xslice[1],y_avg-y_pixel_deltas[i])[1],decimals=2),len(img[y_avg,xslice[0]:xslice[1]]))
            
#             yslice_move = [np.rint(yslice[0] - y_pixel_deltas[i]).astype(int) , np.rint(yslice[1] - y_pixel_deltas[i]).astype(int)]
#             # print(yslice_move)

#             if SG:
#                 img = sgolay2d( img, window_size=box_size, order=polynomial_order)   

#             if spline: # we will smoothened the splien fit again with SG if SG is enabled
#                 img = img[yslice[0]:yslice[1],xslice[0]:xslice[1]]
#                 img_shape = np.shape(img)
#                 x = np.arange(0, img_shape[1], 1)
#                 y = np.arange(0, img_shape[0], 1)
#                 xx, yy = np.meshgrid(x, y)
#                 img_raw = img[yy,xx] #np.sin(xx**2+yy**2)
#                 spline_f = sci_interpolate.interp2d(x, y, img_raw, kind='cubic')
#                 #yslice needs to be a list here!
#                 xnew = np.arange(0, img_shape[1], 0.08)
#                 ynew = np.arange(0, img_shape[0], 0.08)
#     #                 print(centery)
#                 ROI = spline_f(xnew, ynew)
#                 pixelinfo = np.linspace(np.round(convert_pixel_to_q(xslice[0],y_avg)[1],decimals=2), np.round(convert_pixel_to_q(xslice[1],y_avg)[1],decimals=2),len(xnew))
#                 The_slice = np.sum(ROI,axis=0)
#                 if SG:
#                     The_slice = sg1(The_slice, window_length = box_size, polyorder = polynomial_order)
#     #                 print('splined and smoothened')
#             else:    # if spline is not enabled ... img which will be smoothed if SG is enabled  will be used instead 
#                 if isinstance(yslice, list):
#                     The_slice = np.average(img[yslice_move[0]:yslice_move[1],xslice[0]:xslice[1]],axis=0)
#                 else:
#                     The_slice = img[yslice,xslice[0]:xslice[1]]
#                 # print(The_slice)   


#             if peak == 0:
#                 # print(len(The_slice))
#                 index_max_sq = np.argmax(The_slice)
#             else:
#                 q_y = []
#                 The_slice_index = np.arange(1, len(The_slice), 1)

#                 for j in The_slice_index:
#                     q_y.append(pixelinfo[j])
#                     # print(q_y)
#                     # print(closest(q_y, peak))

#                 index_max_sq = closest(q_y, peak)

#                 # index_max_sq = 22 #temporary for q=0.16 nm

#             # index_max_sq = np.argmax(The_slice)
#             ## print('index_max_sq:', index_max_sq)
#             max_I = The_slice[index_max_sq]
#             q = pixelinfo[index_max_sq]
#             #write the peak information
#             times.append(i*datatakingtime)
#             qs.append(q)
#             max_I_sq.append(max_I)

#             #wrtie the half max information
#             the_half_max_index_high_bound = find_nearest(The_slice[index_max_sq:], [max_I//2])[1]
#             the_half_max_index_low_bound = find_nearest(The_slice[:index_max_sq], [max_I//2])[1]
#             lowbound = pixelinfo[the_half_max_index_low_bound[0]]
#             highbound = pixelinfo[the_half_max_index_high_bound[0]+index_max_sq]
#             lowbounds.append(lowbound)
#             highbounds.append(highbound)
        
#     else:
#         for i in tqdm(loop):
#             img = np.rot90(np.flip(img_full[i],axis=0))
#             # for j in range(bin_num):
#             #     img+=FD.rdframe(i+j-bin_num//2)
#             pixelinfo = np.linspace(np.round(convert_pixel_to_q(xslice[0],y_avg)[1],decimals=2), np.round(convert_pixel_to_q(xslice[1],y_avg)[1],decimals=2),len(img[y_avg,xslice[0]:xslice[1]]))


#             if SG:
#                 img = sgolay2d( img, window_size=box_size, order=polynomial_order)   

#             if spline: # we will smoothened the splien fit again with SG if SG is enabled
#                 img = img[yslice[0]:yslice[1],xslice[0]:xslice[1]]
#                 img_shape = np.shape(img)
#                 x = np.arange(0, img_shape[1], 1)
#                 y = np.arange(0, img_shape[0], 1)
#                 xx, yy = np.meshgrid(x, y)
#                 img_raw = img[yy,xx] #np.sin(xx**2+yy**2)
#                 spline_f = sci_interpolate.interp2d(x, y, img_raw, kind='cubic')
#                 #yslice needs to be a list here!
#                 xnew = np.arange(0, img_shape[1], 0.08)
#                 ynew = np.arange(0, img_shape[0], 0.08)
#     #                 print(centery)
#                 ROI = spline_f(xnew, ynew)
#                 pixelinfo = np.linspace(np.round(convert_pixel_to_q(xslice[0],y_avg)[1],decimals=2), np.round(convert_pixel_to_q(xslice[1],y_avg)[1],decimals=2),len(xnew))
#                 The_slice = np.sum(ROI,axis=0)
#                 if SG:
#                     The_slice = sg1(The_slice, window_length = box_size, polyorder = polynomial_order)
#     #                 print('splined and smoothened')
#             else:    # if spline is not enabled ... img which will be smoothed if SG is enabled  will be used instead 
#                 if isinstance(yslice, list):
#                     The_slice = np.average(img[yslice[0]:yslice[1],xslice[0]:xslice[1]],axis=0)
#                 else:
#                     The_slice = img[yslice,xslice[0]:xslice[1]]
#                 # print(The_slice)   


#             if peak == 0:
#                 # print(len(The_slice))
#                 index_max_sq = np.argmax(The_slice)
#             else:
#                 q_y = []
#                 The_slice_index = np.arange(1, len(The_slice), 1)

#                 for j in The_slice_index:
#                     q_y.append(pixelinfo[j])
#                     # print(q_y)
#                     # print(closest(q_y, peak))

#                 index_max_sq = closest(q_y, peak)

#                 # index_max_sq = 22 #temporary for q=0.16 nm

#             # index_max_sq = np.argmax(The_slice)
#             ## print('index_max_sq:', index_max_sq)
#             max_I = The_slice[index_max_sq]
#             q = pixelinfo[index_max_sq]
#             #write the peak information
#             times.append(i*datatakingtime)
#             qs.append(q)
#             max_I_sq.append(max_I)

#             #wrtie the half max information
#             the_half_max_index_high_bound = find_nearest(The_slice[index_max_sq:], [max_I//2])[1]
#             the_half_max_index_low_bound = find_nearest(The_slice[:index_max_sq], [max_I//2])[1]
#             lowbound = pixelinfo[the_half_max_index_low_bound[0]]
#             highbound = pixelinfo[the_half_max_index_high_bound[0]+index_max_sq]
#             lowbounds.append(lowbound)
#             highbounds.append(highbound)
#     fig, ax = plt.subplots()
#     if peak == 0:
#         ax.scatter(times, qs, marker = '.', label=r'Position of the peak along $q_{//}$') 
#     else:
#         ax.scatter(times, qs, marker = '.', label = r'Half max of the $q_{//}$ = %s $nm^{-1}$'%(peak)) 
#     ax.fill_between(np.asarray(times), np.asarray(lowbounds), np.asarray(highbounds), alpha=0.2, edgecolor='#1B2ACC', facecolor='#089FFF',linewidth=1, linestyle='dashdot', antialiased=True) 
#     plt.title(r'$q_z$ = ' + np.str_(np.round(convert_pixel_to_q(0,y_avg)[2],decimals=2)) + r' $nm^{-1}$')
#     ax.set_ylabel(r'$q_{//}$ [$nm^{-1}$]') 
#     ax.set_xlabel(r'Time [s]')
#     ax.legend(loc='best')
# #     ax.xlim(times[0],times[-1])

#     ##normalizing the data with I0######################################
#     #autocorrelation...
#     #cross-correlation...
    
#     if I0_normalization:
#         max_I_sq = max_I_sq / I0
    
#     ##I0 normalization end##############################################
    

    
    
#     from matplotlib.ticker import ScalarFormatter
#     if logscale:
# #         plt.gca().set_xlim(times[0],times[-1])
#         ax.set_xscale('log')
#         ax.xaxis.set_major_formatter(ScalarFormatter())
        
#     if save == 1:
#         if filetimestamp == True:
#             # current date and time
#             now = datetime.now()
#             # timestamp = datetime.timestamp(now)
#             now = np.str_(now)
#             now = now.replace('-','')
#             now = now.replace(':','')
#             now = now.replace(' ','')
#             index = now.index('.')
#             now = now[:index]
#         else:
#             now = ''
        
#         print('Saving in respective folder.')

#         directory_exists = os.path.isdir(data_dir + '/I_vs_t/')
#         if directory_exists == False:
#             os.makedirs(data_dir + '/I_vs_t/')
            
#         fp = data_dir + '/I_vs_t/I_vs_t_q_%s'%master_filename + '_' + now + '.png'
        
#         plt.savefig(fp,bbox_inches='tight') # 
        
#     plt.show()
    
#     plt.figure()
#     plt.scatter(times, max_I_sq, marker = '.', label=r'Intensity of the peak along $q_{//}$') 
#     plt.title(r'$q_z$ = ' + np.str_(np.round(convert_pixel_to_q(0,y_avg)[2],decimals=2)) + r' $nm^{-1}$')
#     plt.ylabel('Intensity [A.U.]')
#     plt.xlabel(r'Time [s]')
#     plt.legend(loc='best')
# #     plt.gca().set_ylim(1, 40000.0)
# #     plt.yscale('log')
#     if save == 1:
#         plt.savefig('S_vs_t_%s.pdf'%master_filename)

#     plt.show()
#     return(times,qs,lowbounds,highbounds,max_I_sq)

def read_and_get_sq_peak_q_at_different_t(select_frames = [], startframe = 0 , endframe = 0, peak = 0, logframe_separate = False, frame_separation = 0,
                                          bin_num = 1, xslice = [0,2160], yslice = 1450, spline = False, SG = False, box_size  = 59, polynomial_order = 1,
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
            img = np.rot90(np.flip(img_full[i],axis=0))
            # for j in range(bin_num):
            #     img+=FD.rdframe(i+j-bin_num//2)
            pixelinfo = np.linspace(np.round(convert_pixel_to_q(xslice[0],y_avg-y_pixel_deltas[i])[1],decimals=2), np.round(convert_pixel_to_q(xslice[1],y_avg-y_pixel_deltas[i])[1],decimals=2),len(img[y_avg,xslice[0]:xslice[1]]))
            
            yslice_move = [np.rint(yslice[0] - y_pixel_deltas[i]).astype(int) , np.rint(yslice[1] - y_pixel_deltas[i]).astype(int)]
            # print(yslice_move)

            if SG:
                img = sgolay2d( img, window_size=box_size, order=polynomial_order)   

            if spline: # we will smoothened the splien fit again with SG if SG is enabled
                img = img[yslice[0]:yslice[1],xslice[0]:xslice[1]]
                img_shape = np.shape(img)
                x = np.arange(0, img_shape[1], 1)
                y = np.arange(0, img_shape[0], 1)
                xx, yy = np.meshgrid(x, y)
                img_raw = img[yy,xx] #np.sin(xx**2+yy**2)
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
                    The_slice = np.average(img[yslice_move[0]:yslice_move[1],xslice[0]:xslice[1]],axis=0)
                else:
                    The_slice = img[yslice,xslice[0]:xslice[1]]
                # print(The_slice)   


            if peak == 0:
                # print(len(The_slice))
                print('Peak finding is on!')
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
            img = np.rot90(np.flip(img_full[i],axis=0))
            # for j in range(bin_num):
            #     img+=FD.rdframe(i+j-bin_num//2)
            pixelinfo = np.linspace(np.round(convert_pixel_to_q(xslice[0],y_avg)[1],decimals=2), np.round(convert_pixel_to_q(xslice[1],y_avg)[1],decimals=2),len(img[y_avg,xslice[0]:xslice[1]]))


            if SG:
                img = sgolay2d( img, window_size=box_size, order=polynomial_order)   

            if spline: # we will smoothened the splien fit again with SG if SG is enabled
                img = img[yslice[0]:yslice[1],xslice[0]:xslice[1]]
                img_shape = np.shape(img)
                x = np.arange(0, img_shape[1], 1)
                y = np.arange(0, img_shape[0], 1)
                xx, yy = np.meshgrid(x, y)
                img_raw = img[yy,xx] #np.sin(xx**2+yy**2)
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
                    The_slice = np.average(img[yslice[0]:yslice[1],xslice[0]:xslice[1]],axis=0)
                else:
                    The_slice = img[yslice,xslice[0]:xslice[1]]
                # print(The_slice)   


            if peak == 0:
                # print('Peak finding is on!')
                # print(len(The_slice))
                index_max_sq = np.argmax(The_slice)
            else:
                # print('Peak finding is NOT on!')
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


############################################################################################################
########   xxxxxxxxxx  Plot & fit I vs t for different q// @given ROI end   xxxxxxxxxxxx ############
############################################################################################################






############################################################################################################
########   xxxxxxxxxx  Get R (by exp fit) & plot R vs q// @given ROI start   xxxxxxxxxxxx ############
############################################################################################################

def visualize_expfunc_for_intensity_vs_time_along_q_parallel(yslicestart,ysliceend,xslicestart,xsliceend,delx,startframe,endframe, I0_bottom,I0_top,I0_left,I0_right, 
                                                             p0_values = [1.3,0.04,0.1], tracking_move = False, y_pixel_deltas = [], I0_normalization = False, deadpixelMaxI = 4294967295, N_deadpixel = 1,
                                                             q_number = 0, I0_factor = 1, I0 = [], interpolate=False, Structure_factor_correction = 1, robust_fit = False, save = 0, filetimestamp = True, ylim = []):
    import scipy as sp
    from scipy.optimize import least_squares
    
    
    loop = np.arange(xslicestart,xsliceend,delx)
    Is=np.zeros((len(loop),endframe-startframe,2))
    pos = 0
    y_avg = (ysliceend-yslicestart)//2
    
    yslice_move = []
    
    if tracking_move:
        for i in tqdm(range(startframe,endframe)):
            img = np.rot90(np.flip(img_full[i],axis=0))
            yslice_move = [np.rint(yslicestart - y_pixel_deltas[i]).astype(int) , np.rint(ysliceend - y_pixel_deltas[i]).astype(int)]

            for j in range(len(loop)):
                Is[j,pos,0] = pos*datatakingtime #labelling time since it will be useful for fitting with log later .. use either i or pos here
                Is[j,pos,1] = Structure_factor_correction*(np.sum(img[yslice_move[0]:yslice_move[1],loop[j]:loop[j]+delx]))
                if Is[j,pos,1] > 1E9:
                    Is[j,pos,1] = Is[j,pos,1] - N_deadpixel * deadpixelMaxI
                if I0_normalization:
                    Is[j,pos,1] = Is[j,pos,1]/(I0_factor*np.sum(img[I0_bottom:I0_top,I0_left:I0_right])/((I0_top-I0_bottom)*(I0_right-I0_left)))
               
            pos += 1
    else:
        for i in tqdm(range(startframe,endframe)):
            img = np.rot90(np.flip(img_full[i],axis=0))

            for j in range(len(loop)):
                Is[j,pos,0] = pos*datatakingtime #labelling time since it will be useful for fitting with log later .. use either i or pos here
                Is[j,pos,1] = Structure_factor_correction*(np.sum(img[yslicestart:ysliceend,loop[j]:loop[j]+delx]))
                if Is[j,pos,1] > 1E9:
                    Is[j,pos,1] = Is[j,pos,1] - N_deadpixel * deadpixelMaxI
                if I0_normalization:
                    Is[j,pos,1] = Is[j,pos,1]/(I0_factor*np.sum(img[I0_bottom:I0_top,I0_left:I0_right])/((I0_top-I0_bottom)*(I0_right-I0_left)))
            pos += 1
        
        
        
    
    plt.figure()
    plt.scatter(Is[q_number,:,0], Is[q_number,:,1], marker = '.', label=r'Intensity at $q_{//}$ in the unit of pixel = %s' %q_number*delx) 
    plt.plot(Is[q_number,:,0], exponential_function(Is[q_number,:,0],p0_values[0],p0_values[1],p0_values[2]),label = 'Fitted function')
    plt.ylabel('Intensity [A.U.]')
    plt.xlabel('Time [s]')
    plt.show()
    
    # Is_test = []
    # Is_test = np.float64(Is_test)
    # Is_test = exponential_function(Is[q_number,:,0],p0_values[0],p0_values[1],p0_values[2])
    # print(Is[q_number,:,0])
    # print(p0_values[0])
    # print(Is_test)
    # print (loop)
    
    for i in tqdm(range(len(loop))):
        plt.figure()
        if ylim:
            plt.ylim(ylim[0],ylim[1])
        plt.scatter(Is[i,:,0], Is[i,:,1], marker = '.', label=r'Intensity at $q_{//}$ in the unit of pixel = %s' %i*delx) 
        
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

            directory_exists = os.path.isdir(data_dir + '/I_vs_t/' + np.str_(np.round(convert_pixel_to_q(loop[1],y_avg)[2],decimals=2)) + '/')
            if directory_exists == False:
                os.makedirs(data_dir + '/I_vs_t/' + np.str_(np.round(convert_pixel_to_q(loop[1],y_avg)[2],decimals=2)) + '/')

            fp = data_dir + '/I_vs_t/' + np.str_(np.round(convert_pixel_to_q(loop[1],y_avg)[2],decimals=2)) + '/I_vs_t_q=%s'%(np.str_(np.round(convert_pixel_to_q(loop[i],y_avg)[1],decimals=2))) + '_' + now + '.png'

            plt.savefig(fp,bbox_inches='tight') #
        
        plt.show()

#     for i in tqdm(range(len(loop))):
#         plt.figure()
#         plt.scatter(Is[i,:,0], Is[i,:,1], marker = '.', label=r'Intensity at $q_{//}$ in the unit of pixel = %s' %i*delx) 
        
#         plt.ylabel('Intensity [A.U.]')
#         plt.xlabel('Time [s]')
#         plt.title('$q_{//}$ slice number:' + np.str_(i))
#         plt.show()
        
        if tracking_move:
            plt.figure()
            # image = np.rot90(np.flip(readImage(np.rint((endframe-startframe)/2),LUT,hdf5File),axis=0))
            image = np.rot90(np.flip(img_full[np.rint((endframe-startframe)/2)],axis=0))
            yslice_move = [np.rint(yslicestart - y_pixel_deltas[np.rint((endframe-startframe)/2).astype(int)]).astype(int) , np.rint(ysliceend - y_pixel_deltas[np.rint((endframe-startframe)/2).astype(int)]).astype(int)]
            plt.title('$q_{//}$ slice number:' + np.str_(i))
            plt.imshow(image[yslice_move[0]:yslice_move[1],loop[i]:loop[i]+delx],vmin=1e-3,vmax=1000,origin='lower',cmap='jet',aspect='equal')
        
        
        
    
    # plt.figure()
    # plt.plot(Is[q_number,:,0], exponential_function(Is[q_number,:,0],p0_values[0],p0_values[1],p0_values[2]),label = 'Fitted function')
    # plt.ylabel('Intensity [A.U.]')
    # plt.xlabel('Time [s]')
    # plt.show()
    
    return(Is)




def read_and_get_R_along_q_parallel(yslicestart,ysliceend,xslicestart,xsliceend,delx,startframe,endframe, I0_bottom,I0_top,I0_left,I0_right, p0_values = [1.3,0.04,0.1],  
                                    tracking_move = False, y_pixel_deltas = [], I0_factor = 1, I0 = [], deadpixelMaxI = 4294967295, N_deadpixel = 1, interpolate=False, Structure_factor_correction = 1, 
                                    robust_fit = False, save = 0, filetimestamp = True):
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
    Is=np.zeros((len(loop),endframe-startframe,2))
    pos = 0
    yslice_move = []
    y_avg = (ysliceend-yslicestart)//2
    
    if tracking_move:
        for i in tqdm(range(startframe,endframe)):
            img = np.rot90(np.flip(img_full[i],axis=0))
            yslice_move = [np.rint(yslicestart - y_pixel_deltas[i]).astype(int) , np.rint(ysliceend - y_pixel_deltas[i]).astype(int)]

            for j in range(len(loop)):
                
                Is[j,pos,0] = pos*datatakingtime #labelling time since it will be useful for fitting with log later .. use either i or pos here
                #Is[j,pos,1] = Structure_factor_correction*(np.sum(img[yslice_move[0]:yslice_move[1],loop[j]:loop[j]+delx]))/np.sum(img[I0_bottom:I0_top,I0_left:I0_right])#/((ysliceend-yslicestart)*((loop[j]+delx)-loop[j]))
                #Is[j,pos,1] = Structure_factor_correction*(np.sum(img[yslicestart:ysliceend,loop[j]:loop[j]+delx]))/(I0_factor*np.sum(img[I0_bottom:I0_top,I0_left:I0_right])/((I0_top-I0_bottom)*(I0_right-I0_left)))#/((ysliceend-yslicestart)*((loop[j]+delx)-loop[j]))
                Is[j,pos,1] = Structure_factor_correction*(np.sum(img[yslice_move[0]:yslice_move[1],loop[j]:loop[j]+delx]))/(I0_factor*np.sum(img[I0_bottom:I0_top,I0_left:I0_right])/((I0_top-I0_bottom)*(I0_right-I0_left)))
                # #######################substract the bad pixel in q// slice number 21 use brute force#######################
                # if Is[j,pos,1] > 1E6:
                #     Is[j,pos,1] = Structure_factor_correction*(np.sum(img[yslice_move[0]:yslice_move[1],loop[j]:loop[j]+delx]) - 4294967295)/(I0_factor*np.sum(img[I0_bottom:I0_top,I0_left:I0_right])/((I0_top-I0_bottom)*(I0_right-I0_left)))
                # ############################################################################################################
            pos += 1
    else:
        for i in tqdm(range(startframe,endframe)):
            img = np.rot90(np.flip(img_full[i],axis=0))

            for j in range(len(loop)):
                Is[j,pos,0] = pos*datatakingtime #labelling time since it will be useful for fitting with log later .. use either i or pos here
                Is[j,pos,1] = Structure_factor_correction*(np.sum(img[yslicestart:ysliceend,loop[j]:loop[j]+delx]))
                if Is[j,pos,1] > 1E9:
                    Is[j,pos,1] = Is[j,pos,1] - N_deadpixel * deadpixelMaxI
                Is[j,pos,1] = Is[j,pos,1]/(I0_factor*np.sum(img[I0_bottom:I0_top,I0_left:I0_right])/((I0_top-I0_bottom)*(I0_right-I0_left)))
            pos += 1
    
    Rs = np.zeros((len(loop),4))
    qs = np.zeros((len(loop),1))
    params_new = []
    params_std_new = []
    chi_new = []
    to_delete_ = []
    pos = 0
    # params_init = [1.3, 0.04,0.1]
    params_init = p0_values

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
        # print(params_new)
        # print(params_new[i])
        if i == 11:
            p0_values = params_init
        else:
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
    
    ##Exponential fit end###############################################
    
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
    # for i in tqdm(range(np.int(len(R_copy[:,1])))):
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
    
    return(Rs,Is,qs,np.asarray(params_new),np.asarray(params_std_new),np.asarray(chi_new))

############################################################################################################
########   xxxxxxxxxx  Get R (by exp fit) & plot R vs q// @given ROI end   xxxxxxxxxxxx ############
############################################################################################################





############################################################################################################
########   xxxxxxxxxx  Plot & fit I vs q// for different t @given ROI start   xxxxxxxxxxxx ############
############################################################################################################

def read_and_get_sq_q_at_different_t(select_frames = [], startframe = 0 , endframe = 0, frame_separation = 0, xslice = [0,2160], yslice = 1450, 
                                     logscale = True, logscale_q = False, symlogscale_q = False, norm_corrector = 1, background_constant = 0, ylim = [], 
                                     pixelinfo = np.zeros(2),sqs = [], i_s = [], q_z = 0, pwrlawfit = False, start_q = 0, end_q = 0.39, 
                                     tracking_move = False, I0 = [], I0_normalization = False, y_pixel_deltas = [], save = 0, filetimestamp = True, legend_switch = True):
    sqs=[]
    i_s = []
    loop = np.arange(startframe,endframe,frame_separation)
        
    if isinstance(yslice, list):
        y_avg = (yslice[1]+yslice[0])//2
    else:
        y_avg = yslice
    fig, ax = plt.subplots(figsize=(10, 5))
    ax.grid(color='grey', linestyle='-', which='both', axis = 'y', linewidth=1, alpha=0.2)

    if tracking_move:
        for i in tqdm(loop):
            img = np.rot90(np.flip(img_full[i],axis=0))

            pixelinfo = np.linspace(np.round(convert_pixel_to_q(xslice[0],y_avg-y_pixel_deltas[i])[1],decimals=2), np.round(convert_pixel_to_q(xslice[1],y_avg-y_pixel_deltas[i])[1],decimals=2),len(img[y_avg,xslice[0]:xslice[1]])) #- 0.017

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
                    sq = np.average(img[yslice_move[0]:yslice_move[1],xslice[0]:xslice[1]],axis=0)
                    ax.scatter(pixelinfo, sq/I0[i]*norm_corrector*masker-background_constant, marker = '.', label='t = ' + np.str_(np.int(i*datatakingtime)) + ' s.') #subtract the background (assume the background intensity is a contant)
                else:
                    sq = np.average(img[yslice_move[0]:yslice_move[1],xslice[0]:xslice[1]],axis=0)
                    ax.scatter(pixelinfo, sq*norm_corrector*masker-background_constant, marker = '.', label='t = ' + np.str_(np.int(i*datatakingtime)) + ' s.') #subtract the background (assume the background intensity is a contant)
            else:
                sq = img[yslice,xslice[0]:xslice[1]]
                ax.scatter(pixelinfo, sq*norm_corrector*masker-background_constant, marker = '.', label='t = ' + np.str_(np.int(i*datatakingtime)) + ' s.')
                # sqs.append(sq*norm_corrector*masker)
            sqs.append(sq*norm_corrector*masker-background_constant)
            i_s.append(i)
    else:
        for i in tqdm(loop):
            img = np.rot90(np.flip(img_full[i],axis=0))

            pixelinfo = np.linspace(np.round(convert_pixel_to_q(xslice[0],y_avg)[1],decimals=2), np.round(convert_pixel_to_q(xslice[1],y_avg)[1],decimals=2),len(img[y_avg,xslice[0]:xslice[1]])) #- 0.017

            # #get the mask
            # masker = np.average(mask[yslice[0]:yslice[1],xslice[0]:xslice[1]],axis=0).tolist() 
            # masker = np.asarray(masker)
            # masker[:] = 1
            # masker[990:1030] = 0
            masker = 1
            
# #            print(np.where(masker==0)[0])  ....then multiply 
            if isinstance(yslice, list):
                sq = np.average(img[yslice[0]:yslice[1],xslice[0]:xslice[1]],axis=0)
                ax.scatter(pixelinfo, sq*norm_corrector*masker-background_constant, marker = '.', label='t = ' + np.str_(np.int(i*datatakingtime)) + ' s.') #subtract the background (assume the background intensity is a contant)
            else:
                sq = img[yslice,xslice[0]:xslice[1]]
                ax.scatter(pixelinfo, sq*norm_corrector*masker-background_constant, marker = '.', label='t = ' + np.str_(np.int(i*datatakingtime)) + ' s.')
                # sqs.append(sq*norm_corrector*masker)
            sqs.append(sq*norm_corrector*masker-background_constant)
            i_s.append(i)

    if ylim == [5,3.3E3]:
        ax.set_title(r'$q_z′$ = ' + '0.21' + r' $nm^{-1}$')
    else:
        ax.set_title(r'$q_z′$ = ' + np.str_(np.round(convert_pixel_to_q(0,y_avg)[7],decimals=2)) + r' $nm^{-1}$')
    q_z = np.str_(np.round(convert_pixel_to_q(0,y_avg)[2],decimals=2))
    print('qz and y_avg are %s %s' %(q_z,y_avg))
    # ax.set_ylabel(r'Normalized Intensity [$nm^4$]')
    ax.set_ylabel(r'Normalized Intensity [a.u.]')
    
    ax.set_xlabel(r'$q_{//}$ [$nm^{-1}$]')
    
    
    # ax.set_xlim(pixelinfo[30],pixelinfo[-25])
    
##  power law fitting ##########################
    if pwrlawfit:
        index_start_q = closest(pixelinfo, start_q)
        index_end_q = closest(pixelinfo, end_q)

        #sliced data
        sliced_q = pixelinfo[index_start_q : index_end_q]

        loop_powfit = range(0, len(i_s))
        for i in tqdm(loop_powfit):
            sliced_sqs = sqs[i][index_start_q : index_end_q]
            popt_log,pcov_log,ydatafit_log = curve_fit_log(sliced_q, sliced_sqs, pixelinfo[253:500]) ##only positive q
            ax.plot(pixelinfo[253:500], ydatafit_log, '--', label = 'fit: a=%5.3f, b=%5.3f' % tuple(popt_log))
            perr = np.sqrt(np.diag(pcov_log))
            print(perr)
            # print('standard deviation errors: %' % tuple(pcov_log))
        
## end fitting #################################

    if logscale:
        if ylim:
            ax.set_ylim(ylim[0], ylim[1])
        ax.set_yscale('log')
    else:
        if ylim:
            ax.set_ylim(ylim[0], ylim[1])
        
    if logscale_q:
        ax.set_xscale('log')
        ax.set_xlim(pixelinfo[253],pixelinfo[499])
    else:
        # ax.set_xlim(pixelinfo[0],pixelinfo[499])
        ax.set_xlim(pixelinfo[30],pixelinfo[-25])
    
    if symlogscale_q:
        ax.set_xscale('symlog', linthresh = 0.01)
    
    if legend_switch:
        ax.legend(loc='best', ncol=1)
        # # Place a legend to the right of this smaller subplot.
        # ax.legend(bbox_to_anchor=(1.05, 1),loc='upper left', borderaxespad=0.)
    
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
            
        fp = data_dir + '/I_vs_q/I_vs_q_timeslice_%s'%master_filename + '_' + now + '.png'
        
        # plt.savefig(fp,bbox_inches='tight',transparent=True) # 
        plt.savefig(fp) # 
        
    plt.show()
    metadata = select_frames + [startframe, endframe, frame_separation, xslice, yslice]
    return(pixelinfo,sqs, i_s, q_z,metadata)

############################################################################################################
########   xxxxxxxxxx  Plot & fit I vs q// for different t @given ROI end   xxxxxxxxxxxx ############
############################################################################################################

############################################################################################################
############################################################################################################
########   xxxxxxxxx  Analysis for realtime data end   xxxxxxxxxxx ############
############################################################################################################
############################################################################################################


