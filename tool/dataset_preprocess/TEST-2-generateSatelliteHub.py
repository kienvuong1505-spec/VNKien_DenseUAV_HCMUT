# from google_interface import get_picture
import time
from google_interface_2 import get_picture
import os
from tqdm import tqdm
import numpy as np

'''
Generate satellite gallery patches for the test stage.
'''

def sixNumber(str_number):
    str_number=str(str_number)
    while(len(str_number)<6):
        str_number='0'+str_number
    return str_number


if __name__ == '__main__':# 30.32331706,120.37025917
    startE = 120.3524959718277       # top-left easting
    startN = 30.325763481658377
    endE = 120.36312306473656        # bottom-right easting (e.g. 30.32128231, 120.37425118)
    endN = 30.318953289529816
    start_time = time.time()
    margin = 0.0001
    # Root directory for images
    dir_path = r"/media/dmmm/CE31-3598/DataSets/DenseCV_Data/satelliteHub(Xianke_dense)"
    os.mkdir(dir_path)
    # GPS coordinates output file
    infoFile = "/media/dmmm/CE31-3598/DataSets/DenseCV_Data/satelliteHub(Xianke_dense)/PosInfo.txt"
    file = open(infoFile,"w")
    # Collect all JPG image paths in the directory
    # jpg_paths = get_fileNames(dir_path,endwith=".JPG")
    index = 0
    NorthList = np.linspace(startN, endN, int((startN - endN) / (margin)))
    EastList = np.linspace(startE,endE,int((endE-startE)/(margin)))
    pbar = tqdm(total=len(NorthList)*len(EastList))
    for North in NorthList:
        for East in EastList:
            east_left = East - margin
            east_right = East + margin
            north_top = North + margin
            north_bottom = North - margin

            # Output satellite patch path
            index_ = sixNumber(index)
            satellite_tif_path = os.path.join(dir_path,"{}.tif".format(index_))
            get_picture(east_left, north_top, east_right, north_bottom, 19, satellite_tif_path, server="Google")
            file.write("{} N{:.10f} E{:.10f}\n".format(index_,North,East))
            index+=1
            pbar.update()

file.close()
pbar.close()