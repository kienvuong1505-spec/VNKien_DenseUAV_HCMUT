import cv2
import os
import glob
from collections import defaultdict
import sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
from tool.get_property import find_GPS_image
from utils import get_fileNames
from tqdm import tqdm
from multiprocessing import Pool
'''
Crop corresponding satellite patches from UAV GPS coordinates (training split).
'''
root_dir = "/media/dmmm/4T-3/DataSets/DenseCV_Data/altitude_dataset/oridata/train/University_UAV_Images"
tif_dir = "/media/dmmm/4T-3/DataSets/DenseCV_Data/altitude_dataset/oridata/train/old_tif"
PlaceNameList = []

for root, PlaceName, files in os.walk(root_dir):
    PlaceNameList = PlaceName
    break

# PlaceNameList = os.listdir(root_dir)
# y = 10x-500
correspond_size = {'80':640,'90':768,'100':896}

place_info_dict = defaultdict(list)
with open(os.path.join(tif_dir,"PosInfo.txt"),"r") as F:
    context = F.readlines()
    for line in context:
        name = line.split(" ")[0]
        TN = float(line.split((" "))[1].split("TN")[-1])
        TE = float(line.split((" "))[2].split("TE")[-1])
        BN = float(line.split((" "))[3].split("BN")[-1])
        BE = float(line.split((" "))[4].split("BE")[-1])
        place_info_dict[name] = [TN,TE,BN,BE]


def process(place):
    place_root = os.path.join(root_dir,place)
    cur_TN,cur_TE,cur_BN,cur_BE = place_info_dict[place]
    satellite_tif = os.path.join(tif_dir,place + ".tif")

    BigSatellite = cv2.imread(satellite_tif)
    h,w,c = BigSatellite.shape
    JPG_List = get_fileNames(place_root,endwith=".JPG")
    for JPG in tqdm(JPG_List):
        satelliteTif = JPG.replace(".JPG","_satellite_old.tif")
        GPS_info = find_GPS_image(JPG)
        gps_dict_formate = list(GPS_info.values())[0]
        y = list(gps_dict_formate.values())
        E,N = y[3],y[1]
        satellite_size = correspond_size[JPG.split("/")[-2]]
        centerX = (E-cur_TE)/(cur_BE-cur_TE)*w  # pixel x of UAV position in satellite map
        centerY = (N-cur_TN)/(cur_BN-cur_TN)*h

        if centerY<satellite_size/2 or centerX<satellite_size/2 or centerX>w-satellite_size/2 or centerY>h-satellite_size/2:
            raise ValueError("Crop region exceeds image bounds")
            
        TLX = int(centerX-satellite_size/2)
        TLY = int(centerY-satellite_size/2)
        BRX = int(centerX+satellite_size/2)
        BRY = int(centerY+satellite_size/2)

        cropImage = BigSatellite[TLY:BRY,TLX:BRX,:]  # crop patch at target location

        cv2.imwrite(satelliteTif,cropImage)

p = Pool(10)
# Iterate over each location folder, load the full satellite map, and crop patches
for res in p.imap(process, PlaceNameList):
    pass
    
p.close()
    