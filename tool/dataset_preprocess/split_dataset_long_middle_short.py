import os
import shutil
import glob
base_dir = "/home/dmmm/University-Release"

class MakeDataset():
    def __init__(self,name):
        self.name = name
        self.dir = os.path.join(base_dir, name)
        self.ori_dir = os.path.join(base_dir,"test")
        self.target_path = os.path.join(self.dir,"query_drone")
        # Copy query_drone images
        self.copy_pictures()
        # Copy remaining folders
        self.copy_other()


    def copy_pictures(self):
        class_list = os.listdir(os.path.join(self.ori_dir,"query_drone"))
        for i in class_list:
            # Create target class directory
            self.mkdir(os.path.join(self.target_path,i))

            # Slice images for Long / Middle / Short splits
            path = os.path.join(self.ori_dir,"query_drone",i)
            tar_path = os.path.join(self.target_path,i)
            img_list = os.listdir(path)
            img_list.sort()
            long_num = len(img_list)//3
            middle_num = len(img_list)//3*2
            short_num = len(img_list)
            if self.name =="Long":
                list = img_list[:long_num]
            elif self.name == "Middle":
                list = img_list[long_num:middle_num]
            elif self.name == "Short":
                list = img_list[middle_num:short_num]
            else:
                raise ValueError("Invalid name argument: must be 'Long', 'Middle', or 'Short'")

            # Copy images to target directory
            for j in list:
                path_j = os.path.join(path,j)
                path_t = os.path.join(tar_path,j)
                shutil.copyfile(path_j,path_t)




    def mkdir(self,path):
        if not os.path.exists(path):
            os.makedirs(path)

    def copy_other(self):
        filename_list = ["gallery_drone","gallery_satellite","query_satellite"]
        for i in filename_list:
            source_path = os.path.join(self.ori_dir,i)
            target_path = os.path.join(self.dir,i)
            shutil.copytree(source_path, target_path)




if __name__ == '__main__':
    MakeDataset("Long")
    MakeDataset("Middle")
    MakeDataset("Short")