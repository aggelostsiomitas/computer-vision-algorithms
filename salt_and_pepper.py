import cv2 as cv 
import random 

def SaltAndPepper(img):
    noisy_img=img.copy()
    h,w=noisy_img.shape

    #Randomly pick some pixels in the image for coloring them white 
    number_of_pixels = random.randint(300, 10000) 

    for i in range(number_of_pixels):
        #pick random x,y coordinates
        x_coords=random.randint(0,w-1)
        y_coords=random.randint(0,h-1)

        img[y_coords][x_coords]=255

    # Randomly pick some pixels in the image for coloring them black 
    number_of_pixels = random.randint(300, 10000) 
    for i in range(number_of_pixels):
            #pich random x,y coordinates
            x_coords=random.randint(0,w-1)
            y_coords=random.randint(0,h-1)
    
            img[y_coords][x_coords]=0
    return noisy_img

img=cv.imread('cats.jpg',cv.IMREAD_GRAYSCALE)
noisy=SaltAndPepper(img)
cv.imshow('Salt and Pepper',noisy)
cv.waitKey(0)
cv.destroyAllWindows()

    

