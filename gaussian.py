import cv2 as cv 
import numpy as np 

def GaussinBlur(img,ksize,sigma):

    pad=ksize//2 #adjust the padding variable to be b/2
    height,width=img.shape[:2] #extract the shapes of the image 
    output=np.zeros((height,width),dtype=np.float64) #output matrix to store the result 

    # Boundary padding: Extends image so a d x d neighborhood fits on edge pixels
    img_padded = np.pad(img, pad, mode='reflect').astype(np.float64)


    # ------------------------------------------------------------------
    #BUILD 2D GAUSSIAN KERNEL
    # Equation: G(x, y) = (1 / (2 * pi * sigma^2)) * exp( -(x^2 + y^2) / (2 * sigma^2) )
    # ------------------------------------------------------------------
    y,x=np.mgrid[-pad:pad+1,-pad:pad+1]

    # Exponential term: exp( -(x^2 + y^2) / (2 * sigma^2) )
    gaussian_kernel=np.exp(-(x**2+y**2)/(2*(sigma**2)))
    #full equation 
    gaussian_kernel/=2*np.pi*(sigma**2)
    

    # ------------------------------------------------------------------
    # SLIDING WINDOW CONVOLUTION OVER EVERY PIXEL
    # Equation: I_filtered(p) = sum_{q in W} I(q) * G(q)
    # ------------------------------------------------------------------
    for i in range(height):
        for j in range(width):
            window=img_padded[i:i+ksize,j:j+ksize]

            # Element-wise multiplication with kernel and summation
            output[i, j] = np.sum(window * gaussian_kernel)

    return np.clip(output, 0, 255).astype(np.uint8)


img=cv.imread('cats.jpg',cv.IMREAD_GRAYSCALE)

if img is not None:
    my_gaussian=GaussinBlur(img,ksize=5,sigma=1.5)
    cv_gaussian=cv.GaussianBlur(img,(5,5),sigmaX=1.5)

    cv.imshow('My gaussian',my_gaussian)
    cv.imshow('Opencv  gaussian',cv_gaussian)
    cv.waitKey(0)
    cv.destroyAllWindows()

