import cv2 as cv 
import numpy as np 

def BilateralFilter(img,d,sigma_color,sigma_space):
    """
    Manual bilateral filter implementation 
    """

    pad=d//2 #adjust the padding variable to be b/2
    height,width=img.shape[:2] #extract the shapes of the image 
    output=np.zeros((height,width),dtype=np.float64) #output matrix to store the result 

    # Boundary padding: Extends image so a d x d neighborhood fits on edge pixels
    img_padded = np.pad(img, pad, mode='reflect').astype(np.float64)

    # ------------------------------------------------------------------
    #SPATIAL GAUSSIAN WEIGHTS (G_s)
    # Equation: G_s(x, y) = exp( - ((x - x_0)^2 + (y - y_0)^2) / (2 * sigma_space^2) )
    # ------------------------------------------------------------------
    y_coords,x_coords=np.mgrid[-pad:pad+1,-pad:pad+1]

    # spatial_dist_sq = (x - x_0)^2 + (y - y_0)^2 = ||p - q||^2
    spatial_dist_sq=x_coords**2+y_coords**2

    # spatial_weights = exp( - ||p - q||^2 / (2 * sigma_s^2) )
    spatial_weights=np.exp(-spatial_dist_sq/(2 * (sigma_space**2)))


    # ------------------------------------------------------------------
    #SLIDING WINDOW ITERATION OVER EVERY PIXEL
    # For target pixel p at coordinates (i, j)
    # ------------------------------------------------------------------

    for i in range(height):
        for j in range(width):
            # Extract neighborhood S around pixel p: { q | q in window }
            window = img_padded[i : i + d, j : j + j + d] if False else img_padded[i : i + d, j : j + d]

            #center value I(p)
            center_val=img_padded[i+pad,j+pad]

            # ----------------------------------------------------------
            # RANGE / COLOR GAUSSIAN WEIGHTS (G_r)
            # Equation: G_r(q) = exp( - (I(p) - I(q))^2 / (2 * sigma_color^2) )
            # ----------------------------------------------------------
            # color_diff = I(q) - I(p)
            color_diff=window-center_val

            # color_weights = exp( - |I(p) - I(q)|^2 / (2 * sigma_r^2) )
            color_weights=np.exp(-(color_diff**2)/(2*(sigma_color**2)))

            # ----------------------------------------------------------
            #COMBINED UNNORMALIZED WEIGHTS (W_unnormalized)
            # Equation: W(p, q) = G_s(||p - q||) * G_r(|I(p) - I(q)|)
            # ----------------------------------------------------------
            combo_weights=spatial_weights*color_weights 


            # ----------------------------------------------------------
            # 5NORMALIZATION FACTOR (W_p)
            # Equation: W_p = sum_{q in S} W(p, q)
            # ----------------------------------------------------------
            normalization_factor = np.sum(combo_weights)


            # ----------------------------------------------------------
            #FINAL WEIGHTED AVERAGE
            # Equation: I_filtered(p) = ( sum_{q in S} I(q) * W(p, q) ) / W_p
            # ----------------------------------------------------------

            output[i,j]=np.sum(window*combo_weights)/normalization_factor

            # Clip pixel intensities to standard byte range [0, 255]
    return np.clip(output, 0, 255).astype(np.uint8)

img=cv.imread('cats.jpg', cv.IMREAD_GRAYSCALE)


if img is not None:
    my_bilateral=BilateralFilter(img,d=9,sigma_color=75,sigma_space=75)
    cv_bilateral = cv.bilateralFilter(img, d=9, sigmaColor=75, sigmaSpace=75)

    cv.imshow('Custom Bilateral (Math Applied)', my_bilateral)
    cv.imshow('OpenCV Bilateral', cv_bilateral)
    cv.waitKey(0)
    cv.destroyAllWindows()
else:
    print("can not find the image ")
