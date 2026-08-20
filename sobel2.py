import cv2 as cv 
import numpy as np 

def mySobel( image,threshold=100):
    img=cv.imread(image,cv.IMREAD_GRAYSCALE)

    if img is None:
        raise FileNotFoundError('i could not find the image')

    img=img.astype(np.float64)
    h,w=img.shape

    #Define Sobel kernels
    smoothing = np.array([1, 2, 1], dtype=np.float32)     # Pascal/Gaussian smoothing: S
    diff = np.array([-1, 0, 1], dtype=np.float32)          # Central difference: D

    #Gx = S (vertical) ⊗ D (horizontal)
    Gx = np.kron(smoothing.reshape(3, 1), diff.reshape(1, 3))
    Gy = Gx.T
    
    #pad border to handle image edges
    padded=np.pad(img,pad_width=1,mode='edge')
    sub_matrices=np.array([padded[i:i+h,j:j+w]for i in range(3) for j in range(3)])

    # G_x(y, x) = 0  ∀ y ∈ [0, h-1], x ∈ [0, w-1]
    gx_response=np.zeros((h,w),dtype=np.float32)
    #G_y(y, x) = 0  ∀ y ∈ [0, h-1], x ∈ [0, w-1]
    gy_response=np.zeros((h,w),dtype=np.float32)

    for idx ,(k_x,k_y) in enumerate(zip(Gx.ravel(),Gy.ravel())):
        gx_response += sub_matrices[idx] * k_x#G_x(y, x) = ∑_{m=0}^2 ∑_{n=0}^2 P(y+m, x+n) ⋅ G_x(m, n)
        gy_response += sub_matrices[idx] * k_y#G_y(y, x) = ∑_{m=0}^2 ∑_{n=0}^2 P(y+m, x+n) ⋅ G_y(m, n)

    #compute magnitude ||∇I(y, x)|| = √( G_x(y, x)² + G_y(y, x)² )
    magnitude = np.sqrt(gx_response**2 + gy_response**2)

    #E(y, x) = 255  if ||∇I(y, x)|| > T  else  0   (where T = threshold)
    edge_map = np.where(magnitude > threshold, 255, 0).astype(np.uint8)
    cv.imwrite("sobel_custom_output.png", edge_map)
    cv.imshow("Custom Sobel Edges", edge_map)
    cv.waitKey(0)
    cv.destroyAllWindows()

mySobel('cats.jpg',threshold=100)
cv.waitKey(0)