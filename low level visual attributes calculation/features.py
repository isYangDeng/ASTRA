"""NPRgeneral features ported from the supplied MATLAB and C implementations."""
import io
import numpy as np
from PIL import Image, ImageOps
from scipy import ndimage as ndi

FEATURES=['Colourfulness','Complexity','Contrast','Sharpness','Lineness','Mean','Std. Dev.','Noise']

def load_rgb(path, size=512):
    with Image.open(path) as im:
        im=ImageOps.exif_transpose(im).convert('RGB')
        if size is not None:
            w,h=im.size
            target=(max(3,round(w*size/max(w,h))),max(3,round(h*size/max(w,h))))
            if im.size!=target: im=im.resize(target,Image.Resampling.LANCZOS)
        return im.copy()

def matlab_grey(rgb):
    """MATLAB rgb2gray coefficients; preserve input class and integer rounding."""
    grey=np.asarray(rgb,dtype=float)@np.array([.298936021293775,.587043074451121,.114020904255103])
    if np.asarray(rgb).dtype==np.uint8:
        return np.floor(grey+.5).clip(0,255).astype(np.uint8)
    return grey

def _resize_bilinear_matlab(g,scale):
    """imresize(scale,'bilinear'): antialiased triangle, symmetric extension.

    Pixel centres follow MATLAB's half-pixel convention. Integer images are
    rounded after each separable pass, as in MATLAB imresize.
    """
    out=np.asarray(g,dtype=float)
    for axis in (0,1):
        n=out.shape[axis]; m=int(np.ceil(n*scale))
        centres=(np.arange(m)+.5)/scale-.5
        width=2/scale if scale<1 else 2.
        left=np.floor(centres-width/2).astype(int)
        indices=left[:,None]+np.arange(int(np.ceil(width))+2)
        distances=centres[:,None]-indices
        weights=np.maximum(0,1-np.abs(distances*scale))*scale if scale<1 else np.maximum(0,1-np.abs(distances))
        weights/=weights.sum(axis=1,keepdims=True)
        folded=indices%(2*n)
        folded=np.where(folded<n,folded,2*n-1-folded)
        moved=np.moveaxis(out,axis,0)
        out=np.moveaxis(np.einsum('ij,ij...->i...',weights,moved[folded]),0,axis)
        if np.asarray(g).dtype==np.uint8:
            out=np.floor(out+.5).clip(0,255).astype(np.uint8)
    return out

def complexity(g):
    """complexity.m: quality 50 JPEG and MATLAB uint8 saturated subtraction."""
    g=np.asarray(g,dtype=np.uint8)
    buf=io.BytesIO()
    Image.fromarray(g).save(buf,format='JPEG',quality=50,optimize=False,progressive=False)
    with Image.open(io.BytesIO(buf.getvalue())) as decoded:
        # I-J happens BEFORE double(K) in the supplied MATLAB function.
        delta=np.maximum(g.astype(float)-np.asarray(decoded,dtype=float),0)
    return np.sqrt(np.mean(delta**2))*len(buf.getvalue())/g.size

def contrast(g):
    # Supplied getGlobalContrastFactor.m (including its multiplication by 2.2,
    # not exponentiation, and powers-of-two bilinear resize, not block means).
    # run.m passes RGB, but the function's loops only visit W columns of the
    # flattened rIm(:,:), i.e. channel 1. Reproduce this historical behaviour.
    if np.asarray(g).ndim==3:
        g=np.asarray(g)[...,0]
    value=0.
    for i in range(1,10):
        resized=g if i==1 else _resize_bilinear_matlab(g,1/2**(i-1))
        L=100*np.sqrt(np.asarray(resized,dtype=float)/255*2.2)
        d=np.zeros_like(L);n=np.zeros_like(L)
        dx=np.abs(np.diff(L,axis=1));dy=np.abs(np.diff(L,axis=0))
        d[:,:-1]+=dx;d[:,1:]+=dx;n[:,:-1]+=1;n[:,1:]+=1
        d[:-1]+=dy;d[1:]+=dy;n[:-1]+=1;n[1:]+=1
        c=np.divide(d,n,out=np.zeros_like(d),where=n>0).mean()
        weight=(-.406385*(i/9)+.334573)*(i/9)+.0877526
        value+=weight*c
    return value

def sharpness(g):
    # Exact port of Bahrami's released MLVMap and MLVSharpnessMeasure.
    # The released code differs from the article: signed differences, top 1000,
    # exp(-.01*rank), and a zero-centred GGD second moment (RMS).
    x=g/255.; h,w=x.shape; centre=x[1:-1,1:-1]
    differences=[]
    for dy in range(3):
        for dx in range(3):
            if (dy,dx)==(1,1):continue
            shifted=np.zeros_like(x)
            shifted[dy:dy+h-2,dx:dx+w-2]=centre
            differences.append(shifted[1:-1,1:-1]-centre)
    v=np.sort(np.maximum.reduce(differences).ravel())[::-1]
    v=v[:min(1000,len(v))]*np.exp(-.01*np.arange(1,min(1000,len(v))+1))
    return np.sqrt(np.mean(v*v))

def lineness(g):
    # Exact kernels, factor/sigma suppression, reflected borders and sigma^2
    # normalisation from Lineness.c; the final mean excludes the outer pixel.
    score=0.
    for s in [2.,4.]:
        y,x=np.mgrid[-int(4*s):int(4*s)+1,-int(4*s):int(4*s)+1]
        exponent=np.exp(-(x*x+y*y)/(2*s*s))
        log_kernel=-(1-(x*x+y*y)/(2*s*s))/(3.141592654*s**4)*exponent
        derivative=y/(2*3.141592654*s**4)*exponent
        log=np.abs(ndi.correlate(np.asarray(g,dtype=float),log_kernel,mode='reflect'))
        gy=ndi.correlate(np.asarray(g,dtype=float),derivative,mode='reflect')
        gx=ndi.correlate(np.asarray(g,dtype=float),derivative.T,mode='reflect')
        log[(2/s)*np.hypot(gx,gy)>log]=0
        score+=s*s*log[1:-1,1:-1].mean()
    return score

def calculate(path,size=512):
    im=load_rgb(path,size);a=np.asarray(im,dtype=np.float64)
    r,g,b=a.transpose(2,0,1);rg=np.abs(r-g);yb=np.abs((r+g)/2-b)
    colourful=np.hypot(rg.std(),yb.std())+.3*np.hypot(rg.mean(),yb.mean())
    grey=a@np.array([.299,.587,.114])
    grey8=matlab_grey(a.astype(np.uint8))
    mask=np.array([[1,-2,1],[-2,4,-2],[1,-2,1]])
    # Supplied estimate_noise.m uses conv2's default FULL zero-padded output,
    # not valid convolution; its denominator is nevertheless (W-2)*(H-2).
    padded=np.pad(grey8.astype(float),2)
    full=ndi.convolve(padded,mask,mode='constant')[1:-1,1:-1]
    noise=np.abs(full).sum()*np.sqrt(np.pi/2)/(6*(grey8.shape[0]-2)*(grey8.shape[1]-2))
    # MLVSharpnessMeasure converts RGB to double/255 before rgb2gray.
    values=[colourful,complexity(grey8),contrast(a.astype(np.uint8)),sharpness(matlab_grey(a)),lineness(grey8),grey.mean(),grey.std(ddof=0),noise]
    return dict(zip(FEATURES,map(float,values)))
