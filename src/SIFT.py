import numpy as np 

from src.img_processing import(
    as_float_gray,
    gaussian_blur,
    compute_gradient,
    bilinear_interpolation
)

from src.harris import harris_detector

def build_gaussian_pyramid(gray, octaves=2,
                           intervals=3, sigma0=1.6):
    base=gaussian_blur(
        as_float_gray(gray), sigma0
    )

    pyramid=[]

    k=2**(1/intervals)

    for o in range(octaves):
        levels=[base]
        for j in range(1, intervals+3):
            prev_sigma=sigma0 * k**(j-1)
            sigma=sigma0 * k**j

            delta=np.sqrt(
                sigma**2 - prev_sigma**2
            )

            blurred = gaussian_blur(
                levels[-1], delta
            )

            levels.append(blurred)
        pyramid.append(levels) 
        base = levels[intervals][::2, ::2]
    return pyramid

#DoG
def build_dog_pyramid(pyramid): 
    return [
        [
            levels[j+1] - levels[j] 
            for j in range(len(levels)-1)
         ]
        for levels in pyramid
    ]

#특징점 검출
def detect_extrema(dogs, contrast=0.008,
                   max_points=1800):

    points = []

    for o, levels in enumerate(dogs):

        for j in range(1, len(levels)-1):

            center = levels[j][1:-1, 1:-1]

            h, w = levels[j].shape

            high = center > contrast
            low = center < -contrast

            for dz in (-1, 0, 1):
                for dy in (-1, 0, 1):
                    for dx in (-1, 0, 1):

                        # 자기 자신은 제외
                        if dz == dy == dx == 0:
                            continue

                        neighbor = levels[j+dz][
                            1+dy:h-1+dy,
                            1+dx:w-1+dx
                        ]

                        high &= center > neighbor
                        low &= center < neighbor

            ys, xs = np.where(high | low)

            for y, x in zip(ys+1, xs+1):

                response = abs(levels[j][y, x])

                points.append(
                    (x, y, o, j, response)
                )

    points.sort(
        key=lambda p: p[4], reverse=True
    )

    return points[:max_points]

#SFIT Descriptor
def assign_orientation(i_x, i_y, x, y):
    h, w =i_x.shape
    gx=i_x[
        max(0,y-8):min(h,y+9),
        max(0, x-8):min(w,x+9)
    ]

    gy= i_y[
        max(0, y-8):min(h,y+9),
        max(0, x-8):min(w, x+9)
    ]

    mag=np.hypot(gx, gy)

    # Gradient Orientation
    angle=np.mod(
        np.arctan2(gy,gx), 2*np.pi
    )

    #36개 bin
    bins=np.floor(
        angle*36/(2*np.pi)
    ).astype(int)%36

    hits=np.bincount(
        bins.ravel(),
        weights=mag.ravel(),
        minlength=36
    )

    theta=(np.argmax(hits)+0.5)*2*np.pi/36

    return theta

def compute_descriptor(i_x, i_y, x, y, theta,
                       sample_step=1.0,
                       gaussian_weight=False,
                       clipping=False):

    v, u = np.mgrid[-7.5:8.5, -7.5:8.5]

    c = np.cos(theta)
    s = np.sin(theta)

    # Improvement A: Scale-dependent Window
    xx = x + sample_step * (c*u-s*v)
    yy = y + sample_step * (s*u+c*v)

    h, w = i_x.shape

    if (xx.min() < 0 or xx.max() > w-1
        or yy.min() < 0 or yy.max() > h-1):

        return None

    gx = bilinear_interpolation(
        i_x, xx, yy
    )

    gy = bilinear_interpolation(
        i_y, xx, yy
    )

    mag = np.hypot(gx, gy)

    # Improvement B: Gaussian Weighting
    if gaussian_weight:

        weights = np.exp(
            -(u**2 + v**2) / (2*8.0**2)
        )

        mag = mag * weights

    angle = np.mod(
        np.arctan2(gy, gx)-theta,
        2*np.pi
    )

    bins = np.floor(
        angle*8/(2*np.pi)
    ).astype(int) % 8

    cell = (
        np.arange(16)[:, None]//4 * 4
        + np.arange(16)[None, :]//4
    )

    descriptor = np.bincount(
        (cell*8+bins).ravel(),
        weights=mag.ravel(),
        minlength=128
    )

    norm = np.linalg.norm(descriptor)

    if norm == 0:
        return None

    descriptor = descriptor / norm

    # Improvement C: Descriptor Clipping
    if clipping:

        descriptor = np.minimum(
            descriptor, 0.2
        )

        descriptor = (
            descriptor
            / np.linalg.norm(descriptor)
        )

    return descriptor.astype(np.float32)

#Detector+Descriptor
def sift_features(gray, detector='sift',
                  max_points=1800,
                  contrast=0.008,
                  scale_window=False,
                  gaussian_weight=False,
                  clipping=False):
    if detector=='sift':
        pyramid = build_gaussian_pyramid(gray)
        dogs=build_dog_pyramid(pyramid)

        points =detect_extrema(
            dogs,contrast, max_points
        )
    elif detector=='harris':
        pyramid=[[
            gaussian_blur(
                as_float_gray(gray), 1.6
            )
        ]]

        points=[
            (x,y,0,0,0)
            for x,y in harris_detector (
                gray, max_pointers=max_points
            )
        ]
    else:
        raise ValueError('Unknown detector')

    xy=[]
    descriptors=[]
    gradients = {}

    for x,y,o,j,_ in points:

        if (o,j) not in gradients:

            gradients[o,j] = compute_gradient(
                pyramid[o][j]
            )

        i_x, i_y = gradients[o,j]

        theta = assign_orientation(
            i_x, i_y, x, y
        )

        step = 1.0

        if scale_window and detector == 'sift':

            step = 2**((j-2)/3)

        desc = compute_descriptor(
            i_x, i_y, x, y, theta,
            sample_step=step,
            gaussian_weight=gaussian_weight,
            clipping=clipping
        )

        if desc is not None:

            xy.append(
                (x*2**o, y*2**o)
            )

            descriptors.append(desc)

    return (
        np.asarray(xy).reshape(-1,2),
        np.asarray(
            descriptors, dtype=np.float32
        ).reshape(-1,128)
    )