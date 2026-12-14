import numpy as np

def match_descriptors(desc1, desc2, ratio=0.75): 
    matches=[] 

    if len(desc1) == 0 or len(desc2) ==0 : 
        return np.empty((0,2), dtype=int) 

    if ratio is not None and len(desc2) < 2: 
        return np.empty((0,2), dtype=int)

    for i, descriptor in enumerate(desc1):
        distances = np.linalg.norm(
            desc2-descriptor, axis=1 
        )

        order = np.argsort(distances) 

        best=order[0] 

        if ratio is None:
            matches.append((i, best))
        else:
            second = order[1]
            d1=distances[best]
            d2=distances[second] 

            if d1<ratio*d2:
                matches.append((i,best)) 
    return np.asarray(
        matches, dtype=int
    ).reshape(-1,2) 



