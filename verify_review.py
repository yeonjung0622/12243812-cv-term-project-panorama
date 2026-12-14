import os,sys,json,cv2,numpy as np,csv
from pathlib import Path
root=Path(__file__).resolve().parent;os.chdir(root);sys.path.insert(0,str(root))
from src.SIFT import sift_features
from src.matching import match_descriptors
from src.ransac import ransac_homography
from src.homography import reprojection_errors,project_points
from src.stitching import stitch_panorama
from src.warping import compute_canvas,inverse_warping
from test_pairs import rotated_copy,correct_matches
out=Path('results/review_checks');out.mkdir(parents=True,exist_ok=True)
report={}
imgs=[cv2.imread(str(p)) for p in sorted(Path('set1_frames').glob('frame_*.jpg'))];hs=[np.array(h) for h in json.load(open('stitching_stats.json'))['pair_homographies']]
report['e6']=[]
for i,H in enumerate(hs):
 T,shape=compute_canvas(imgs[i:i+2],[H,np.eye(3)]);_,m1=inverse_warping(imgs[i],T@H,shape);_,m2=inverse_warping(imgs[i+1],T,shape);ov=m1&m2
 widths=[int(x[-1]-x[0]+1) for row in ov if (x:=np.flatnonzero(row)).size]
 a=cv2.imread(f'results/E6/{i}-{i+1}_width_200.png');b=cv2.imread(f'results/E6/{i}-{i+1}_width_whole.png');dif=np.abs(a.astype(np.int16)-b.astype(np.int16))
 report['e6'].append(dict(pair=f'{i}-{i+1}',width_min=min(widths),width_median=float(np.median(widths)),width_max=max(widths),diff_pixels=int(np.any(dif>0,axis=2).sum()),mean_abs_overlap=float(dif[ov].mean()),max_abs=int(dif.max())))
print('E6',report['e6'],flush=True)
# mark manually chosen points on both original frames, for correspondence visual review
checks=json.load(open('checkpoints.json'))
for i,H in enumerate(hs):
 pts=np.array(checks[f'{i}-{i+1}']);a=imgs[i].copy();b=imgs[i+1].copy()
 for k,(x,y,u,v) in enumerate(pts,1):
  for im,px,py in [(a,x,y),(b,u,v)]:
   cv2.circle(im,(px,py),9,(0,0,255),2);cv2.putText(im,str(k),(px+11,py-7),cv2.FONT_HERSHEY_SIMPLEX,0.9,(0,0,255),2)
 cv2.imwrite(str(out/f'check_{i}.jpg'),np.vstack([a,b]))
# verify rotation transform using synthetic marker points + baseline actual rerun
img=cv2.cvtColor(imgs[0],cv2.COLOR_BGR2GRAY);xy,d=sift_features(img);report['e1b']=[]
for angle in [15,30,90]:
 target,T=rotated_copy(img,angle);xy2,d2=sift_features(target);m=match_descriptors(d,d2,ratio=.75);ok=correct_matches(xy,xy2,m,T)
 # verify forward transform by inverse recovery of several interior impulses
 residual=[]
 for x,y in [(640,360),(450,330),(800,420)]:
  marker=np.zeros_like(img);marker[y,x]=255;rot,mat=rotated_copy(marker,angle);v,u=np.indices(rot.shape);mass=rot.astype(float);center=np.array([(u*mass).sum()/mass.sum(),(v*mass).sum()/mass.sum()]);p=project_points(np.array([[x,y]]),mat)[0];residual.append(float(np.linalg.norm(center-p)))
 report['e1b'].append(dict(angle=angle,matches=len(m),correct=int(ok.sum()),marker_max_error=max(residual)))
 print('E1b',report['e1b'][-1],flush=True)
# E9 500 and 6000 same seed and fixed matches
images=[cv2.imread(str(p)) for p in sorted(Path('set2_frames').glob('frame_*.jpg'))];(xy1,d1),(xy2,d2)=[sift_features(cv2.cvtColor(im,cv2.COLOR_BGR2GRAY)) for im in images];m=match_descriptors(d1,d2,ratio=.75);a=xy1[m[:,0]];b=xy2[m[:,1]];report['e9']=[]
for n in [500,6000]:
 H,mask=ransac_homography(a,b,iterations=n,threshold=3,normalize=True,refit=True,seed=0);err=reprojection_errors(a,b,H);r=dict(iterations=n,matches=len(m),inliers=int(mask.sum()),inlier_ratio=float(mask.mean()),mean_inlier_error=float(err[mask].mean()),H=H.tolist());
 try:
  pano,_,_=stitch_panorama(images,[H],reference='middle',width=50);cv2.imwrite(str(out/f'set2_N{n}.png'),pano);r['canvas']=list(pano.shape[:2])
 except ValueError as e:r['status']=str(e)
 report['e9'].append(r);print('E9',r,flush=True)
json.dump(report,open(out/'verification.json','w'),indent=2)
