import cv2,numpy as np,glob
F=[cv2.imread(x) for x in sorted(glob.glob('/tmp/p/o1/*.png'))]
H,W=F[0].shape[:2]
def shape(c,ax,band,br):
    m=np.zeros((H,W),np.uint8);cv2.ellipse(m,c,ax,0,0,360,255,-1)
    cv2.ellipse(m,(c[0],c[1]),(ax[0]-band[0],ax[1]-band[1]),0,0,360,0,-1);cv2.fillPoly(m,[np.int32(br)],255);return m
KEY={2:shape((283,410),(85,25),(24,13),[(163,398),(206,398),(208,434),(182,450),(163,444)]),
24:shape((222,250),(99,103),(15,15),[(280,335),(300,312),(325,335),(305,368)]),
66:shape((200,507),(110,69),(18,17),[(78,560),(112,535),(140,560),(135,590),(80,600)])}
RNG={2:(0,23),24:(23,63),66:(63,91)}
M=[None]*len(F)
def step(i,j,A,k):
    g0,g1=[cv2.cvtColor(F[x],cv2.COLOR_BGR2GRAY) for x in(i,j)]
    p=cv2.goodFeaturesToTrack(g0,300,.01,6);q,st,_=cv2.calcOpticalFlowPyrLK(g0,g1,p,None,winSize=(25,25),maxLevel=3)
    ok=st[:,0]==1;T,_=cv2.estimateAffinePartial2D(p[ok],q[ok],ransacReprojThreshold=1.2)
    return np.vstack([T,[0,0,1]])@A
for k,(a,b) in RNG.items():
    A=np.eye(3);M[k]=A
    for j in range(k+1,b):A=step(j-1,j,A,k);M[j]=A
    A=np.eye(3)
    for j in range(k-1,a-1,-1):A=step(j+1,j,A,k);M[j]=A
def red(i,im):
    # recolour only the brown metal inside the tracked rim shape; ball, net and ink lines stay
    k=[k for k,(a,b) in RNG.items() if a<=i<b][0]
    z=cv2.warpAffine(KEY[k],np.float32(M[i][:2]),(W,H))/255.
    h=cv2.cvtColor(F[i],cv2.COLOR_BGR2HSV).astype(np.float32)
    o=np.clip((h[...,0]-13)/3,0,1)*np.clip((h[...,1]-28)/25,0,1)
    m=cv2.GaussianBlur((z*o).astype(np.float32),(0,0),.8)[...,None]
    g=cv2.cvtColor(F[i],cv2.COLOR_BGR2GRAY)[...,None].astype(np.float32)/175.
    c=np.clip(np.array([48,72,196],np.float32)*g,0,255)
    return np.clip(im*(1-m)+c*m,0,255).astype(np.uint8)
if __name__=='__main__':
    o=[]
    for i in [2,6,12,16,21,24,30,36,44,54,60,66,72,76,80,86]:o.append(cv2.resize(red(i,F[i]),(300,530)))
    cv2.imwrite('/tmp/p/z3.jpg',np.vstack([np.hstack(o[:8]),np.hstack(o[8:])]))
