import cv2,numpy as np
FS=.40;L=np.load('layers.npz');fl=L['flag'];P=L['P'];s=105/910;BT=np.load('bt.npy')
p=cv2.imread('film-files/part-2/1-picking-teams.png');h,w=p.shape[:2];TK=1530/1080
# same small stretch as before: film = picture scaled 1.0063 in height
Mh=np.array([[w/1530,0,0],[0,h/1920*1.0063/TK,0]],np.float32);TH=int(round(1908*TK));t=cv2.warpAffine(p,Mh,(1530,TH),flags=cv2.INTER_LINEAR+cv2.WARP_INVERSE_MAP,borderMode=cv2.BORDER_REFLECT).astype(np.float32)
t0=cv2.imread('teams0.png').astype(float);print('match',np.abs(cv2.resize(t,(1080,1908),interpolation=cv2.INTER_AREA)-t0).mean())
q=fl.copy();q[...,:3]*=q[...,3:]/255;q=cv2.GaussianBlur(q,(0,0),1.5)
def put(k,size,S=6):
    a=s*FS*k*S;c=((P-[500,1055])*s+BT[:2])*k*S;M=np.array([[a,0,c[0]-a*P[0]],[0,a,c[1]-a*P[1]]],np.float32);W2=int(200*k*S);o=np.zeros((size[1],size[0],4),np.float32)
    big=cv2.warpAffine(q,M,(W2,int(1200*k*S)),flags=cv2.INTER_LINEAR);r=cv2.resize(big,(int(200*k),int(1200*k)),interpolation=cv2.INTER_AREA);o[:r.shape[0],:r.shape[1]]=r;return o
o=put(1,(1080,1908));np.save('tiny2.npy',o);oh=put(TK,(1530,TH));t=t*(1-oh[...,3:]/255)+oh[...,:3];cv2.imwrite('teamsH.png',t.clip(0,255).astype(np.uint8))
