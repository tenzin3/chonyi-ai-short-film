# One mala: the clean wrist of frame 178 is tracked onto every later frame of the fence shot.
import cv2,numpy as np
D=178;X0,X1,Y0,Y1=225,365,565,715
rd=lambda i:cv2.imread(f'/tmp/p/ml/{i:04d}.png');S=slice(Y0,Y1),slice(X0,X1)
d=rd(D);gd=cv2.cvtColor(d,6)[S]
h,w=gd.shape
# where to paint: both loops plus margin (crop coordinates; earlier zoom had origin 240,590)
P=np.float32([(36,44),(58,40),(86,60),(88,92),(74,118),(52,112),(22,76),(24,62)])+(240-X0,590-Y0)
m=np.zeros((h,w),np.float32);cv2.fillPoly(m,[np.int32(P)],1.);m=cv2.dilate(m,np.ones((5,5)));soft=cv2.GaussianBlur(m,(0,0),2.2)
al=(255*(cv2.dilate(m,np.ones((7,7)))<.5)).astype(np.uint8)
al[70:,:34]=0;al[130:]=0
M=np.eye(2,3,dtype=np.float32);out={};log=[];last=None
for i in range(D+1,316):
    f=rd(i);g=cv2.cvtColor(f,6)[S]
    try:cc,M2=cv2.findTransformECC(gd,g,M.copy(),cv2.MOTION_AFFINE,(3,200,1e-6),al,3)
    except cv2.error:cc=0
    if cc<.86:print('stop',i,round(cc,3));break
    M=M2;log.append((i,cc,M[0,2],M[1,2]));out[i]=(f,M.copy())
ks=sorted(out);A=np.stack([out[k][1].ravel() for k in ks]);kr=np.array([1,2,3,2,1])/9
pad=np.pad(A,((2,2),(0,0)),'edge');As=np.stack([np.convolve(pad[:,c],kr,'valid') for c in range(6)],1)
res=[]
for q,i in enumerate(ks):
    f=out[i][0];T=As[q].reshape(2,3).astype(np.float32);fl=cv2.INTER_CUBIC|cv2.WARP_INVERSE_MAP
    Ti=T  # maps donor coords to frame coords: invert for warpAffine without INVERSE flag
    dw=cv2.warpAffine(d[S],T,(w,h),flags=cv2.INTER_CUBIC,borderMode=cv2.BORDER_REFLECT).astype(np.float32);mw=cv2.warpAffine(soft,T,(w,h));hard=cv2.warpAffine(m,T,(w,h))
    c=f[S].astype(np.float32);ring=(cv2.dilate(hard,np.ones((13,13)))>.5)&(cv2.dilate(hard,np.ones((5,5)))<.5)
    dw+=np.median((c-dw)[ring],0)
    o=f.copy();o[S]=np.clip(c*(1-mw[...,None])+dw*mw[...,None],0,255).astype(np.uint8);cv2.imwrite(f'/tmp/p/ml/f{i:04d}.png',o)
    res.append(np.abs(c-dw)[ring].mean())
print(ks[0],ks[-1],'cc min',min(l[1] for l in log),'ring err max',max(res),'shift',log[0][2:],log[-1][2:])
# Frames 278 to 312: the defender passes behind the wrist. The real mala stays untouched, only the thin second loop is filled in.
import cv2,numpy as np
from scipy.optimize import minimize
rd=lambda i:cv2.imread(f'/tmp/p/ml/{i:04d}.png');X0,X1,Y0,Y1=205,365,565,715;S=slice(Y0,Y1),slice(X0,X1);h,w=Y1-Y0,X1-X0
r=rd(278)[S];c=r.astype(np.float32);dark=((c.mean(2)<100)&(c[...,2]-c[...,0]>8)).astype(np.uint8)
dark[:,:66]=0;dark[:70]=0;dark[c[...,2]>125]=0
n,lab,st,ce=cv2.connectedComponentsWithStats(dark)
k=1+st[1:,4].argmax();main=(lab==k).astype(np.uint8)
loop=np.zeros((h,w),np.uint8)
for q in range(1,n):
    if q!=k and st[q,4]>=3 and ce[q][0]<112:loop|=(lab==q).astype(np.uint8)
print('main',main.sum(),'loop',loop.sum());cv2.imwrite('ml_k.png',cv2.resize(np.hstack([r,cv2.merge([main*255,loop*0,loop*255])]),None,fx=4,fy=4,interpolation=cv2.INTER_NEAREST))
near=cv2.dilate(loop,cv2.getStructuringElement(2,(9,9)))
core=cv2.morphologyEx(cv2.dilate(loop,np.ones((3,3),np.uint8)),cv2.MORPH_CLOSE,np.ones((7,7),np.uint8))
don=cv2.imread('/tmp/p/ml/f0277.png')[S].astype(np.float32);rb=cv2.GaussianBlur(don[...,2]-don[...,0],(0,0),.6);ar=(rb>10).astype(np.uint8);ar[:,:40]=0
_,L_=cv2.connectedComponents(ar);armf=cv2.GaussianBlur(cv2.morphologyEx((L_==L_[118,75]).astype(np.uint8),cv2.MORPH_CLOSE,np.ones((3,3),np.uint8)).astype(np.float32),(0,0),.7)
band=cv2.GaussianBlur(cv2.dilate(core,cv2.getStructuringElement(2,(7,7))).astype(np.float32),(0,0),1.2)
al=cv2.dilate(main|loop,np.ones((3,3),np.uint8)).astype(bool);ys,xs=np.nonzero(al);cen=(xs.mean(),ys.mean())
def mat(p):
    R=cv2.getRotationMatrix2D(cen,-p[2],1.);R[0,2]+=p[0];R[1,2]+=p[1];return R.astype(np.float32)
P=np.zeros(3);Z=[]
for i in range(278,313):
    f=rd(i);g=f[S].astype(np.float32)
    cost=lambda p:np.minimum(np.abs(cv2.warpAffine(g,mat(p),(w,h),flags=cv2.INTER_LINEAR|cv2.WARP_INVERSE_MAP)[al]-c[al]),70).mean()
    b=min(((cost(P+(x,y,a)),x,y,a) for x in range(-14,15,2) for y in range(-10,11,2) for a in(-4,0,4)),key=lambda z:z[0])
    fit=minimize(cost,P+b[1:],method='Nelder-Mead',options=dict(xatol=.02,fatol=.005,initial_simplex=(P+b[1:])+np.array([[0,0,0],[1,0,0],[0,1,0],[0,0,2]])));P=fit.x
    W=lambda a,fl=cv2.INTER_LINEAR:cv2.warpAffine(a.astype(np.float32),mat(P),(w,h),flags=fl,borderMode=cv2.BORDER_REPLICATE)
    dw=W(don,cv2.INTER_CUBIC);am=W(armf);bd=W(band);mm=cv2.dilate((W(main)>.3).astype(np.uint8),np.ones((3,3),np.uint8))
    a=np.clip(bd,0,1)*(1-cv2.GaussianBlur(mm.astype(np.float32),(0,0),.6))
    q=(cv2.dilate((bd>.1).astype(np.uint8),np.ones((9,9)))>0)&(bd<.05)&(am>.98)&(mm<1);dw=dw+np.median((g-dw)[q],0)
    if i<288:                                      # nothing behind him yet: fence and court come along too
        over=np.clip(bd*(cv2.dilate((W(loop)>.2).astype(np.uint8),np.ones((5,5)))>0),0,1)*(am<.98)
    else:
        br=((W(near)>.2)&(g.mean(2)<118)&(g[...,2]-g[...,0]>2)&(am<.75)).astype(np.uint8);br=cv2.dilate(br,np.ones((3,3),np.uint8))&(1-mm)
        hole=(br|(am>.25)).astype(np.uint8);bg=cv2.inpaint(g.astype(np.uint8),hole,3,cv2.INPAINT_TELEA).astype(np.float32)
        e=cv2.GaussianBlur((br*(W(near)>.2)).astype(np.float32),(0,0),.6);over=None;g2=g*(1-e[...,None])+bg*e[...,None];g=np.where((am<.98)[...,None],g2,g)
    m_=a*am
    if over is not None:m_=np.maximum(m_,over*(1-mm))
    f[S]=np.clip(g*(1-m_[...,None])+dw*m_[...,None],0,255).astype(np.uint8);cv2.imwrite(f'ml/f{i:04d}.png',f)
    Z.append(o[40:140] if 0 else cv2.putText(cv2.resize(np.hstack([rd(i)[590:700,215:345],f[590:700,215:345]]),None,fx=2.5,fy=2.5,interpolation=cv2.INTER_CUBIC),f'{i} {fit.fun:.0f}',(5,22),0,.7,(0,0,255),2))
Z=[Z[j] for j in(0,8,10,11,12,14,15,16,18,20,24,34)]
cv2.imwrite('ml_j.jpg',np.vstack([np.hstack(Z[k:k+3]) for k in range(0,12,3)]))
