# The real Tibetan flag design (Wikimedia Commons, Flag_of_Tibet.svg, public domain) placed over the keychain by hand
import cv2,numpy as np
a=cv2.imread('bagraw.png').astype(np.float32);f=cv2.imread('/tmp/flag/flag.png').astype(np.float32)
# the film's softer paint colors
def rec(f,src,dst,t=60):
    d=np.abs(f-np.array(src[::-1])).sum(2,keepdims=True);w=np.clip(1-d/t,0,1);return f*(1-w)+np.array(dst[::-1])*w
f=rec(rec(rec(rec(f,(245,226,10),(236,178,36),90),(218,37,29),(206,38,32)),(41,22,111),(50,34,112)),(255,255,255),(246,240,226),40)
C=np.float32([(75,490),(903,130),(1134,668),(311,1030)])/2+np.float32([30,1160]);K=4
H,W=f.shape[:2];x0,y0,x1,y1=40,1200,620,1700
M=cv2.getPerspectiveTransform(np.float32([(0,0),(W,0),(W,H),(0,H)]),(C-[x0,y0]).astype(np.float32)*K)
sz=((x1-x0)*K,(y1-y0)*K);g=cv2.resize(cv2.warpPerspective(f,M,sz,flags=cv2.INTER_AREA,borderMode=cv2.BORDER_REPLICATE),(x1-x0,y1-y0),interpolation=cv2.INTER_AREA)
q=np.zeros((sz[1],sz[0]),np.uint8);cv2.fillConvexPoly(q,np.round((C-[x0,y0])*K).astype(np.int32),255);al=cv2.resize(q,(x1-x0,y1-y0),interpolation=cv2.INTER_AREA).astype(np.float32)/255
o=a[y0:y1,x0:x1]
# ring and hole stay in front
hsv=cv2.cvtColor(o.astype(np.uint8),cv2.COLOR_BGR2HSV);Y,X=np.mgrid[y0:y1,x0:x1];zone=(X>455)&(Y<1296)
keep=(zone&((hsv[...,1]<105))).astype(np.uint8)
cx,cy=880/2+30,229/2+1160;keep|=((X-cx)**2+(Y-cy)**2<15**2).astype(np.uint8)
keep=cv2.GaussianBlur(cv2.dilate(keep,np.ones((3,3))).astype(np.float32),(3,3),0);al=al*(1-keep)
# paper grain from the plain court of the same picture
gr=cv2.cvtColor(a[60:60+(y1-y0),40:40+(x1-x0)].astype(np.uint8),cv2.COLOR_BGR2GRAY).astype(np.float32);gr=np.clip((gr-cv2.GaussianBlur(gr,(0,0),6))*1.1,-14,14)
g=np.clip(g+gr[...,None],0,255);al=al[...,None]
a[y0:y1,x0:x1]=o*(1-al)+g*al
cv2.imwrite('bagflag.png',np.clip(a,0,255).astype(np.uint8));c=a[1160:1720,30:640].astype(np.uint8);cv2.imwrite('fc.jpg',cv2.resize(c,None,fx=2,fy=2,interpolation=cv2.INTER_CUBIC))
