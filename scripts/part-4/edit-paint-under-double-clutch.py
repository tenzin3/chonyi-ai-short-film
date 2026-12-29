import cv2,numpy as np
H,W=848,480
K=[52,53,57,64,74,86,100,120];u=lambda v:440+np.float32(v)/.875
Lf=u([164,165,175,173,184,189,189,191]);CX=np.float32([0,0,0,12,45,115,165,205])/.875;CY=u([164,165,175,173,180,175,172,173]);RT=u([179,180,195,206,208,191,186,184])
yy,xx=np.mgrid[0:H,0:W].astype(np.float32);TAN=np.float32([113,177,238]);TEAL=np.float32([147,151,119])
def edge(n):
    l,cx,cy,r=[np.interp(n,K,a) for a in(Lf,CX,CY,RT)];return np.interp(np.arange(W),[-1,max(cx,0),W],[l,cy,r])
def fix(im,n):                         # the court under the double clutch becomes the painted area at the rim
    e=edge(n)+7;f=im.astype(np.float32);b,g,r=f[...,0],f[...,1],f[...,2];d=yy-e[None]
    teal=((((b-r>9)&(g-r>9))|((b-r>-26)&(g-r>-3)&(f.mean(2)>62)&(f.mean(2)<185)&(d>2)))&(d>-3)).astype(np.uint8)
    cr=((f.min(2)>165)&(d>-6)).astype(np.uint8);big=cv2.dilate(cv2.morphologyEx(cr,cv2.MORPH_OPEN,cv2.getStructuringElement(2,(11,11))),np.ones((7,7),np.uint8))
    thin=cr&(1-big);thin=cv2.dilate(thin,np.ones((5,5),np.uint8))&(1-big)&((f.min(2)>118)|(teal>0)).astype(np.uint8)
    m=np.maximum(teal,thin)
    # edge pixels of the old key: half tan, half line
    hole=cv2.morphologyEx(m,cv2.MORPH_CLOSE,np.ones((3,3),np.uint8));m=np.maximum(m,hole&(d>-3).astype(np.uint8)&(1-big))
    lum=np.where(teal>0,(f.mean(2)/139.),1.);lum=np.where(thin>0,1.,lum);lum=cv2.GaussianBlur(np.clip(lum,.45,1.12).astype(np.float32),(0,0),.7)[...,None]
    tan=TAN*(1-(1-lum)*.72)
    a=cv2.GaussianBlur(m.astype(np.float32),(0,0),.8)[...,None]*np.clip(d+1,0,1)[...,None]
    o=f*(1-a)+tan*a
    w=np.clip(3.2-np.abs(d),0,1)[...,None]*cv2.GaussianBlur(m.astype(np.float32),(0,0),.8)[...,None];o=o*(1-w)+np.float32([215,233,243])*w
    return np.clip(o,0,255).astype(np.uint8)
if __name__=='__main__':
    import glob
    g=sorted(glob.glob('w2/*.png'));L=[cv2.resize(fix(cv2.imread(g[i]),i)[400:],(420,392)) for i in (57,58,60,62,64,68,72,120)]
    cv2.imwrite('pr.jpg',np.vstack([np.hstack(L[:4]),np.hstack(L[4:])]))
