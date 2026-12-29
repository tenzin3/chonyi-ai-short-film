# Three looks for the title and the credit (stills only)
import subprocess as sp,numpy as np,cv2
from PIL import Image,ImageDraw,ImageFont
W,H=1080,1908;S=2;rng=np.random.default_rng(4)
TT_='ཆོས་ཉིད';TN='བསྟན་འཛིན་བརྩོན་འགྲུས';F=lambda n:f'fonts/{n}.ttf'
def fr(n):
    r=sp.run(['ffmpeg','-v','error','-ss',str(n/24),'-i','f1080c.mp4','-frames:v','1','-f','rawvideo','-pix_fmt','rgb24','-'],capture_output=True).stdout
    return np.frombuffer(r,np.uint8).reshape(H,W,3).astype(np.float32)
def noise(sx,sy,seed):
    g=np.random.default_rng(seed).normal(size=(H*S,W*S)).astype(np.float32);g=cv2.GaussianBlur(g,(0,0),sigmaX=sx,sigmaY=sy);return g/g.std()
def mask(items):
    im=Image.new('L',(W*S,H*S),0);d=ImageDraw.Draw(im)
    for t,f,sz,x,y,st in items:
        ft=ImageFont.truetype(F(f),sz*S);kw=dict(language='bo') if '\u0f00'<=t[0]<='\u0fff' else {}
        b=d.textbbox((0,0),t,font=ft,**kw);d.text((x*S-(b[0]+b[2])/2,y*S-(b[1]+b[3])/2),t,font=ft,fill=255,stroke_width=int(st*S),stroke_fill=255,**kw)
    return np.asarray(im).astype(np.float32)/255
def wob(m,amp,s,seed):
    yy,xx=np.mgrid[0:H*S,0:W*S].astype(np.float32);return cv2.remap(m,xx+amp*noise(s,s,seed),yy+amp*noise(s,s,seed+1),cv2.INTER_LINEAR)
def cut(m,seed=1):return wob(m,1.5,9,seed)
def ink(m,seed=20):
    m=wob(m,1.3,9,seed);a=np.clip((cv2.GaussianBlur(m,(0,0),1.6)+.05*noise(2,2,seed+3)-.5)*5+.5,0,1)
    # dry brush: fine slanted bristle marks only in a few places
    M=cv2.getRotationMatrix2D((W*S/2,H*S/2),32,1.3);st=cv2.warpAffine(noise(30,1.1,seed+5),M,(W*S,H*S),borderMode=cv2.BORDER_REFLECT)
    where=np.clip(noise(38,38,seed+7)-.55,0,1.3);dry=np.clip((st*.8-1.35+where*1.5)*1.6,0,1)*np.clip(where*3,0,1);return a*(1-.7*dry)
def paper(poly,seed):
    im=Image.new('L',(W*S,H*S),0);ImageDraw.Draw(im).polygon([(x*S,y*S) for x,y in poly],fill=255);return wob(np.asarray(im).astype(np.float32)/255,2.5,12,seed)
G=noise(1.2,1.2,50)*3+noise(30,30,51)*2.5
def put(bg,m,col,grain=1):
    c=np.array(col,np.float32)+grain*G[...,None];c=cv2.resize(np.clip(c,0,255),(W,H),interpolation=cv2.INTER_AREA);a=cv2.resize(m,(W,H),interpolation=cv2.INTER_AREA)[...,None];return bg*(1-a)+c*a
MAR,ORG,INK,CRM,DRK=(132,42,44),(226,92,28),(24,22,24),(244,229,200),(30,52,58)
A,B=fr(24),fr(2855)
def look(k):
    if k==1:
        t=put(A,cut(mask([(TT_,'NotoSerifTibetan',176,540,318,0),('Chonyi','LondrinaSolid',124,540,520,0)])),MAR)
        c=put(B,paper([(196,254),(886,240),(894,470),(188,478)],60),CRM);c=put(c,cut(mask([('A film by Tenzin Tsundue','LondrinaSolid',66,540,308,0),(TN,'NotoSerifTibetan',60,540,404,0)])),MAR)
    if k==2:
        t=put(A,mask([(TT_,'NotoSerifTibetan',182,540,312,2),('Chonyi','BowlbyOne',98,540,518,0)]),ORG)
        c=put(B,paper([(176,250),(900,250),(900,474),(176,474)],70),DRK);c=put(c,mask([('A film by Tenzin Tsundue','BowlbyOne',43,540,308,0),(TN,'NotoSerifTibetan',60,540,404,0)]),(240,112,44))
    if k==3:
        t=put(A,ink(mask([(TT_,'Jomolhari',250,540,318,3),('Chonyi','Knewave',112,540,528,0)])),INK,.6)
        c=put(B,wob(mask([('A film by Tenzin Tsundue','Knewave',56,540,302,0),(TN,'Jomolhari',86,540,402,1)]),1.2,6,33),INK,.6)
    return [np.clip(i,0,255).astype(np.uint8) for i in(t,c)]
if __name__=='__main__':
    sh=Image.new('RGB',(3*540+4*24,954+24*3+70+420),(250,247,240));d=ImageDraw.Draw(sh)
    for k in(1,2,3):
        t,c=look(k);Image.fromarray(t).save(f'title-look-{k}.png');Image.fromarray(c).save(f'credit-look-{k}.png')
        x=24+(k-1)*564;d.text((x+270,42),str(k),font=ImageFont.truetype(F('Rubik'),56),fill=(30,30,30),anchor='mm')
        sh.paste(Image.fromarray(t).resize((540,954),Image.LANCZOS),(x,80));sh.paste(Image.fromarray(c).crop((0,130,1080,970)).resize((540,420),Image.LANCZOS),(x,80+954+24))
    sh.save('looks-side-by-side.png')
