# Yellow versions of look 1 (numbers 4 and 5), next to look 1
from looks import *
YEL=(243,178,36)
mt=mask([(TT_,'NotoSerifTibetan',176,540,318,0),('Chonyi','LondrinaSolid',124,540,526,0)])
mc=mask([('A film by Tenzin Tsundue','LondrinaSolid',70,540,300,0),(TN,'NotoSerifTibetan',66,540,404,0)])
def back(m,r,dx,dy,seed):
    k=cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(2*r*S+1,)*2);b=cv2.dilate(m,k)
    b=cv2.warpAffine(b,np.float32([[1,0,dx*S],[0,1,dy*S]]),(W*S,H*S));return wob(b,2,11,seed)
def yl(k):
    a,b=A,B
    if k==5:a=put(a,back(mt,10,4,5,81),MAR);b=put(b,back(mc,7,2,3,83),MAR)
    return [np.clip(i,0,255).astype(np.uint8) for i in(put(a,cut(mt),YEL),put(b,cut(mc),YEL))]
sh=Image.new('RGB',(3*540+4*24,1500),(250,247,240));d=ImageDraw.Draw(sh)
for i,k in enumerate((1,4,5)):
    t,c=look(1) if k==1 else yl(k);x=24+i*564
    if k>1:Image.fromarray(t).save(f'title-look-{k}.png');Image.fromarray(c).save(f'credit-look-{k}.png')
    d.text((x+270,42),str(k),font=ImageFont.truetype(F('Rubik'),56),fill=(30,30,30),anchor='mm')
    sh.paste(Image.fromarray(t).resize((540,954),Image.LANCZOS),(x,80));sh.paste(Image.fromarray(c).crop((0,130,1080,970)).resize((540,420),Image.LANCZOS),(x,1058))
sh.save('looks-yellow-side-by-side.png')
