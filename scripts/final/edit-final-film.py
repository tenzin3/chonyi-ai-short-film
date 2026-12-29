# Full film: title (look 5), credit (look 4) and subtitles on the clean 1080p film. To change a name, edit the four words here.
import subprocess as sp,re
from looks import *
from looks_y import back,YEL
TITLE_BO,TITLE_EN='ཆོས་ཉིད','Chonyi'
CREDIT_EN,CREDIT_BO='A film by Tenzin Tsundue','བསྟན་འཛིན་བརྩོན་འགྲུས'
def rs(m):return cv2.resize(m,(W,H),interpolation=cv2.INTER_AREA)[...,None]
def col(c):return cv2.resize(np.clip(np.array(c,np.float32)+G[...,None],0,255),(W,H),interpolation=cv2.INTER_AREA)
def save(top,bot,name):
    t=rs(top);b=rs(bot) if bot is not None else t*0
    a=t+b*(1-t);c=(col(YEL)*t+col(MAR)*b*(1-t))/np.maximum(a,1e-4);Image.fromarray(np.dstack([np.clip(c,0,255),a*255]).round().astype(np.uint8),'RGBA').save(name)
mt=mask([(TITLE_BO,'NotoSerifTibetan',176,540,318,0),(TITLE_EN,'LondrinaSolid',124,540,526,0)])
mc=mask([(CREDIT_EN,'LondrinaSolid',70,540,272,0),(CREDIT_BO,'NotoSerifTibetan',66,540,374,0)])
save(cut(mt),back(mt,10,4,5,81),'L-title.png');save(cut(mc),None,'L-credit.png')
src=open('subs.py').read();L=eval(re.search(r'^L=(\[.*?\)\])',src,re.S|re.M).group(1))
items=[(f's{i}.png',a,b,3,3,1530-70) for i,(a,b,_) in enumerate(L)]+[('L-title.png',0,66,5,8,0),('L-credit.png',2817,2867,6,0,0)]
inp=[];fc=[];prev='0:v'
for i,(p,a,b,fi,fo,y) in enumerate(items):
    inp+=['-loop','1','-framerate','24','-t','120','-i',p]
    f=f"[{i+1}:v]scale=out_color_matrix=bt709:out_range=tv,format=yuva444p,fade=in:s={a}:n={fi}:alpha=1"+(f",fade=out:s={b-fo}:n={fo}:alpha=1" if fo else '')
    fc.append(f+f"[t{i}]");fc.append(f"[{prev}][t{i}]overlay=0:{y}:eof_action=pass:enable='between(n,{a},{b-1})'[v{i}]");prev=f'v{i}'
sp.run(['ffmpeg','-v','error','-y','-i','f1080c.mp4']+inp+['-filter_complex',';'.join(fc),'-map',f'[{prev}]','-frames:v','2867','-c:v','libx264','-preset','medium','-crf','15','-pix_fmt','yuv420p','-color_primaries','bt709','-color_trc','bt709','-colorspace','bt709','-color_range','tv','fv.mp4'],check=True)
sp.run('ffmpeg -v error -y -i fv.mp4 -i f1080c.mp4 -map 0:v -map 1:a -c copy -movflags +faststart ff.mp4',shell=True,check=True)
