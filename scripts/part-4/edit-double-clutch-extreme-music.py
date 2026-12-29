# Free, home-made music for the double clutch test. 120 BPM, 1 beat = 12 frames.
import numpy as np
from scipy.signal import butter,sosfilt,fftconvolve
SR=48000;rng=np.random.default_rng(11);F=SR//24
def flt(x,k,f,o=2):return sosfilt(butter(o,np.array(f)/(SR/2),k,output='sos'),x)
T=lambda d:np.arange(int(d*SR))/SR
def kick(g=1,f0=48,d=.45):
    t=T(d);ph=2*np.pi*np.cumsum(f0+150*np.exp(-t/.022))/SR;return g*np.tanh(2.2*np.sin(ph)*np.exp(-t/(d*.33)))+g*.35*flt(rng.normal(size=len(t)),'high',2500)*np.exp(-t/.004)
def taiko(g=1,f0=72,d=.8):
    t=T(d);ph=2*np.pi*np.cumsum(f0*(1+.9*np.exp(-t/.03)))/SR
    y=np.sin(ph)*np.exp(-t/.2)+.45*np.sin(1.59*ph)*np.exp(-t/.1)+.25*np.sin(2.3*ph)*np.exp(-t/.06)
    return g*np.tanh(1.8*(y+.5*flt(rng.normal(size=len(t)),'band',[180,2200])*np.exp(-t/.025)))
def snare(g=1,d=.22):
    t=T(d);return g*(.9*flt(rng.normal(size=len(t)),'band',[900,9000])*np.exp(-t/.055)+.6*np.sin(2*np.pi*190*t)*np.exp(-t/.05))
def hat(g=1,d=.05):t=T(d);return g*flt(rng.normal(size=len(t)),'high',7000)*np.exp(-t/.012)
def saw(f,t,n=7,det=.006):
    return sum(2*((f*(1+det*(k-(n-1)/2)/(n/2))*t+rng.random())%1)-1 for k in range(n))/n
def braam(f=36.7,d=2.4,g=1):
    t=T(d);y=saw(f,t)+.8*saw(2*f,t)+.5*saw(3*f,t)+.35*saw(4*f*1.002,t);a=np.minimum(1,t/.03)*np.exp(-t/(d*.42))
    lo=flt(y,'low',260);hi=flt(y,'low',1500);return g*np.tanh(1.6*(lo+hi*np.exp(-t/.5)))*a
def sub(f,d,g=1):t=T(d);return g*np.tanh(1.7*np.sin(2*np.pi*f*t+.6*np.exp(-t/.03)*8))*np.minimum(1,t/.004)*np.minimum(1,(d-t)/.05)*np.exp(-t/(d*1.4))
def stab(ns,d=.5,g=1):
    t=T(d);y=sum(saw(n,t,5,.008) for n in ns)/len(ns);return g*flt(y,'low',2600)*np.minimum(1,t/.006)*np.exp(-t/(d*.4))
def bowl(f=294,d=4,g=1):
    t=T(d);return g*sum(a*np.sin(2*np.pi*f*m*t*(1+.0004*k))*np.exp(-t/(d*q)) for k,(m,a,q) in enumerate([(1,1,.5),(1.003,.7,.5),(2.71,.45,.25),(5.2,.2,.12)]))*np.minimum(1,t/.006)*.5
def crash(d=2.5,g=1):t=T(d);return g*flt(rng.normal(size=len(t)),'high',3500)*np.exp(-t/.7)
def make(n,cuts1,slow,cuts2,sil,drop):
    N=(n+30)*F;D=np.zeros(N);W=np.zeros(N)           # dry, and sent to the big room
    def put(y,fr,wet=.25):
        i=int(fr*F);y=y[:N-i];D[i:i+len(y)]+=y;W[i:i+len(y)]+=y*wet
    # lead-in: low horn-like drone, ticking
    t=T(cuts1[0]/24);put(.33*flt(saw(36.7,t)+saw(73.4,t),'low',330)*(t/t[-1])**1.5,0,.4)
    for q in range(0,cuts1[0],12):put(kick(.55),q);put(hat(.25),q+6)
    put(.28*flt(rng.normal(size=len(t)),'band',[600,6000])*(t/t[-1])**3,0,.3)
    # round one
    put(braam(36.7,2.2,.75),cuts1[0],.4);put(crash(1.6,.22),cuts1[0],.3)
    for k,q in enumerate(cuts1):
        put(taiko(.8,[72,84,72,96,72,108,120,130,140,150][min(k,9)]),q,.35);put(kick(.7),q) if k%2==0 else put(snare(.55),q,.3)
    for q in range(cuts1[0],slow,3):put(hat(.2 if q%6 else .3),q)
    for q,f in zip(range(cuts1[0],slow,12),(36.7,36.7,43.65,49)):put(sub(f,.46,.55),q,0)
    # the world stops
    put(taiko(1.1,46,2.2),slow,1.2);put(sub(33,1.6,.6),slow,.5);put(bowl(294,4.2,.22),slow+5,.8)
    for q in (slow+30,slow+54):put(taiko(.42,42,.5),q,.2);put(taiko(.28,38,.5),q+6,.2)
    t=T((cuts2[0]-slow-44)/24);x=t/t[-1]             # riser
    ph=2*np.pi*np.cumsum(110*2**(2.2*x**1.6))/SR
    put((.20*sum(np.sin(ph*m)/m for m in (1,1.5,2,3))*x**2+.30*flt(rng.normal(size=len(t)),'high',1500)*x**3.2)*np.minimum(1,(1-x)/.012),slow+44,.35)
    put(crash(1.2,.5)[::-1]*np.linspace(0,1,int(1.2*SR))**2,cuts2[0]-28.8,.2)
    # round two: a hit on every cut, climbing until it breaks off
    put(braam(36.7,2.4,.85),cuts2[0],.35);put(crash(1.4,.3),cuts2[0])
    for k,q in enumerate(cuts2):
        x=(q-cuts2[0])/(sil-cuts2[0]);put(taiko(.85-.25*x,70*2**(1.3*x),.5),q,.2);put(snare(.35+.3*x,.12),q,.15)
        if k%2==0:put(kick(.75),q,.05)
    t=T((sil-cuts2[0])/24);x=t/t[-1];ph=2*np.pi*np.cumsum(73.4*2**(3*x**1.4))/SR
    put((.22*(saw(1,ph/(2*np.pi),1)+saw(1.5,ph/(2*np.pi),1))*(.3+.7*x)+.25*flt(rng.normal(size=len(t)),'high',2500)*x**2)*np.minimum(1,(1-x)/.004),cuts2[0],.12)
    # silence, one bell, then the drop
    put(bowl(587,1.3,.07),sil+4,.5)
    put(kick(1.3,38,1.3),drop,.5);put(taiko(1.2,52,2),drop,.9);put(braam(36.7,3.2,1.25),drop,.5);put(crash(3,.55),drop,.4);put(sub(36.7,1.4,.9),drop,0)
    for b,(q,f,ch) in enumerate([(0,36.7,(294,349,440)),(12,36.7,None),(18,36.7,(349,440,523)),(24,43.65,(349,440,523)),(36,49,(392,494,587)),(42,49,None),(48,36.7,(440,587,698)),(60,36.7,None)]):
        if drop+q>=n:break
        if b:put(kick(.95),drop+q);put(sub(f,.42,.7),drop+q,0)
        if ch:put(stab(ch,.7,.34),drop+q,.5)
    for q in range(12,n-drop,24):put(snare(.8),drop+q,.4);put(taiko(.5,90),drop+q,.3)
    for q in range(3,n-drop,3):put(hat(.16),drop+q)
    t=T(1.9);out=[]
    for c in range(2):
        ir=rng.normal(size=len(t))*np.exp(-t/.42);ir=flt(ir,'low',4200);ir[:int(.012*SR)]*=.2;ir/=np.sqrt((ir**2).sum())
        w=fftconvolve(W,ir)[:N]*.55
        gate=np.ones(N);i0=int(sil*F);i1=int(drop*F);gate[i0:i1]=np.maximum(np.exp(-np.arange(i1-i0)/SR/.05),.10)   # the room is cut off too
        out.append(D+w*gate)
    y=np.stack(out,1);y=np.tanh(y*.36);y=y[:n*F]
    f=int(.7*SR);y[-f:]*=np.linspace(1,0,f)[:,None]**1.3;return y.astype(np.float32)
