from pathlib import Path
import json
P=json.loads(Path(__file__).with_name('pack.json').read_text())
K=P['pack'];ID=P['id'];V=P['vehicles'];MAT='Lack_'+ID
old=K.startswith(('L60','O35','O45','L35','L50','L66','Benz'))
van=K.startswith(('T1','O309'))
flat=K.startswith(('NG','SK'))
early=K.startswith('Benz')
code=''.join(c for c in K if c.isdigit())[-4:] or '1896'
# UV rectangles in units of 4 master pixels
AT={'street':(12,10,1000,250),'door':(12,272,1000,250),
    'front':(10,535,250,275),'rear':(272,535,250,275),
    'wheel':(532,535,174,174),'tread':(716,535,48,174),'head':(774,535,98,98),
    'roof':(12,823,1000,190),'sign':(535,722,298,52),'plate':(780,647,136,34)}
AT={n:AT[n] for n in ['wheel','tread','plate','head']}
AT.update(screen=(10,10,450,206),cab=(470,10,242,206),bay=(723,10,290,206),
    grille=(10,229,315,287),panel=(336,230,395,286),shutter=(743,230,267,286),
    timber=(10,532,502,85),canvas=(10,628,502,182),belt=(10,826,662,86),
    door=(10,924,662,88),badge=(884,533,126,105),vents=(535,723,465,48),
    planks=(685,826,326,186))
for i,m in enumerate(['tire','iron','chrome','ivory','ruby','rubber','red','amber','mirror','white','black','steel']):
    AT[m]=(537+i*39,785,28,24)
# Successive gradient stops derive from the chosen enamel colour.
colours=['b12528','96541c','256779','365886','23735d','863639','e0a631','efead4','45484a','649b9c','31553b','944525','52779a','6c6743','c6512d','7e7c72','423449','76272f','158a8a','a0b2b7','bf8a42','1c3551']
AT['blue']=(935,655,53,40)
colours+=['6a8f63','ad7145','efc05a','441c25','4876a9','f67a2b','c9d1b9','87ad98','505583','d8af8e']
def tone(c,t):
    return ''.join('%02x'%min(255,max(0,round(int(c[i:i+2],16)*t))) for i in (0,2,4))
def palette(c):return ' '.join(tone(c,t) for t in [.64,1.08,1.21,1.02,.86,.56])
