"""Rules for 2025 ordinary 4-subject case; not an official result service."""
from decimal import Decimal, ROUND_HALF_UP
D = lambda x: Decimal(str(x))

def round2(x):
    return D(x).quantize(D('0.01'), rounding=ROUND_HALF_UP)

def graduation(annual, exams, bonus, priority, eligible=True, valid=True):
    """Annual means, actual exam values, separate bonus/priority.
    Exemptions and special cases must be handled separately.
    """
    if (len(annual) != 3 or len(exams) != 4 or
        any(x is None for x in [*annual,*exams,bonus,priority,eligible,valid])):
        return None, 'ChuaDuDuLieu'
    if not all(D(0) <= D(x) <= D(10) for x in [*annual,*exams]):
        raise ValueError('Out of range score')
    if D(bonus) < 0 or D(priority) < 0:
        raise ValueError('Negative adjustment')
    b10,b11,b12 = map(round2,annual)
    b = round2((b10+2*b11+3*b12)/6)
    scores = list(map(D,exams))
    final = round2((sum(scores)/4+D(bonus)/4+b)/2+D(priority))
    if not eligible or not valid: return final, 'KhongDuDieuKien'
    fail_low, fail_total = min(scores)<=1, final<5
    status = ('CaHai' if fail_low and fail_total else
              'DiemLiet' if fail_low else 'Duoi5' if fail_total else 'DatDieuKienDiem')
    return final, status

def ability(values):
    """HK1 grades only; retain missing and normalize available weights."""
    pairs=[(D(x),D(w)) for x,w in zip(values,[.2,.3,.5]) if x is not None]
    if not pairs: return None
    if any(not 0<=x<=10 for x,w in pairs): raise ValueError('Invalid grade')
    return round2(sum(x*w for x,w in pairs)/sum(w for x,w in pairs))

def recommend(current, mock, levels, eligible, threshold=3.5):
    """One-subject review only; if both low, return manual review.
    All candidates still need educator/student and administrative confirmation.
    """
    if len(current)!=2 or len(set(current))!=2 or any(s not in eligible for s in current):
        return 'LoiMon',None
    if any(mock.get(s) is None for s in current):return 'ThieuDiem',None
    low=[s for s in current if D(mock[s])<D(threshold)]
    if not low:return 'KhongCanhBao',None
    if len(low)>1:return 'RaSoatHaiMon',None
    c=low[0]
    if levels.get(c) is None:return 'ThieuNangLuc',None
    cand=[m for m in eligible if m not in current and m not in {'Toán','Ngữ văn'}
          and levels.get(m) is not None and D(levels[m])>D(levels[c])]
    if not cand:return 'OnTapVaRaSoat',None
    best=sorted(cand,key=lambda m:(-D(levels[m]),m))[0]
    return 'XemXet',(c,best)

if __name__=='__main__':
    cases=[([6.5,6.8,7],[4.5,6,5,3.5],0,0,'5.80','DatDieuKienDiem'),
           ([6.5,6.8,7],[4.5,6,5,1],0,0,'5.49','DiemLiet'),
           ([5,5,5],[3,4,4,3],0,0,'4.25','Duoi5'),
           ([6,6,6],[4,4,4,4],0,0,'5.00','DatDieuKienDiem'),
           ([5.6,5.6,5.6],[3,4,4,4],1,.25,'5.05','DatDieuKienDiem'),
           ([5,5,5],[1,3,3,3],0,0,'3.75','CaHai'),
           ([None,6,6],[5,5,5,5],0,0,None,'ChuaDuDuLieu')]
    for i,(a,e,k,u,w,s) in enumerate(cases,1):
        val,stat=graduation(a,e,k,u)
        assert (val,stat)==(D(w) if w else None,s),(i,val,stat)
        print(f'T{i}: {val}, {stat}, PASS')
    assert ability([7,7.2,7.5])==D('7.31')
    assert ability([None,7,8])==D('7.63')
    assert ability([None,None,None]) is None
    el={'Vật lí','Hóa học','Sinh học','Tin học'}
    lev={'Vật lí':7.31,'Hóa học':4.58,'Sinh học':6.55,'Tin học':8.26}
    cur=['Vật lí','Hóa học']
    tests=[(cur,{'Vật lí':6.5,'Hóa học':3.2},lev,el,('XemXet',('Hóa học','Tin học'))),
           (cur,{'Vật lí':6.5,'Hóa học':3.5},lev,el,('KhongCanhBao',None)),
           (cur,{'Vật lí':2,'Hóa học':3},lev,el,('RaSoatHaiMon',None)),
           (cur,{'Vật lí':6.5,'Hóa học':None},lev,el,('ThieuDiem',None)),
           (cur,{'Vật lí':6.5,'Hóa học':3.2},lev,{'Vật lí','Hóa học'},('OnTapVaRaSoat',None)),
           (['Vật lí','Vật lí'],{'Vật lí':6.5},lev,el,('LoiMon',None))]
    for i,(c,m,l,e,expected) in enumerate(tests,1):
        got=recommend(c,m,l,e); assert got==expected,(got,expected)
        print(f'M{i}: {got}, PASS')
