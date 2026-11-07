"""Question-anchored comparison windows and price-effect intervals."""
import calendar
import datetime as dt
import re
from src.time_resolver import question_periods,normalize_time_text
from src.question_normalizer import normalize_question


def analysis_periods(question,as_of,solar_calendar=None):
    normalized=normalize_question(question)
    q=normalize_time_text(normalized)
    q=re.sub(r'tu\s+(?:ngay\s+)?0?1/0?1\s+(?:cua\s+)?nam nay','tu dau nam',q)
    price=bool(re.search(r'doi gia|tang gia|len gia|gia.*tang|tang.*gia|gia.*len',q))
    date=re.search(r'\b(\d{1,2})/(\d{1,2})/(20\d\d)\b',q)
    length=re.search(r'\b(\d+)\s+ngay\b',q)
    if price and date and length and re.search(r'so|truoc|hon|kem|thay doi|nhieu|it',q):
        anchor=dt.date(int(date[3]),int(date[2]),int(date[1]))
        n=int(length[1])
        if 1<=n<=366:
            return [{'ok':True,'start':anchor.isoformat(),'end':(anchor+dt.timedelta(days=n-1)).isoformat(),
                     'rule':'N ngày kể từ ngày đổi giá, gồm ngày D'},
                    {'ok':True,'start':(anchor-dt.timedelta(days=n)).isoformat(),'end':(anchor-dt.timedelta(days=1)).isoformat(),
                     'rule':'N ngày ngay trước ngày D'}]
    periods=question_periods(q,as_of,solar_calendar)
    valid=[p for p in periods if p.get('ok')]
    if re.search(r'luon cao hon|xu huong|tang lien tuc|tang lien tiep',q):
        spans=[p for p in valid if p['start'][:7]!=p['end'][:7]]
        if len(spans)==1:
            return spans
        return periods
    previous=bool(re.search(r'(?:so (?:voi )?|cung ky |thang )(?:thang )?(?:lien )?truoc',q))
    if valid and previous and re.search(r'thang',q) and re.search(r'tang|giam|thay doi|hon|kem|chenh',q):
        main=valid[0]
        start=dt.date.fromisoformat(main['start'])
        end=dt.date.fromisoformat(main['end'])
        prior_end=start.replace(day=1)-dt.timedelta(days=1)
        prior_start=prior_end.replace(day=1)
        if re.search(r'thang nay|dau thang',q):
            prior_end=prior_end.replace(day=min(end.day,prior_end.day))
        if len(valid)<2 or re.search(r'thang (?:lien )?truoc',q):
            valid=[main,{'ok':True,'start':prior_start.isoformat(),'end':prior_end.isoformat(),
                         'rule':'Tháng liền trước kỳ chính; tháng này so cùng số ngày'}]
            return valid
    return periods
