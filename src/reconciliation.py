"""No-reference reconciliation and conservative checks for observable claims."""
import re
from decimal import Decimal
from itertools import combinations
from statistics import median
from datetime import datetime
from src.evidence_agent import reference


def key(item):
    hit = reference(item)
    return hit if hit and any(x.isdigit() for x in hit[1]) else None


def normalized(item):
    return ' '.join(str(item or '').casefold().split())


def reconcile(case, rows, origins):
    """Sources doi_ung and cung_cua_hang_30_ngay already constrain merchant and holder."""
    tr = case['transaction']
    anchor = case['txn_id']
    ref = key(tr['item_desc'])
    amount = Decimal(str(tr['amount']))
    date = datetime.strptime(tr['date'],'%d/%m/%Y').date()
    item = normalized(tr['item_desc'])
    specific = item not in ('', 'general purchase','purchase','miscellaneous','other','nan','none')
    rules = {h['rule_id'] for h in case['rule_hits']}
    related, credits, parts, history = {}, {}, {}, []
    total = Decimal(0)
    for tid,row in rows.items():
        if tid == anchor:
            continue
        source = origins[tid]
        value = Decimal(str(row['amount']))
        other = key(row['item'])
        exact = bool(ref and ref == other)
        same = specific and normalized(row['item']) == item
        gap = (datetime.strptime(row['date'],'%d/%m/%Y').date()-date).days
        if value < 0 and 'doi_ung' in source and amount > 0 and 0 <= gap <= 60:
            if exact:
                credits[tid] = {**row,'basis':'same_reference'}
                total -= value
            elif ref and other:
                if -value == amount:
                    credits[tid] = {**row,'basis':'conflicting_reference'}
            elif -value == amount or same or 'lien_quan_rule' in source:
                credits[tid] = {**row,'basis':'candidate_only'}
            elif 0 < -value < amount and gap <= 30:
                parts[tid] = -value
        elif source & {'lien_quan_rule','case','cung_ngay'}:
            related[tid] = {**row,'basis':'link'}
        elif 'cung_mat_hang' in source and same and value > 0:
            related[tid] = {**row,'basis':'history'}
            history.append(value)
        elif 'cung_cua_hang_30_ngay' in source and value > 0 and (
                exact or ('R04' in rules and same and abs(gap)<=14)):
            related[tid] = {**row,'basis':'same_reference' if exact else 'candidate_only'}
    # At most 25 credits returned by the read-only tool. A tie never identifies an order.
    pool = dict(parts)
    for t,r in credits.items():
        if r['basis']=='candidate_only' and -Decimal(str(r['amount'])) < amount:
            pool[t] = -Decimal(str(r['amount']))
    pairs = [(a,b) for a,b in combinations(pool,2) if pool[a]+pool[b]==amount]
    for pair in pairs:
        for uid in pair:
            credits[uid] = {**rows[uid],'basis':'candidate_pair'}
    signals = dict(pair_count=len(pairs), ambiguous=len(pairs)>1,
                   same_reference_credit_amount=float(total), has_reference=bool(ref))
    if len(history)>=2:
        signals['prior_median_amount'] = float(median(history))
        signals['price_doubled'] = amount >= 2*median(history)
    return related,credits,signals


def reasoning_flags(report, rules, unverified=False, surge=False):
    """Screen prose, not citations or Python-supplied IDs. Not a semantic or human judge."""
    fs = report.get('findings',[])
    reasons = ' '.join(f.get('text','') for f in fs).casefold()
    text = (report.get('summary','')+' '+reasons).casefold()
    flags = []
    def has(expr):
        return bool(re.search(expr,reasons))
    if len(set(re.findall(r'\w+',reasons))) < 8:
        flags.append('Thiếu giải thích cụ thể.')
    if 'R03' in rules and not (has('trùng|lặp|hai lần|thu hai') and has('số tiền|cùng tiền|bằng nhau|cùng mức|cùng giá|bằng tiền|đồng giá')):
        flags.append('Nêu căn cứ số tiền của nghi vấn thu trùng.')
    if 'R04' in rules and not (has('chia|tách|nhiều khoản') and has('ngưỡng|hạn mức|vượt')):
        flags.append('Giải thích các khoản mua so với hạn mức.')
    if 'R07' in rules and not has('nhà cung cấp|duyệt|danh sách'):
        flags.append('Nêu tình trạng duyệt nhà cung cấp.')
    if surge and (not has('tăng|cao hơn|gấp|vọt') or has('giảm mạnh|rẻ hơn|thấp hơn trước')):
        flags.append('Đối chiếu đúng chiều biến động giá.')
    if unverified:
        if not has('hoàn|ghi có|khoản âm') or not has('chưa|không đủ|không thể|ứng viên|không có mã|cần xác minh'):
            flags.append('Giải thích vì sao chưa xác nhận được khoản hoàn.')
        if re.search(r'(?<!chưa )(?<!không )(?:đã hoàn đủ|đã hoàn toàn bộ|chắc chắn cùng đơn|xác nhận đã hoàn|đã khớp đúng đơn)',text):
            flags.append('Không xác nhận đã hoàn khi thiếu căn cứ liên kết.')
    return flags
