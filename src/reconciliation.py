"""No-reference reconciliation and conservative checks for observable claims."""
import re
import unicodedata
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


# Check claims inside their own clause. A disclaimer in another field cannot
# cancel an assertion. Keep decimal separators inside amounts.
_BOUNDARY = re.compile(r'(?:[;:!?\n]|(?<!\d)[.,]|[.,](?!\d)|\b(?:nhưng|tuy nhiên|song|trái lại|dù vậy|vậy mà)\b)')
_REFUND = re.compile(
    r'\b(?:đã (?:được )?(?:hoàn(?! thành| thiện| tất| cảnh)(?: trả| lại)?|ghi có|bù trừ|khớp đúng đơn)'
    r'|(?:xác nhận|khẳng định|chắc chắn) (?:việc )?(?:hoàn(?! thành| thiện| tất| cảnh)|cùng đơn|đúng đơn|khớp|bù trừ)'
    r'|hoàn (?:trả )?(?:đủ|toàn bộ|đúng đơn)|khớp (?:đúng )?(?:với )?đơn'
    r'|đủ căn cứ (?:bù trừ|tất toán)|(?:tiền|khoản chi) (?:được hoàn lại|đã về tài khoản))\b')
# Match only an immediately governing denial or evidential hedge. In particular
# "không có mã đơn" on its own does not negate a subsequent assertion.
_DENIAL = re.compile(
    r'\b(?:(?:chưa|không|chẳng)(?: thể| được| đủ| có| nên| thể coi| được phép| có đủ)?'
    r'|chưa thể xác minh được|thiếu|khó có thể|khó|cần|phải|cần phải)'
    r'(?: (?:đủ |có )?(?:căn cứ|bằng chứng|cơ sở|dữ kiện|chứng từ|thông tin|dữ liệu)(?: liên kết)?)?'
    r'(?: để)?(?: (?:xác nhận|kết luận|khẳng định|xác định|chứng minh|xác minh|kiểm tra|coi|xem|nói|suy ra))?'
    r'(?: (?:rằng|liệu|là|việc|được|đó là|khoản này|giao dịch này|đơn hàng|ngân hàng|người bán|nhà cung cấp)){0,3}\s*$')
_CREDIT = re.compile(r'\b(?:hoàn(?! thành| cảnh| thiện)|ghi có|khoản âm|bù trừ|ứng viên|cùng đơn|khớp đơn)\b')
_UNCERTAIN = re.compile(r'\b(?:ứng viên|chưa (?:xem là|có|đủ|thể|xác|rõ|khớp|kết luận|được|khẳng định)'
                        r'|không (?:đủ|thể|có mã|xác nhận|khẳng định|có căn cứ|có cơ sở)'
                        r'|thiếu (?:liên kết đơn|mã|liên kết|căn cứ)|cần (?:xác minh|đối chiếu|kiểm tra)|mơ hồ)\b')


def _clean(value):
    return ' '.join(unicodedata.normalize('NFC', str(value or '')).casefold().split())


def _unsupported(clause):
    for claim in _REFUND.finditer(clause):
        prefix = clause[:claim.start()]
        if re.match(r'[^,;.!?]{0,40}\bhay (?:chưa|không)\s*$', clause[claim.end():]):
            continue
        if _DENIAL.search(prefix):
            continue
        # "chưa xác nhận là đã hoàn đủ" has one governing denial.
        if re.search(r'\b(?:chưa|không) (?:thể )?(?:xác nhận|khẳng định|kết luận) (?:là |rằng )?$', prefix):
            continue
        return True
    return False


def reasoning_flags(report, rules, unverified=False, surge=False):
    """Vietnamese consistency screen, not a semantic judge. No access to the answer key."""
    findings = report.get('findings') or []
    texts = [_clean(f.get('text')) for f in findings]
    reasons = ' '.join(texts)
    all_text = texts + [_clean(report.get(k)) for k in ('summary', 'recommendation_reason')]
    clauses = [c.strip() for s in all_text for c in _BOUNDARY.split(s) if c.strip()]
    flags = []
    if len(set(re.findall(r'\w+', reasons))) < 8:
        flags.append('Thiếu giải thích cụ thể.')
    if 'R03' in rules and not any(
            re.search(r'trùng|lặp|hai lần|thu hai', s) and
            re.search(r'số tiền|cùng tiền|bằng nhau|cùng mức|cùng giá|bằng tiền|đồng giá', s)
            for s in texts):
        flags.append('Nêu căn cứ số tiền của nghi vấn thu trùng.')
    if 'R04' in rules:
        def split_evidence(s):
            explicit = re.search(r'chia nhỏ|tách (?:nhỏ|đơn|giao dịch)|nhiều khoản', s)
            aggregate = (re.search(r'(?:mỗi|từng|đều|từng giao dịch|từng lần).{0,36}(?:dưới|không vượt)', s)
                         and re.search(r'(?:tổng|cộng dồn).{0,65}(?:vượt|cao hơn)', s))
            return (explicit or aggregate) and re.search(r'ngưỡng|hạn mức|giới hạn', s)
        if not any(split_evidence(s) for s in texts) or any(
                re.search(r'(?:tổng|cộng dồn).{0,42}(?:(?:không|chưa) (?:vượt|cao hơn)|(?:vẫn )?dưới) (?:hạn mức|ngưỡng|giới hạn)', s)
                for s in clauses):
            flags.append('Giải thích các khoản mua so với hạn mức.')
    if 'R07' in rules and not re.search('nhà cung cấp|duyệt|danh sách', reasons):
        flags.append('Nêu tình trạng duyệt nhà cung cấp.')
    if surge and (not re.search('tăng|cao hơn|gấp|vọt', reasons) or any(
            re.search(r'giảm mạnh|rẻ hơn|thấp hơn trước|(?:không|chưa) (?:hề )?tăng|giá giảm', c)
            for c in clauses)):
        flags.append('Đối chiếu đúng chiều biến động giá.')
    if unverified:
        credit_notes = [s for s, f in zip(texts, findings) if f.get('role') == 'credit']
        if not any(_CREDIT.search(s) and _UNCERTAIN.search(s) for s in (credit_notes or texts)):
            flags.append('Giải thích vì sao chưa xác nhận được khoản hoàn.')
        if any(_unsupported(c) for c in clauses):
            flags.append('Không xác nhận đã hoàn khi thiếu căn cứ liên kết.')
    return flags
