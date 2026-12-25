"""Đọc và kiểm tra chứng từ (hóa đơn, biên nhận) cho quy tắc R01.

R01 cảnh báo khoản chi lớn có mô tả chung chung, và yêu cầu bổ sung chứng từ. Mô-đun này xử lý chứng từ được nộp:

1. Đọc ảnh (LLM có khả năng đọc ảnh, mặc định Claude): CHỈ chép lại thông tin có trên ảnh theo lược đồ JSON cố định
   (người bán, ngày, các dòng hàng, tạm tính, thuế, tổng tiền) và ghi nhận dấu hiệu chỉnh sửa nhìn thấy được.
   Mô hình không kết luận hóa đơn hợp lệ hay không.
2. Kiểm tra bằng code (giống nguyên tắc chung của hệ thống: code quyết định, AI diễn giải):
   - số học nội bộ: tổng các dòng hàng, tạm tính + thuế, số lượng x đơn giá phải khớp tổng tiền;
   - đối chiếu giao dịch: tổng tiền, ngày, tên người bán so với giao dịch thẻ;
   - dùng lại: cùng tệp ảnh hoặc cùng số hóa đơn đã nộp cho giao dịch khác;
   - mô tả mặt hàng: có ít nhất một dòng hàng mô tả cụ thể thì R01 (mô tả chung chung) được làm rõ.
   Kết luận: 'khop' (không có kiểm tra nào không đạt, và đủ mô tả, tổng tiền, ngày, người bán, đơn vị tiền), 'can_xem' (có kiểm tra không đạt), 'thieu_thong_tin' (không đủ để kiểm tra).

Chứng từ có số học không khớp hoặc có dấu hiệu chỉnh sửa là chứng từ CẦN XEM, không phải kết luận gian lận.
"""
import base64
import json
import re
import time
from datetime import date, datetime
from difflib import SequenceMatcher

SYSTEM_RECEIPT = """Bạn chép thông tin từ ảnh hóa đơn hoặc biên nhận để kế toán kiểm tra.
- Chỉ chép những gì đọc được trên ảnh, giữ nguyên chữ và số như trên ảnh (kể cả dấu phân cách hàng nghìn, đơn vị tiền).
- Không suy đoán, không tự tính: trường nào không có hoặc không đọc được thì để chuỗi rỗng.
- Mỗi dòng hàng là một mặt hàng có giá; không đưa dòng tổng, thuế, giảm giá, tiền khách đưa, tiền thối vào dòng hàng.
- "dau_hieu_chinh_sua": liệt kê dấu hiệu nhìn thấy được trên ảnh cho thấy chữ số có thể đã bị sửa (phông chữ, cỡ chữ,
  độ đậm, căn lề hoặc nền khác với phần còn lại, vết tẩy xóa, chữ đè). Không thấy thì để danh sách rỗng."""

RECEIPT_SCHEMA = {
    'type': 'object',
    'properties': {
        'nguoi_ban': {'type': 'string'}, 'dia_chi': {'type': 'string'}, 'ma_so_thue': {'type': 'string'},
        'so_hoa_don': {'type': 'string'}, 'ngay': {'type': 'string'}, 'don_vi_tien': {'type': 'string'},
        'dong_hang': {'type': 'array', 'items': {'type': 'object', 'properties': {
            'mo_ta': {'type': 'string'}, 'so_luong': {'type': 'string'}, 'don_gia': {'type': 'string'},
            'thanh_tien': {'type': 'string'}},
            'required': ['mo_ta', 'so_luong', 'don_gia', 'thanh_tien'], 'additionalProperties': False}},
        'tam_tinh': {'type': 'string'}, 'thue': {'type': 'string'}, 'giam_gia': {'type': 'string'},
        'tong_tien': {'type': 'string'},
        'dau_hieu_chinh_sua': {'type': 'array', 'items': {'type': 'string'}},
        'doc_duoc': {'type': 'string', 'enum': ['ro', 'mot_phan', 'khong']},
    },
    'required': ['nguoi_ban', 'dia_chi', 'ma_so_thue', 'so_hoa_don', 'ngay', 'don_vi_tien', 'dong_hang', 'tam_tinh',
                 'thue', 'giam_gia', 'tong_tien', 'dau_hieu_chinh_sua', 'doc_duoc'],
    'additionalProperties': False,
}

GENERIC = re.compile(r'^(GENERAL PURCHASE|ORDER SUMMARY ITEM|MISC|MISCELLANEOUS|ITEM|SERVICE|HÀNG HÓA|DỊCH VỤ)?$', re.I)
AMOUNT_TOL = 0.01          # sai lệch tương đối cho phép trong số học của chứng từ (làm tròn dòng hàng, đọc ảnh lệch)
TXN_AMOUNT_TOL = 0.011     # tổng tiền chứng từ so với giao dịch thẻ: phải bằng nhau, chỉ cho lệch 1 xu do làm tròn
DATE_TOL_DAYS = 3          # ngày trên chứng từ được lệch tối đa 3 ngày so với ngày giao dịch (ghi sổ, đổi múi giờ)
SELLER_MIN_SIM = 0.5


# ================================================================== đọc ảnh
MAX_SIDE = 2000            # mô hình tự thu ảnh về cạnh ~1568px, gửi lớn hơn chỉ tốn dung lượng
MAX_SEND_BYTES = 3_700_000  # API giới hạn 5 MB mỗi ảnh sau base64 (base64 dài thêm 1/3)
IMAGE_TYPES = {'JPEG': 'image/jpeg', 'PNG': 'image/png', 'WEBP': 'image/webp', 'GIF': 'image/gif'}


def fit_image(data: bytes, media_type: str) -> tuple[bytes, str]:
    """Chuẩn hóa ảnh trước khi gửi: lấy định dạng thật của tệp (đuôi tệp có thể sai), xoay theo EXIF, nền trong suốt thành
    trắng, thu về cạnh dài MAX_SIDE và dưới giới hạn dung lượng của API. Ảnh đã vừa thì giữ nguyên."""
    from io import BytesIO

    from PIL import Image, ImageOps

    im = Image.open(BytesIO(data))
    real = IMAGE_TYPES.get(im.format or '')
    upright = im.getexif().get(0x0112, 1) in (0, 1)
    if real and upright and not getattr(im, 'is_animated', False) and max(im.size) <= MAX_SIDE \
            and len(data) <= MAX_SEND_BYTES and im.mode in ('RGB', 'L'):   # ảnh có kênh trong suốt: dựng nền trắng
        return data, real
    im = ImageOps.exif_transpose(im)
    im.thumbnail((MAX_SIDE, MAX_SIDE))
    if im.mode in ('RGBA', 'LA', 'P', 'PA'):
        rgba = im.convert('RGBA')
        im = Image.new('RGB', rgba.size, 'white')
        im.paste(rgba, mask=rgba.split()[-1])
    else:
        im = im.convert('RGB')
    for quality in (90, 80, 70, 60, 50):
        buf = BytesIO()
        im.save(buf, 'JPEG', quality=quality)
        if buf.tell() <= MAX_SEND_BYTES:
            break
    return buf.getvalue(), 'image/jpeg'


def image_part(data: bytes, media_type: str = 'image/jpeg') -> dict:
    return {'type': 'image_url', 'image_url': {'url': f'data:{media_type};base64,{base64.b64encode(data).decode()}'}}


def extract_receipt(image: bytes, media_type: str = 'image/jpeg', client=None, model: str | None = None) -> dict:
    """Ảnh -> các trường đã chép (chuỗi nguyên văn). Cần LLM đọc được ảnh (Claude)."""
    from src.llm import chat, get_client
    from src.llm_router import CLAUDE_MODEL

    client = client or get_client('claude')
    image, media_type = fit_image(image, media_type)
    t0 = time.time()
    resp = chat(client, model=model or CLAUDE_MODEL, temperature=0,
                messages=[{'role': 'system', 'content': SYSTEM_RECEIPT},
                          {'role': 'user', 'content': [{'type': 'text', 'text': 'Chép thông tin từ chứng từ trong ảnh.'},
                                                       image_part(image, media_type)]}],
                response_format={'type': 'json_schema', 'json_schema': {'name': 'receipt', 'strict': True,
                                                                         'schema': RECEIPT_SCHEMA}})
    fields = json.loads(resp.choices[0].message.content)
    u = getattr(resp, 'usage', None)
    return {'fields': fields, 'model': getattr(resp, 'model', None), 'latency_s': round(time.time() - t0, 2),
            'usage': {'prompt_tokens': getattr(u, 'prompt_tokens', None),
                      'completion_tokens': getattr(u, 'completion_tokens', None)}}


# ================================================================== đọc số, ngày
NUMBER = re.compile(r'\d[\d.,]*')


def parse_amount(s) -> float | None:
    """Số tiền trong một trường đã chép: '1.234.567 đ' -> 1234567; '1,234.56' -> 1234.56; 'RM 12.30' -> 12.3;
    '12,30' -> 12.3; 'GST @6%: $0.46' -> 0.46 (lấy số cuối, ưu tiên số có dấu phân cách); '12.30-', '(5.00)' -> âm;
    '15.000,-' -> 15000."""
    if s is None:
        return None
    t = str(s)
    toks = list(NUMBER.finditer(t))
    if not toks:
        return None
    with_sep = [m for m in toks if re.search(r'\d[.,]\d', m.group())]
    m = (with_sep or toks)[-1]
    raw = m.group()
    tok = raw.rstrip('.,')
    before, after = t[:m.start()], t[m.end():].strip()
    neg = bool(re.search(r'-\s*[^\d\s-]{0,3}\s*$', before)) \
        or (after.startswith('-') and not raw.endswith(',')) \
        or (bool(re.search(r'\(\s*[^\d()]{0,3}\s*$', before)) and after.startswith(')'))
    if ',' in tok and '.' in tok:
        dec = '.' if tok.rfind('.') > tok.rfind(',') else ','
        tok = tok.replace(',' if dec == '.' else '.', '').replace(dec, '.')
    elif ',' in tok or '.' in tok:
        sep = ',' if ',' in tok else '.'
        parts = tok.split(sep)
        # dấu phân cách hàng nghìn: mọi nhóm sau dấu đủ 3 chữ số (1.234.567, 12,000); '0.434' là số thập phân
        if len(parts) > 2 or (len(parts) == 2 and len(parts[1]) == 3 and parts[0] not in ('', '0')):
            tok = ''.join(parts)
        else:
            tok = parts[0] + '.' + parts[1]
    try:
        v = float(tok)
    except ValueError:
        return None
    return -v if neg else v


DATE_PATTERNS = [(r'(\d{4})[-/.](\d{1,2})[-/.](\d{1,2})', 'ymd'), (r'(\d{1,2})[-/.](\d{1,2})[-/.](\d{4})', 'dmy'),
                 (r'(\d{1,2})[-/.](\d{1,2})[-/.](\d{2})\b', 'dmy2')]
MONTHS = {m: i for i, m in enumerate(['JAN', 'FEB', 'MAR', 'APR', 'MAY', 'JUN', 'JUL', 'AUG', 'SEP', 'OCT', 'NOV', 'DEC'], 1)}


def date_candidates(s) -> list[date]:
    """Các cách hiểu hợp lệ của một ngày: '03/04/2026' có thể là 3/4 (kiểu Việt Nam) hoặc 4/3 (kiểu Mỹ)."""
    if not s:
        return []
    s = str(s).upper()
    m = re.search(r'(\d{1,2})\s*[-/ ]?\s*(' + '|'.join(MONTHS) + r')[A-Z]*\s*[-/ ,]?\s*(\d{2,4})', s)
    if m:
        y = int(m.group(3))
        try:
            return [date(y + 2000 if y < 100 else y, MONTHS[m.group(2)], int(m.group(1)))]
        except ValueError:
            return []
    m = re.search(r'(' + '|'.join(MONTHS) + r')[A-Z]*\s*(\d{1,2})[,\s]+(\d{2,4})', s)   # 'MAY 08, 17'
    if m:
        y = int(m.group(3))
        try:
            return [date(y + 2000 if y < 100 else y, MONTHS[m.group(1)], int(m.group(2)))]
        except ValueError:
            return []
    for pat, kind in DATE_PATTERNS:
        m = re.search(pat, s)
        if not m:
            continue
        a, b, c = (int(x) for x in m.groups())
        if kind == 'ymd':
            orders = [(a, b, c)]
        else:
            y = c + 2000 if kind == 'dmy2' else c
            orders = [(y, b, a), (y, a, b)]                       # ngày trước tháng, rồi kiểu Mỹ tháng trước ngày
        out = []
        for yy, mm, dd in orders:
            try:
                d = date(yy, mm, dd)
            except ValueError:
                continue
            if d not in out:
                out.append(d)
        return out
    return []


def parse_date(s, near: date | None = None) -> date | None:
    """Ngày trên chứng từ (Việt Nam/Âu, ISO, Mỹ, '25 MAR 2018'). Khi ngày và tháng đều <= 12, mặc định ngày trước tháng;
    nếu có ngày giao dịch `near` thì chọn cách hiểu gần ngày đó nhất."""
    cands = date_candidates(s)
    if not cands:
        return None
    if near is None:
        return cands[0]
    return min(cands, key=lambda d: abs((d - near).days))


def _close(a: float, b: float, tol: float = AMOUNT_TOL) -> bool:
    return abs(a - b) <= max(0.011, tol * max(abs(a), abs(b)))


def _check(code: str, name: str, status: str, detail: str) -> dict:
    return {'ma': code, 'ten': name, 'trang_thai': status, 'chi_tiet': detail}


# ================================================================== kiểm tra bằng code
def arithmetic_checks(f: dict) -> list[dict]:
    """Số học nội bộ của chứng từ (không cần giao dịch)."""
    out = []
    total = parse_amount(f.get('tong_tien'))
    sub = parse_amount(f.get('tam_tinh'))
    tax = parse_amount(f.get('thue')) or 0.0
    disc = abs(parse_amount(f.get('giam_gia')) or 0.0)
    lines = [parse_amount(x.get('thanh_tien')) for x in f.get('dong_hang', [])]
    lines = [x for x in lines if x is not None]
    if total is None:
        return [_check('so_hoc', 'Số học của chứng từ', 'khong_xac_dinh', 'Không đọc được tổng tiền')]
    if lines:
        s = round(sum(lines), 2)
        targets = [t for t in (sub, total, total - tax + disc, total + disc) if t is not None]
        ok = any(_close(s, t) for t in targets)
        out.append(_check('tong_dong_hang', 'Tổng các dòng hàng khớp tạm tính hoặc tổng tiền',
                          'dat' if ok else 'khong_dat',
                          f'Tổng {len(lines)} dòng hàng = {s:,.2f}; tạm tính = {sub if sub is not None else "không có"}; '
                          f'tổng tiền = {total:,.2f}'))
    if sub is not None:                                         # cả khi thuế = 0: tổng tiền phải bằng tạm tính
        # giá đã gồm thuế (phổ biến ở bán lẻ, vd "giá đã gồm VAT"): thuế chỉ in ra để tham khảo, tổng = tạm tính − giảm giá
        ok = _close(sub + tax - disc, total) or _close(sub - disc, total)
        out.append(_check('tam_tinh_thue', 'Tạm tính + thuế − giảm giá = tổng tiền (hoặc giá đã gồm thuế)',
                          'dat' if ok else 'khong_dat',
                          f'{sub:,.2f} + {tax:,.2f} − {disc:,.2f} = {sub + tax - disc:,.2f}; tổng tiền = {total:,.2f}'))
    rate = tax / (total - tax) if tax and total > tax else 0.0      # thuế suất suy ra từ chứng từ
    bad = []
    for x in f.get('dong_hang', []):
        q, p, a = parse_amount(x.get('so_luong')), parse_amount(x.get('don_gia')), parse_amount(x.get('thanh_tien'))
        if not (q and p and a and q < 1000):                       # thành tiền 0: món nằm trong suất/combo
            continue
        if not (_close(q * p, a, 0.02) or (rate and _close(q * p * (1 + rate), a, 0.02))):   # đơn giá chưa gồm thuế
            bad.append(f"{x.get('mo_ta', '')[:30]}: {q:g} x {p:,.2f} ≠ {a:,.2f}")
    if bad:
        out.append(_check('don_gia', 'Số lượng × đơn giá = thành tiền', 'khong_dat', '; '.join(bad[:3])))
    return out or [_check('so_hoc', 'Số học của chứng từ', 'khong_xac_dinh', 'Không có dòng hàng hay tạm tính để đối chiếu')]


def _norm_name(s: str) -> str:
    s = re.sub(r'[^A-Z0-9 ]', ' ', str(s).upper())
    s = re.sub(r'\b(INC|LLC|LTD|CORP|CO|COMPANY|SDN|BHD|THE)\b', ' ', s)
    return ' '.join(s.split())


def seller_similarity(a: str, b: str) -> float:
    """Độ giống tên người bán. Tên hiệu thường đứng đầu, nên từ đầu tiên của tên ngắn hơn phải có trong tên kia
    (HOME DEPOT khác OFFICE DEPOT), trừ khi hai tên gần như trùng khi bỏ dấu cách (WAL MART và WALMART)."""
    ta = [t for t in _norm_name(a).split() if not t.isdigit()]
    tb = [t for t in _norm_name(b).split() if not t.isdigit()]
    if not ta or not tb:
        return 0.0
    ca, cb = ''.join(ta), ''.join(tb)
    seq = SequenceMatcher(None, ca, cb).ratio()
    if not (ca.startswith(tb[0]) or cb.startswith(ta[0])) and seq < 0.85:      # tên hiệu khác nhau
        return round(min(seq, 0.4), 3)
    return max(len(set(ta) & set(tb)) / min(len(ta), len(tb)), seq)


def transaction_checks(f: dict, txn: dict) -> list[dict]:
    """Đối chiếu chứng từ với giao dịch thẻ: txn có 'amount', 'tx_date' (date|str), 'merchant'."""
    out = []
    currency = str(f.get('don_vi_tien') or '').strip().upper()
    target = str(txn.get('currency', 'USD') or '').strip().upper()  # PCard
    currency = {'US$': 'USD', '$US': 'USD'}.get(currency, currency)
    # Ký hiệu $ đơn lẻ cũng có thể là CAD hoặc AUD.
    state = ('khong_xac_dinh' if not currency or currency == '$' or not target else
             'dat' if currency == target else 'khong_dat')
    out.append(_check('tien_te', 'Đơn vị tiền khớp giao dịch', state,
                      f"Chứng từ {currency or '?'} và giao dịch {target or '?'}"))
    total = parse_amount(f.get('tong_tien'))
    if total is None:
        out.append(_check('so_tien', 'Tổng tiền khớp giao dịch', 'khong_xac_dinh', 'Không đọc được tổng tiền'))
    else:
        ok = abs(total - float(txn['amount'])) <= TXN_AMOUNT_TOL
        out.append(_check('so_tien', 'Tổng tiền khớp giao dịch', 'dat' if ok else 'khong_dat',
                          f'Chứng từ {total:,.2f}; giao dịch {float(txn["amount"]):,.2f}'))
    tx = txn['tx_date'] if isinstance(txn['tx_date'], date) else datetime.fromisoformat(str(txn['tx_date'])[:10]).date()
    d = parse_date(f.get('ngay'), near=tx)
    if d is None:
        out.append(_check('ngay', 'Ngày chứng từ gần ngày giao dịch', 'khong_xac_dinh', 'Không đọc được ngày'))
    else:
        gap = abs((d - tx).days)
        out.append(_check('ngay', 'Ngày chứng từ gần ngày giao dịch', 'dat' if gap <= DATE_TOL_DAYS else 'khong_dat',
                          f'Chứng từ {d:%d/%m/%Y}; giao dịch {tx:%d/%m/%Y}; lệch {gap} ngày'))
    if not str(f.get('nguoi_ban') or '').strip():
        out.append(_check('nguoi_ban', 'Người bán khớp nhà cung cấp', 'khong_xac_dinh', 'Không đọc được tên người bán'))
        return out
    sim = seller_similarity(f.get('nguoi_ban', ''), txn.get('merchant', ''))
    out.append(_check('nguoi_ban', 'Người bán khớp nhà cung cấp', 'dat' if sim >= SELLER_MIN_SIM else 'khong_dat',
                      f'"{f.get("nguoi_ban", "")}" so với "{txn.get("merchant", "")}" (độ giống {sim:.2f})'))
    return out


def invoice_number(f: dict) -> str:
    """Số hóa đơn đã chuẩn hóa để so sánh: 'INV-00 123' và 'inv00123' là một. Quá ngắn thì coi như không có."""
    key = re.sub(r'[^A-Z0-9]', '', str(f.get('so_hoa_don') or '').upper())
    return key if len(key) >= 3 and any(c.isdigit() for c in key) else ''


def reuse_check(f: dict, sha256: str, txn_id: str, earlier: list[dict]) -> dict:
    """Chứng từ đã nộp cho giao dịch khác hay chưa: cùng tệp ảnh, hoặc cùng số hóa đơn của cùng người bán.
    earlier: các chứng từ đã nộp trước đó, mỗi phần tử có 'txn_id', 'sha256', 'fields'."""
    name, number, seen = 'Chứng từ chưa dùng cho giao dịch khác', invoice_number(f), {}
    for old in earlier:
        if old.get('txn_id') in (None, txn_id):              # nộp lại cho đúng giao dịch này là bình thường
            continue
        g = old.get('fields') or {}
        if sha256 and old.get('sha256') == sha256:
            seen[old['txn_id']] = 'cùng tệp ảnh'
        elif number and invoice_number(g) == number \
                and seller_similarity(f.get('nguoi_ban', ''), g.get('nguoi_ban', '')) >= SELLER_MIN_SIM:
            seen.setdefault(old['txn_id'], f'cùng số hóa đơn {f["so_hoa_don"]}')
    if seen:
        return _check('dung_lai', name, 'khong_dat', 'Đã nộp cho giao dịch '
                      + '; '.join(f'{t} ({why})' for t, why in sorted(seen.items())[:3]))
    return _check('dung_lai', name, 'dat', 'Không trùng tệp ảnh' + (' hay số hóa đơn' if number else '; chứng từ không có số hóa đơn để so'))


def item_check(f: dict) -> dict:
    lines = [x for x in f.get('dong_hang', []) if str(x.get('mo_ta') or '').strip()]
    if not lines:
        return _check('mo_ta', 'Có mô tả mặt hàng cụ thể (làm rõ R01)', 'khong_xac_dinh', 'Không đọc được dòng hàng nào')
    specific = [x['mo_ta'] for x in lines if not GENERIC.match(x['mo_ta'].strip())]
    return _check('mo_ta', 'Có mô tả mặt hàng cụ thể (làm rõ R01)', 'dat' if specific else 'khong_dat',
                  f'{len(specific)} dòng hàng có mô tả cụ thể' + (f', ví dụ: {specific[0][:50]}' if specific else ''))


def assess(fields: dict, txn: dict | None = None, extra: list[dict] = ()) -> dict:
    """Kết luận kiểm tra chứng từ (code quyết định). txn = None khi chỉ kiểm tra bản thân chứng từ.
    'can_xem' khi có kiểm tra không đạt; 'khop' chỉ khi mô tả mặt hàng cụ thể và (nếu có giao dịch) tổng tiền, ngày, người bán và đơn vị tiền đọc được và
    khớp giao dịch; còn lại là 'thieu_thong_tin' (vd không đọc được tổng tiền hoặc dòng hàng).
    extra: kiểm tra bổ sung cần dữ liệu ngoài chứng từ (vd reuse_check)."""
    checks = arithmetic_checks(fields) + [item_check(fields)]
    if txn is not None:
        checks += transaction_checks(fields, txn)
    checks += list(extra)
    status = {c['ma']: c['trang_thai'] for c in checks}
    if fields.get('doc_duoc') == 'khong':
        verdict = 'thieu_thong_tin'
    elif 'khong_dat' in status.values() or fields.get('dau_hieu_chinh_sua'):   # dấu hiệu sửa nhìn thấy trên ảnh
        verdict = 'can_xem'
    elif status.get('mo_ta') == 'dat' and (txn is None or all(
            status.get(k) == 'dat' for k in ('so_tien', 'ngay', 'nguoi_ban', 'tien_te'))):
        verdict = 'khop'
    else:
        verdict = 'thieu_thong_tin'
    return {'ket_luan': verdict, 'kiem_tra': checks, 'dau_hieu_chinh_sua': list(fields.get('dau_hieu_chinh_sua', []))}


