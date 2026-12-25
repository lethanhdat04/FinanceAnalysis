"""Gọi LLM: giải thích hồ sơ giao dịch (có trích dẫn quy chế) và phân loại mặt hàng.

Nhà cung cấp: Claude (Anthropic API) là chính, Groq là dự phòng khi Claude hết credit / bị giới hạn / lỗi
(src/llm_router.py, mặc định claude-sonnet-5-5). Request vẫn viết theo dạng chat.completions; tên model Groq
bên dưới là model dự phòng.

Nguyên tắc:
- LLM chỉ diễn giải kết quả đã có trong hồ sơ; mức rủi ro và vi phạm do code quyết định và được gắn lại sau.
- Đầu ra là JSON theo schema (strict). Mã điều trích dẫn bị giới hạn bằng enum trong danh sách điều đã truy xuất.
- Câu trích dẫn phải xuất hiện nguyên văn trong điều đó, nếu không sẽ bị loại và ghi cảnh báo.
"""
import json
import os
import re
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
MODEL_EXPLAIN = os.getenv('GROQ_MODEL', 'openai/gpt-oss-120b')
MODEL_FAST = os.getenv('GROQ_MODEL_FAST', 'openai/gpt-oss-20b')

SYSTEM_EXPLAIN = """Bạn là trợ lý kiểm soát chi tiêu, hỗ trợ kế toán xem xét giao dịch thẻ mua sắm.
Bạn nhận một HỒ SƠ giao dịch (do hệ thống tính sẵn) và các ĐIỀU QUY CHẾ liên quan.

Yêu cầu:
1. Chỉ dùng thông tin trong hồ sơ và các điều quy chế được cung cấp. Không suy đoán thêm số liệu.
2. Không tự kiểm tra lại hay thay đổi kết luận: vi phạm rule, dấu hiệu bất thường và mức rủi ro đã được hệ thống xác định.
3. Giải thích ngắn gọn bằng tiếng Việt vì sao giao dịch được xếp mức rủi ro như vậy. Nếu không có vi phạm hay dấu hiệu nào, nói rõ là giao dịch bình thường.
4. Với mỗi lý do, ghi nguồn: "rule" (vi phạm rule, "ref" là mã rule có trong hồ sơ, ví dụ R04), "mo_hinh" (dấu hiệu bất thường
   hoặc cụm mua dồn), "phan_loai" (nhóm chi phí do mô hình gợi ý) hoặc "quy_che" (ý dựa trên quy chế). Chỉ nguồn "rule" mới có "ref";
   các nguồn khác để "ref" rỗng. Căn cứ quy chế đưa vào "citations", không đưa mã điều vào "ref".
5. Trích dẫn điều quy chế làm căn cứ: "quote" phải là MỘT câu chép NGUYÊN VĂN từ nội dung điều đó (không ghép nhiều khoản,
   không rút gọn, không thêm "...").
6. Nêu cụ thể những thông tin, chứng từ kế toán cần kiểm tra, và các bước xử lý tiếp theo theo quy chế.
7. Dấu hiệu bất thường không phải là kết luận vi phạm; diễn đạt thận trọng.
8. Khi nêu số liệu, giữ nguyên các con số đi cùng nhau trong CÙNG một thông báo hoặc trường dữ liệu; không ghép số tiền của
   trường này với tỷ lệ phần trăm của trường khác.
9. Không khẳng định những điều hồ sơ không có thông tin (ví dụ "không có phê duyệt", "không có hóa đơn");
   thay vào đó đưa chúng vào danh sách cần kiểm tra.
10. Mức rủi ro là "risk.final_level" (mức của cả hồ sơ). Hồ sơ cụm mua dồn gồm nhiều giao dịch: mỗi vi phạm ghi "txn_id" của
   giao dịch vi phạm. Nếu có "risk.calibrations", mức đã được hạ theo hiệu chỉnh do quản lý duyệt; nêu rõ điều này."""

SYSTEM_CLASSIFY = """Bạn phân loại mặt hàng mua bằng thẻ mua sắm của cơ quan nhà nước và trường đại học vào nhóm chi phí.
Mô tả mặt hàng thường bị cắt ngắn (khoảng 26 ký tự), có thể gồm nhiều món ngăn bởi "|".
Chọn nhóm theo mục đích sử dụng của món hàng. Nếu mô tả quá mơ hồ để xác định, chọn UNKNOWN."""


def chat(client, max_wait_s: float | None = None, retries: int = 8, **kw):
    """Gọi LLM theo dạng chat.completions. client là LLMRouter (Claude trước, Groq dự phòng) hoặc client Groq."""
    from src.llm_router import LLMRouter
    if isinstance(client, LLMRouter):
        return client.create(lambda c, **k: _groq_chat(c, max_wait_s, retries, **k), **kw)
    return _groq_chat(client, max_wait_s, retries, **kw)


def _groq_chat(client, max_wait_s: float | None = None, retries: int = 8, **kw):
    """Gọi Groq; khi bị giới hạn tốc độ (429) thì chờ theo retry-after rồi gọi lại.
    Lỗi "output_parse_failed" (model sinh lời gọi công cụ hỏng, thỉnh thoảng gặp với gpt-oss) được gọi lại tối đa 2 lần."""
    try:
        from groq import BadRequestError, RateLimitError
    except ImportError:                                   # client giả lập trong test
        BadRequestError = RateLimitError = ()
    parse_retries = 2
    # GROQ_MAX_WAIT_S: chờ lâu hơn khi chạy thí nghiệm dài (hạn mức token/ngày được hoàn lại dần)
    max_wait_s = max_wait_s if max_wait_s is not None else float(os.getenv('GROQ_MAX_WAIT_S', 120))
    for attempt in range(retries):
        try:
            return client.chat.completions.create(**kw)
        except RateLimitError as e:
            wait = float(e.response.headers.get('retry-after', 10))
            if wait > max_wait_s or attempt == retries - 1:
                raise RuntimeError(f'Hết hạn mức Groq (cần chờ {wait:.0f} giây): {e}') from e
            time.sleep(wait + 1)
        except BadRequestError as e:
            if 'output_parse_failed' not in str(e) or parse_retries == 0 or attempt == retries - 1:
                raise
            parse_retries -= 1
    raise RuntimeError(f'Groq không trả lời sau {retries} lần thử')     # không trả None cho nơi gọi


_CLIENTS: dict = {}


def get_client(provider: str | None = None):
    """Client dùng chung theo cấu hình: giữ trạng thái tạm ngừng Claude (sau lỗi hết hạn mức, hết credit) giữa các
    request, thay vì lần nào cũng thử lại Claude trước khi chuyển sang Groq."""
    from dotenv import load_dotenv
    load_dotenv(ROOT / '.env')
    provider = provider or os.getenv('LLM_PROVIDER', 'auto')
    key = (provider, bool(os.getenv('ANTHROPIC_API_KEY') or os.getenv('ANTHROPIC_AUTH_TOKEN') or os.getenv('ANTHROPIC_PROFILE')),
           bool(os.getenv('GROQ_API_KEY')))
    if key not in _CLIENTS:
        _CLIENTS[key] = _make_client(provider)
    return _CLIENTS[key]


def _make_client(provider: str | None = None):
    """provider: 'auto' (mặc định, LLM_PROVIDER trong .env): Claude trước, Groq khi Claude không dùng được;
    'claude': chỉ Claude; 'groq': chỉ Groq (dùng khi chạy lại thí nghiệm đã làm với Groq, để không lẫn model)."""
    from dotenv import load_dotenv

    from src.llm_router import CLAUDE_MODEL, CLAUDE_MODEL_FAST, LLMRouter

    load_dotenv(ROOT / '.env')
    provider = provider or os.getenv('LLM_PROVIDER', 'auto')
    if provider not in ('auto', 'claude', 'groq'):
        raise RuntimeError(f'LLM_PROVIDER không hợp lệ: {provider} (auto | claude | groq)')
    has_claude = any(os.getenv(k) for k in ('ANTHROPIC_API_KEY', 'ANTHROPIC_AUTH_TOKEN', 'ANTHROPIC_PROFILE'))
    has_groq = bool(os.getenv('GROQ_API_KEY'))
    groq = claude = None
    if provider in ('auto', 'groq') and has_groq:
        from groq import Groq
        groq = Groq(timeout=120, max_retries=1)
    if provider == 'groq':
        if groq is None:
            raise RuntimeError('Chưa có GROQ_API_KEY. Thêm vào file .env ở thư mục gốc: GROQ_API_KEY=gsk_...')
        return groq
    if has_claude:
        import anthropic
        # mỗi lần gọi tối đa 150 giây x 2 lần thử; cả chuỗi Claude rồi Groq vẫn dưới read_timeout 600 giây của proxy
        claude = anthropic.Anthropic(max_retries=1, timeout=150)
    if claude is None and groq is None:
        raise RuntimeError('Chưa có khóa API LLM. Thêm vào file .env ở thư mục gốc: ANTHROPIC_API_KEY=sk-ant-... '
                           '(và GROQ_API_KEY=gsk_... để dự phòng khi Claude hết credit)')
    if claude is None and provider == 'claude':
        raise RuntimeError('Chưa có ANTHROPIC_API_KEY trong file .env')
    return LLMRouter(claude=claude, groq=groq, claude_model=os.getenv('CLAUDE_MODEL', CLAUDE_MODEL),
                     claude_model_fast=os.getenv('CLAUDE_MODEL_FAST', CLAUDE_MODEL_FAST),
                     groq_fast_model=MODEL_FAST, groq_default_model=MODEL_EXPLAIN)


def explanation_schema(article_ids: list[str], rule_ids: list[str] = ()) -> dict:
    return {
        'type': 'object',
        'properties': {
            'summary': {'type': 'string'},
            'reasons': {'type': 'array', 'items': {
                'type': 'object',
                'properties': {'text': {'type': 'string'},
                               'source': {'type': 'string', 'enum': ['rule', 'mo_hinh', 'phan_loai', 'quy_che']},
                               'ref': {'type': 'string', 'enum': sorted(set(rule_ids)) + ['']}},
                'required': ['text', 'source', 'ref'], 'additionalProperties': False}},
            'citations': {'type': 'array', 'items': {
                'type': 'object',
                'properties': {'article_id': {'type': 'string', 'enum': article_ids},
                               'quote': {'type': 'string'}},
                'required': ['article_id', 'quote'], 'additionalProperties': False}},
            'items_to_verify': {'type': 'array', 'items': {'type': 'string'}},
            'next_steps': {'type': 'array', 'items': {'type': 'string'}},
        },
        'required': ['summary', 'reasons', 'citations', 'items_to_verify', 'next_steps'],
        'additionalProperties': False,
    }


def _norm(s: str) -> str:
    s = re.sub(r'^\s*\d+\.\s*', '', s.strip())          # bỏ số thứ tự khoản "2. "
    return re.sub(r'\s+', ' ', s).strip(' .;"“”').lower()


MIN_QUOTE_WORDS = 4
QUOTE_START = '.:;,!?)-'   # câu trích phải bắt đầu ở đầu điều khoản, đầu câu hoặc sau dấu ngắt


QUOTE_END = re.compile(r'[.;:!?](\s|$)')    # câu trích phải hết câu; dấu chấm trong "5.000" không tính


def quote_ok(quote: str, article_text: str) -> bool:
    """Câu trích hợp lệ: nguyên văn, ≥ 4 từ, bắt đầu ở ranh giới câu/vế và kết thúc ở cuối câu trong điều khoản. Chặn
    kiểu cắt ghép đảo nghĩa: lấy "được phép chi ..." từ "không được phép chi ...", hoặc bỏ mệnh đề ngoại lệ
    ", trừ khi ..." ở cuối câu."""
    q, t = _norm(quote), _norm(article_text)
    if len(q.split()) < MIN_QUOTE_WORDS:
        return False
    i = t.find(q)
    while i != -1:
        before, after = t[:i].rstrip(), t[i + len(q):].lstrip(' "“”')
        if (not before or before[-1] in QUOTE_START) and (not after or QUOTE_END.match(after)):
            return True
        i = t.find(q, i + 1)
    return False


RULE_ID = re.compile(r'\bR0\d\b')


def validate_explanation(result: dict, chunks, case: dict) -> list[str]:
    """Kiểm tra sau khi LLM trả lời; sửa tại chỗ (bỏ trích dẫn sai) và trả về danh sách cảnh báo."""
    warnings, by_id = [], {c.id: c for c in chunks}
    kept = []
    for cit in result.get('citations', []):
        c = by_id.get(cit['article_id'])
        if c is None:
            warnings.append(f"Trích dẫn điều {cit['article_id']} không nằm trong các điều đã truy xuất – đã loại.")
        elif not quote_ok(cit['quote'], c.text):
            warnings.append(f"Câu trích {cit['article_id']} không khớp nguyên văn một câu/vế của quy chế (hoặc quá ngắn) "
                            f"– đã loại: \"{cit['quote'][:200]}\"")
        else:
            kept.append(cit)
    result['citations'] = kept
    valid_rules = {h['rule_id'] for h in case['rule_hits']}
    for r in result.get('reasons', []):
        if r['source'] == 'rule' and r['ref'] and r['ref'] not in valid_rules:
            warnings.append(f"Lý do nhắc tới {r['ref']} nhưng hồ sơ không có vi phạm này.")
        elif r['source'] == 'rule' and not r['ref']:
            warnings.append(f"Lý do loại rule nhưng không nêu mã rule: \"{r['text'][:80]}\"")
    texts = ([result.get('summary', '')] + [r['text'] for r in result.get('reasons', [])]
             + list(result.get('items_to_verify', [])) + list(result.get('next_steps', [])))
    warnings += check_rule_mentions(texts, valid_rules)
    warnings += check_numbers(texts, case, [c.text for c in chunks])
    if not result.get('citations'):
        warnings.append('Không có trích dẫn quy chế hợp lệ.')
    return warnings


def budget_sentence(b: dict | None) -> str | None:
    """Câu tóm tắt ngân sách do code viết sẵn: cặp số tiền – tỷ lệ đã ghép đúng, LLM chỉ cần chép lại."""
    if not b:
        return None
    state = f"vượt ${-b['remaining']:,.2f}" if b['remaining'] < 0 else f"còn ${b['remaining']:,.2f}"
    return (f"Tổng chi CẢ THÁNG {b['month']} của nhóm {b['group_name']}: ${b['spent']:,.2f} trên ngân sách "
            f"${b['budget']:,.2f} ({b['ratio']:.0%}), {state}.")


def llm_view(case: dict) -> dict:
    """Bản hồ sơ đưa cho LLM: thay các con số ngân sách rời bằng câu tóm tắt viết sẵn."""
    view = dict(case)
    if case.get('budget'):
        view['budget'] = budget_sentence(case['budget'])
    return view


def number_sources(case: dict) -> list[str]:
    srcs = [h.get('message', '') for h in case.get('rule_hits', [])]
    anom = case.get('anomaly') or {}
    srcs += anom.get('reasons', []) + ([anom['burst_day']['description']] if anom.get('burst_day') else [])
    if case.get('budget'):
        srcs.append(budget_sentence(case['budget']))
    return srcs


AMOUNT = re.compile(r'\$\s?(\d[\d.,]*\d|\d)|(\d[\d.,]*\d|\d)\s?(?:USD|đô la)\b', re.I)
PCT = re.compile(r'(\d{1,4}(?:[.,]\d+)?)\s?%')


def _money(t: str) -> float | None:
    """'18,220.59' (kiểu Mỹ), '18.220,59' hay '5.000' (kiểu Việt) -> số; None nếu không phải số tiền (vd '12.03.2026')."""
    if ',' in t and '.' in t:
        t = t.replace('.', '').replace(',', '.') if t.rfind(',') > t.rfind('.') else t.replace(',', '')
    elif re.fullmatch(r'\d{1,3}([.,]\d{3})+', t):
        t = t.replace('.', '').replace(',', '')
    else:
        t = t.replace(',', '.')
    try:
        return round(float(t), 2)
    except ValueError:
        return None


def amounts_in(text: str) -> set[float]:
    return {v for a, b in AMOUNT.findall(text or '') if (v := _money(a or b)) is not None}


def pcts_in(text: str) -> set[float]:
    return {float(p.replace(',', '.')) for p in PCT.findall(text or '')}


# Chỉ số nằm ở trường tiền mới được coi là "số tiền có trong hồ sơ"; chỉ số ở trường tỷ lệ mới là "tỷ lệ có trong hồ sơ".
# Số đếm, điểm bất thường, mã... không được dùng để hợp thức hóa một số tiền hay tỷ lệ LLM viết ra.
MONEY_KEY = re.compile(r'amount|so_tien|tong_tien|spent|budget|remaining|total|median|muc_chi|don_gia|ngan_sach|threshold|limit|han_muc',
                       re.I)
RATIO_KEY = re.compile(r'ratio|ty_le|share|pct|percent|confidence|rate', re.I)
JSON_NUM = re.compile(r'"(\w+)"\s*:\s*(-?\d+(?:\.\d+)?)')


def _all_strings_and_numbers(x, strs: list, nums: set, ratios: set | None = None, key: str = ''):
    """Gom chuỗi, số tiền (nums) và tỷ lệ (ratios) theo TÊN trường chứa chúng."""
    if isinstance(x, dict):
        for k, v in x.items():
            _all_strings_and_numbers(v, strs, nums, ratios, str(k))
    elif isinstance(x, (list, tuple)):
        for v in x:
            _all_strings_and_numbers(v, strs, nums, ratios, key)
    elif isinstance(x, str):
        strs.append(x)
    elif isinstance(x, (int, float)) and not isinstance(x, bool):
        if MONEY_KEY.search(key):
            nums.add(round(float(x), 2))
        elif ratios is not None and RATIO_KEY.search(key):
            ratios.add(round(float(x), 4))


def json_numbers_in(text: str) -> tuple[set[float], set[float]]:
    """Số tiền và tỷ lệ trong kết quả công cụ dạng JSON ('"tong_tien": 8352.03'), theo tên trường."""
    money, ratios = set(), set()
    for k, v in JSON_NUM.findall(text or ''):
        if MONEY_KEY.search(k):
            money.add(round(float(v), 2))
        elif RATIO_KEY.search(k):
            ratios.add(round(float(v), 4))
    return money, ratios


def check_rule_mentions(texts: list[str], valid_rules: set) -> list[str]:
    bad = sorted({r for t in texts for r in RULE_ID.findall(t or '')} - set(valid_rules))
    return [f'Văn bản nhắc tới {", ".join(bad)} nhưng hồ sơ không có vi phạm này.'] if bad else []


def check_numbers(texts: list[str], case: dict, policy_texts=(), extra_texts=()) -> list[str]:
    """Mọi số tiền và tỷ lệ % trong văn bản LLM viết phải có trong hồ sơ (kể cả số trong dữ liệu JSON), quy chế, hoặc
    kết quả tra cứu (extra_texts, cho agent); so theo GIÁ TRỊ, không so chuỗi con ("$8,220.59" không khớp "$18,220.59").
    Số tiền làm tròn tới đô la được chấp nhận. Kèm kiểm tra ghép cặp số tiền – tỷ lệ (check_number_pairs)."""
    strs, nums, ratios = [], set(), set()
    _all_strings_and_numbers(llm_view(case), strs, nums, ratios)
    _all_strings_and_numbers(case, strs, nums, ratios)
    strs += list(policy_texts) + list(extra_texts)
    for s in extra_texts:
        m, r = json_numbers_in(s)
        nums |= m
        ratios |= r
    # AMOUNT không đọc dấu: khoản hoàn -315 được viết là $315 hoặc -$315
    known_amounts = {abs(x) for x in nums} | {a for s in strs for a in amounts_in(s)}
    # tỷ lệ lưu dạng 1.38 hay 138 đều chấp nhận được viết là 138%
    known_pcts = {p for s in strs for p in pcts_in(s)} | {round(r * 100, 2) for r in ratios} | {round(r, 2) for r in ratios}
    rounded = {round(a) for a in known_amounts}
    out = []
    for t in texts:
        for a in sorted(amounts_in(t)):
            if a not in known_amounts and not (a == round(a) and a in rounded):
                out.append(f'Số tiền ${a:,.2f} không có trong hồ sơ, quy chế hay kết quả tra cứu.')
        for p in sorted(pcts_in(t)):
            if p not in known_pcts and round(p) not in {round(k) for k in known_pcts}:
                out.append(f'Tỷ lệ {p:g}% không có trong hồ sơ, quy chế hay kết quả tra cứu.')
    out = list(dict.fromkeys(out))
    return out + [w for w in check_number_pairs(texts, case, policy_texts) if w not in out]
CLAUSE = re.compile(r';|\.\s|\n|\.$')     # dấu chấm trong số tiền ($18,220.59) không tách vế


def check_number_pairs(texts: list[str], case: dict, policy_texts: list[str] = ()) -> list[str]:
    """Trong mỗi vế câu có tỷ lệ %, mọi số tiền và tỷ lệ phải cùng xuất hiện trong MỘT nguồn của hồ sơ.
    Bắt lỗi ghép số, vd tổng chi cả tháng ghép với tỷ lệ lũy kế tại thời điểm giao dịch.
    Tỷ lệ có trong văn bản quy chế (ngưỡng 90%, 100%) là ngưỡng chung, không phải số liệu của hồ sơ nên được bỏ qua."""
    srcs = [(amounts_in(s), pcts_in(s)) for s in number_sources(case)]
    policy_pcts = {p for t in policy_texts for p in pcts_in(t)}
    out = []
    for t in texts:
        for clause in CLAUSE.split(t or ''):
            pcts, amounts = pcts_in(clause) - policy_pcts, amounts_in(clause)
            if not pcts or not amounts:
                continue
            if not any(amounts <= sa and pcts <= sp for sa, sp in srcs):     # so theo giá trị, cùng MỘT nguồn
                out.append(f'Số liệu có thể bị ghép sai: {", ".join(f"${a:,.2f}" for a in sorted(amounts))} đi với '
                           f'{", ".join(f"{p:g}%" for p in sorted(pcts))} không cùng xuất hiện trong một nguồn của hồ sơ.')
    return out


def json_reply(resp) -> dict | None:
    """Đối tượng JSON trong câu trả lời; None khi câu trả lời rỗng, bị cắt giữa chừng hoặc sai định dạng."""
    try:
        data = json.loads(resp.choices[0].message.content)
    except (json.JSONDecodeError, TypeError, IndexError):
        return None
    return data if isinstance(data, dict) else None


def chat_json(client, **kw):
    """Gọi mô hình với lược đồ JSON. Trả về (câu trả lời, dữ liệu); dữ liệu là None khi không đọc được."""
    try:
        resp = chat(client, **kw)
    except RuntimeError:
        raise
    except Exception as e:                               # Groq báo lỗi 400 khi mô hình sinh JSON hỏng
        if 'json_validate_failed' not in str(e):
            raise
        return None, None
    return resp, json_reply(resp)


SHORTER = 'Câu trả lời trước bị cắt hoặc sai định dạng. Viết ngắn hơn và trả về đủ các trường theo lược đồ.'
BAD_REPORT = 'Mô hình không trả về hồ sơ hợp lệ sau hai lần gọi. Hãy chạy lại hoặc chọn cách điều tra khác.'


def _case_prompt(case: dict, chunks) -> str:
    articles = '\n\n'.join(f'[{c.id}] {c.title}\n{c.text}' for c in chunks)
    return f'HỒ SƠ GIAO DỊCH (JSON):\n{json.dumps(llm_view(case), ensure_ascii=False, default=str)}\n\nĐIỀU QUY CHẾ:\n{articles}'


def explain_case(case: dict, chunks, client=None, model: str = MODEL_EXPLAIN, reasoning_effort: str = 'medium') -> dict:
    client = client or get_client()
    schema = explanation_schema([c.id for c in chunks], [h['rule_id'] for h in case.get('rule_hits', [])])
    messages = [{'role': 'system', 'content': SYSTEM_EXPLAIN}, {'role': 'user', 'content': _case_prompt(case, chunks)}]
    t0, last_err = time.time(), None
    spent = {'prompt_tokens': 0, 'completion_tokens': 0}       # tính cả những lượt trả về JSON hỏng
    for _ in range(3):                                   # thử lại nếu JSON hỏng / không khớp schema
        try:
            resp = chat(
                client, model=model, messages=messages, temperature=0.2, reasoning_effort=reasoning_effort,
                response_format={'type': 'json_schema', 'json_schema': {'name': 'case_explanation', 'strict': True, 'schema': schema}},
            )
            for k in spent:
                spent[k] += getattr(getattr(resp, 'usage', None), k, 0) or 0
            result = json.loads(resp.choices[0].message.content)
            break
        except (json.JSONDecodeError, TypeError) as e:
            last_err = e
        except Exception as e:                           # groq.BadRequestError: json_validate_failed
            if 'json_validate_failed' not in str(e):
                raise
            last_err = e
    else:
        raise RuntimeError(f'LLM không trả về JSON hợp lệ: {last_err}')
    raw = json.loads(json.dumps(result))                # giữ bản gốc trước khi kiểm chứng sửa
    warnings = validate_explanation(result, chunks, case)
    usage = getattr(resp, 'usage', None)
    return {
        'txn_id': case['txn_id'],
        'risk': case['risk'],                          # luôn lấy từ code, không từ LLM
        'explanation': result,
        'raw_explanation': raw,
        'warnings': warnings,
        'retrieved': [c.id for c in chunks],
        'model': getattr(resp, 'model', None) or model,      # model thực sự trả lời (Claude hoặc Groq dự phòng)
        'latency_s': round(time.time() - t0, 2),
        'usage': {**spent,
                  'api_time_s': getattr(usage, 'total_time', None)},     # thời gian xử lý của Groq, không gồm thời gian chờ
    }


def classify_items(items: list[dict], groups: dict[str, str], client=None, model: str = MODEL_FAST) -> list[dict]:
    """items: [{'id', 'item_desc', 'amount', 'agency'}] -> [{'id', 'group', 'llm_time_s'}]. Gửi theo lô."""
    client = client or get_client()
    codes = list(groups) + ['UNKNOWN']
    schema = {'type': 'object', 'properties': {'results': {'type': 'array', 'items': {
        'type': 'object', 'properties': {'id': {'type': 'string'}, 'group': {'type': 'string', 'enum': codes}},
        'required': ['id', 'group'], 'additionalProperties': False}}},
        'required': ['results'], 'additionalProperties': False}
    group_list = '\n'.join(f'- {k}: {v}' for k, v in groups.items())
    t0 = time.time()
    resp = chat(
        client, model=model, temperature=0, reasoning_effort='low',
        messages=[{'role': 'system', 'content': f'{SYSTEM_CLASSIFY}\n\nCác nhóm:\n{group_list}'},
                  {'role': 'user', 'content': json.dumps(items, ensure_ascii=False)}],
        response_format={'type': 'json_schema', 'json_schema': {'name': 'classification', 'strict': True, 'schema': schema}},
    )
    out = {r['id']: r['group'] for r in json.loads(resp.choices[0].message.content)['results']}
    dt = (time.time() - t0) / max(len(items), 1)
    usage = getattr(resp, 'usage', None)
    return [{'id': it['id'], 'group': out.get(it['id'], 'UNKNOWN'), 'llm_time_s': dt,
             'tokens': (getattr(usage, 'total_tokens', 0) or 0) / max(len(items), 1)} for it in items]
