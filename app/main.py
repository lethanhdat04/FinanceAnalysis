"""API của ứng dụng hỗ trợ kiểm tra giao dịch. Chạy: .venv/Scripts/python -m uvicorn app.main:app --reload"""
from contextlib import asynccontextmanager
from typing import Literal
import re
from pathlib import Path

from fastapi import Depends, FastAPI, HTTPException, Query
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field
from sqlalchemy import case as case_expr
from sqlalchemy import func, or_, select
from sqlalchemy.orm import Session

from app.db import Base, engine, get_session
from app.models import AuditLog, Case, Decision, Explanation, ReviewRequest, RuleHit, Transaction
from app.services import services
from app.document_checks import checklist, verify_document
from app.workflow import ACTIONS, CONCLUSIONS, SIGNAL_VERDICTS, STATUSES, WorkflowError, allowed_actions, apply_action
from src.labels import GROUPS
from src.rules import RULE_NAMES

LEVEL_ORDER = {'Cảnh báo cao': 0, 'Cần review': 1, 'Bình thường': 2}   # Bình thường: đã hạ mức do hiệu chỉnh
RECEIPT_DIR = Path(__file__).resolve().parents[1] / 'data' / 'receipts'   # ảnh chứng từ đã nộp (không đưa vào git)
ROLES = {'ke_toan': 'Kế toán', 'quan_ly': 'Quản lý'}


@asynccontextmanager
async def lifespan(app: FastAPI):
    if not getattr(app.state, 'skip_db_init', False):      # test dùng SQLite riêng, không chạm cơ sở dữ liệu thật
        Base.metadata.create_all(engine)
    if not getattr(app.state, 'skip_services', False):
        services.load_in_background()
    yield


app = FastAPI(title='Hỗ trợ kiểm tra giao dịch', lifespan=lifespan)
app.add_middleware(CORSMiddleware, allow_origins=['http://localhost:5173', 'http://127.0.0.1:5173'],
                   allow_methods=['*'], allow_headers=['*'])


def need_services():
    if services.error:
        raise HTTPException(500, f'Lỗi nạp mô hình: {services.error}')
    if not services.ready:
        raise HTTPException(503, 'Hệ thống đang nạp dữ liệu và mô hình, vui lòng thử lại sau ít giây')
    return services


def get_case(s: Session, case_id: str) -> Case:
    case = s.get(Case, case_id)
    if case is None:
        raise HTTPException(404, f'Không tìm thấy hồ sơ {case_id}')
    return case


def case_txn_ids(s: Session, case_id: str) -> list[str]:
    return list(s.execute(select(Transaction.txn_id).where(Transaction.case_id == case_id)
                          .order_by(Transaction.tx_date, Transaction.txn_id)).scalars())


def case_row(c: Case) -> dict:
    return {'id': c.id, 'kind': c.kind, 'cardholder_id': c.cardholder_id, 'agency': c.agency,
            'tx_date': c.tx_date.isoformat(), 'month': c.month, 'n_txn': c.n_txn, 'total_amount': c.total_amount,
            'level': c.level, 'rules': [r for r in c.rules.split(',') if r], 'has_anomaly': c.has_anomaly,
            'title': c.title, 'status': c.status, 'assignee': c.assignee,
            'updated_at': c.updated_at.isoformat() if c.updated_at else None}


# ---------------------------------------------------------------- thông tin chung
@app.get('/api/health')
def health():
    return {'ok': True, 'services_ready': services.ready, 'error': services.error}


@app.get('/api/meta')
def meta(s: Session = Depends(get_session)):
    months = [m for (m,) in s.execute(select(Case.month).distinct().order_by(Case.month.desc()))]
    return {'statuses': STATUSES, 'roles': ROLES, 'rules': RULE_NAMES, 'groups': GROUPS, 'months': months,
            'conclusions': CONCLUSIONS, 'signal_verdicts': SIGNAL_VERDICTS,
            'actions': {k: {'label': a.label, 'role': a.role} for k, a in ACTIONS.items()}}


@app.get('/api/stats')
def stats(month: str | None = None, s: Session = Depends(get_session)):
    q = select(Case.level, Case.status, Case.kind, func.count()).group_by(Case.level, Case.status, Case.kind)
    tq = select(func.count(), func.sum(Transaction.amount))
    if month:
        q, tq = q.where(Case.month == month), tq.where(Transaction.month == month)
    rows = s.execute(q).all()
    n_tx, total = s.execute(tq).one()
    by_month = s.execute(select(Case.month, Case.level, func.count()).group_by(Case.month, Case.level)
                         .order_by(Case.month)).all()
    return {
        'transactions': n_tx, 'amount': total or 0,
        'cases': sum(r[3] for r in rows),
        'by_level': {lv: sum(r[3] for r in rows if r[0] == lv) for lv in LEVEL_ORDER},
        'by_status': {st: sum(r[3] for r in rows if r[1] == st) for st in STATUSES},
        'by_kind': {k: sum(r[3] for r in rows if r[2] == k) for k in ('giao_dich', 'cum_mua_don')},
        'by_month': [{'month': m, 'level': lv, 'n': n} for m, lv, n in by_month],
    }


# ---------------------------------------------------------------- hồ sơ
@app.get('/api/cases')
def list_cases(level: str | None = None, status: str | None = None, kind: str | None = None,
               month: str | None = None, rule: str | None = None, q: str | None = None,
               page: int = Query(1, ge=1), size: int = Query(25, ge=1, le=200), s: Session = Depends(get_session)):
    stmt = select(Case)
    for col, val in [(Case.level, level), (Case.status, status), (Case.kind, kind), (Case.month, month)]:
        if val:
            stmt = stmt.where(col == val)
    if rule:
        stmt = stmt.where(Case.rules.contains(rule))
    if q:
        like = f'%{q}%'
        stmt = stmt.where(or_(Case.title.ilike(like), Case.cardholder_id.ilike(like), Case.agency.ilike(like),
                              Case.id.ilike(like),
                              # mã giao dịch nằm trong cụm mua dồn không có trong mã hồ sơ
                              Case.id.in_(select(Transaction.case_id).where(Transaction.txn_id.ilike(like)))))
    total = s.execute(select(func.count()).select_from(stmt.subquery())).scalar()
    level_rank = case_expr((Case.level == 'Cảnh báo cao', 0), (Case.level == 'Cần review', 1), else_=2)  # không sắp theo chữ
    rows = s.execute(stmt.order_by(level_rank, Case.tx_date.desc(), Case.total_amount.desc())
                     .offset((page - 1) * size).limit(size)).scalars().all()
    return {'total': total, 'page': page, 'size': size, 'items': [case_row(c) for c in rows]}


@app.get('/api/cases/{case_id:path}/detail')
def case_detail(case_id: str, role: str = 'ke_toan', s: Session = Depends(get_session)):
    case = get_case(s, case_id)
    txns = s.execute(select(Transaction).where(Transaction.case_id == case_id)
                     .order_by(Transaction.tx_date, Transaction.txn_id)).scalars().all()
    ids = [t.txn_id for t in txns]
    hits = s.execute(select(RuleHit).where(RuleHit.txn_id.in_(ids))).scalars().all()
    hits_by = {}
    for h in hits:
        hits_by.setdefault(h.txn_id, []).append({'rule_id': h.rule_id, 'rule_name': RULE_NAMES[h.rule_id],
                                                 'severity': h.severity, 'message': h.message,
                                                 'related_txn_ids': h.related_txn_ids})
    analysis, calibrations = None, []
    if services.ready and txns:
        calibrations = services.calibration.for_case(s, ids)
        analysis = services.engine.case_for(ids, case.level, [c['text'] for c in calibrations])
    expl = s.execute(select(Explanation).where(Explanation.case_id == case_id)
                     .order_by(Explanation.id.desc())).scalars().all()
    decisions = s.execute(select(Decision).where(Decision.case_id == case_id).order_by(Decision.id)).scalars().all()
    reviews = s.execute(select(ReviewRequest).where(ReviewRequest.case_id == case_id)).scalars().all()
    return {
        'case': case_row(case),
        'allowed_actions': allowed_actions(case, role),
        'document_checks': list(checklist(s,case).values()),
        'transactions': [{'txn_id': t.txn_id, 'tx_date': t.tx_date.isoformat(), 'post_date': t.post_date.isoformat(),
                          'merchant': t.merchant, 'item_desc': t.item_desc, 'amount': t.amount, 'mcc_desc': t.mcc_desc,
                          'expense_group': t.expense_group, 'final_level': t.final_level,
                          'anomaly_tx_flag': t.anomaly_tx_flag, 'rule_hits': hits_by.get(t.txn_id, [])} for t in txns],
        'analysis': analysis,
        'calibrations': calibrations,
        'explanations': [{'id': e.id, 'kind': e.kind, 'model': e.model, 'created_at': e.created_at.isoformat(),
                          **e.payload} for e in expl],
        'decisions': [{'user': d.user, 'role': d.role, 'action': d.action, 'from': d.from_status, 'to': d.to_status,
                       'conclusion': d.conclusion, 'signal_feedback': d.signal_feedback, 'note': d.note,
                       'created_at': d.created_at.isoformat()} for d in decisions],
        'review_requests': [{'id': r.id, 'txn_id': r.txn_id, 'reason': r.reason, 'route_to': r.route_to,
                             'required_documents': r.required_documents, 'status': r.status, 'source': r.source,
                             'created_by': r.created_by} for r in reviews],
    }


class ExplainIn(BaseModel):
    force: bool = False
    user: str = 'ke_toan_1'


@app.post('/api/cases/{case_id:path}/explain')
def explain(case_id: str, body: ExplainIn, s: Session = Depends(get_session), svc=Depends(need_services)):
    from src.llm import explain_case
    case = get_case(s, case_id)
    if not body.force:
        cached = s.execute(select(Explanation).where(Explanation.case_id == case_id, Explanation.kind == 'giai_thich')
                           .order_by(Explanation.id.desc())).scalars().first()
        if cached:
            return {'cached': True, **cached.payload}
    ids = case_txn_ids(s, case_id)
    c = svc.engine.case_for(ids, case.level, [x['text'] for x in svc.calibration.for_case(s, ids)])
    chunks = svc.retriever.retrieve_for_case(svc.engine.retrieval_query(c), rule_ids=[h['rule_id'] for h in c['rule_hits']],
                                             signals=c['anomaly']['signals'], groups=[c['expense_group']['group']])
    s.commit()          # trả kết nối về pool trong lúc chờ LLM (có thể mất nhiều phút khi bị giới hạn tốc độ)
    try:
        out = explain_case(c, chunks)
    except RuntimeError as e:
        raise HTTPException(503, str(e))
    out['articles'] = {ch.id: {'title': ch.title, 'text': ch.text} for ch in chunks}
    s.add(Explanation(case_id=case.id, kind='giai_thich', model=out['model'], payload=out))
    s.add(AuditLog(case_id=case.id, user=body.user, action='sinh_giai_thich', detail={'model': out['model']}))
    s.commit()
    return {'cached': False, **out}


class ReceiptIn(BaseModel):
    user: str
    txn_id: str
    filename: str = ''
    media_type: str
    data_base64: str


RECEIPT_TYPES = {'image/jpeg': 'jpg', 'image/png': 'png', 'image/webp': 'webp'}
MAX_RECEIPT_BYTES = 8 * 1024 * 1024


@app.post('/api/cases/{case_id:path}/receipts')
def upload_receipt(case_id: str, body: ReceiptIn, s: Session = Depends(get_session)):
    """Nộp ảnh chứng từ cho một giao dịch của hồ sơ (R01): LLM chép thông tin, code kiểm tra (src/receipt.py)."""
    import base64
    import binascii
    import hashlib
    import uuid

    from src.receipt import assess, extract_receipt, reuse_check

    case = get_case(s, case_id)
    if body.txn_id not in case_txn_ids(s, case_id):
        raise HTTPException(422, f'Giao dịch {body.txn_id} không thuộc hồ sơ {case_id}')
    if body.media_type not in RECEIPT_TYPES:
        raise HTTPException(422, 'Chỉ nhận ảnh JPG, PNG hoặc WEBP')
    try:
        data = base64.b64decode(body.data_base64, validate=True)
    except (binascii.Error, ValueError):
        raise HTTPException(422, 'Dữ liệu ảnh không hợp lệ')
    if not data or len(data) > MAX_RECEIPT_BYTES:
        raise HTTPException(413, 'Ảnh rỗng hoặc lớn hơn 8 MB')
    try:
        from io import BytesIO

        from PIL import Image
        with Image.open(BytesIO(data)) as im:
            im.verify()
    except Exception:                                   # không phải ảnh, ảnh hỏng, ảnh quá nhiều điểm ảnh
        raise HTTPException(422, 'Không đọc được tệp ảnh. Hãy chọn ảnh JPG, PNG hoặc WEBP khác.')
    txn = s.get(Transaction, body.txn_id)
    folder = RECEIPT_DIR / re.sub(r'[^A-Za-z0-9_-]', '_', case.id)    # mã hồ sơ có '|', '*', '/'...
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / f'{uuid.uuid4().hex[:12]}.{RECEIPT_TYPES[body.media_type]}'
    path.write_bytes(data)
    s.commit()          # trả kết nối về pool trong lúc chờ LLM đọc ảnh
    try:
        read = extract_receipt(data, body.media_type)
    except Exception as e:                              # LLM không dùng được, từ chối ảnh, trả JSON hỏng...
        path.unlink(missing_ok=True)
        s.add(AuditLog(case_id=case.id, user=body.user, action='kiem_tra_chung_tu_loi',
                       detail={'txn_id': body.txn_id, 'error': f'{type(e).__name__}: {e}'[:300]}))
        s.commit()
        if isinstance(e, RuntimeError):
            raise HTTPException(503, f'Dịch vụ đọc ảnh tạm thời không dùng được: {e}')
        raise HTTPException(502, 'Không đọc được chứng từ từ ảnh này. Thử ảnh rõ hơn hoặc chụp lại.')
    digest = hashlib.sha256(data).hexdigest()
    earlier = s.scalars(select(Explanation.payload).where(Explanation.kind == 'chung_tu')).all()
    result = assess(read['fields'], {'currency': 'USD', 'amount': txn.amount, 'tx_date': txn.tx_date, 'merchant': txn.merchant},
                    extra=[reuse_check(read['fields'], digest, body.txn_id, earlier)])
    payload = {'txn_id': body.txn_id, 'sha256': digest, 'file': path.relative_to(RECEIPT_DIR).as_posix(), 'filename': body.filename,
               'fields': read['fields'], **result, 'latency_s': read['latency_s'], 'usage': read['usage']}
    s.add(Explanation(case_id=case.id, kind='chung_tu', model=read['model'] or '', payload=payload))
    s.add(AuditLog(case_id=case.id, user=body.user, action='kiem_tra_chung_tu',
                   detail={'txn_id': body.txn_id, 'ket_luan': result['ket_luan'], 'file': payload['file']}))
    s.commit()
    return payload


class VerificationIn(BaseModel):
    user: str
    role: str
    txn_id: str
    kind: str
    reference: str = Field(max_length=180)
    note: str = Field(max_length=2000)
    confirmed: bool
    original_checked: bool = False
    period: str = ''
    approver: str = Field(default='',max_length=150)
    receipt_id: int | None = None


@app.post('/api/cases/{case_id:path}/verify-document')
def confirm_document(case_id: str, body: VerificationIn, s: Session = Depends(get_session)):
    case = get_case(s,case_id)
    try:
        verify_document(s,case,**body.model_dump())
    except WorkflowError as exc:
        raise HTTPException(409,str(exc))
    s.commit()
    return {'txn_id':body.txn_id}


class ActionIn(BaseModel):
    action: str
    user: str
    role: str
    note: str = ''
    conclusion: str | None = None
    signal_feedback: dict[str, str] = Field(default_factory=dict)


@app.post('/api/cases/{case_id:path}/actions')
def do_action(case_id: str, body: ActionIn, s: Session = Depends(get_session)):
    case = get_case(s, case_id)
    try:
        apply_action(s, case, body.action, body.user, body.role, body.note, body.conclusion, body.signal_feedback)
    except WorkflowError as e:
        raise HTTPException(409, str(e))
    s.commit()
    return {'case': case_row(case), 'allowed_actions': allowed_actions(case, body.role)}


# ---------------------------------------------------------------- trợ lý hỏi đáp
class ChatIn(BaseModel):
    session_id: str
    message: str
    user: str = 'ke_toan_1'


@app.post('/api/chat')
def chat(body: ChatIn, svc=Depends(need_services)):
    asst = svc.chat(body.session_id)
    if not asst.lock.acquire(blocking=False):
        raise HTTPException(409, 'Trợ lý đang trả lời câu hỏi trước trong phiên này, vui lòng chờ')
    try:
        return asst.ask(body.message)
    except RuntimeError as e:
        raise HTTPException(503, str(e))
    finally:
        asst.lock.release()


class ConfirmIn(BaseModel):
    session_id: str
    user: str


@app.post('/api/review-proposals/{proposal_id}/confirm')
def confirm_proposal(proposal_id: str, body: ConfirmIn, s: Session = Depends(get_session), svc=Depends(need_services)):
    asst = svc.chats.get(body.session_id)
    req = asst.store.pending.get(proposal_id) if asst else None
    if req is None:
        raise HTTPException(404, 'Không tìm thấy đề xuất (có thể đã xác nhận hoặc phiên đã hết)')
    txn = s.get(Transaction, req['txn_id'])
    try:
        return asst.store.confirm(proposal_id, user=body.user, case_id=txn.case_id if txn else None)
    except KeyError:                       # bấm đúp: lần bấm kia đã xác nhận
        raise HTTPException(404, 'Đề xuất đã được xác nhận')


@app.get('/api/review-requests')
def review_requests(s: Session = Depends(get_session)):
    rows = s.execute(select(ReviewRequest).order_by(ReviewRequest.id.desc()).limit(200)).scalars().all()
    return [{'id': r.id, 'case_id': r.case_id, 'txn_id': r.txn_id, 'reason': r.reason, 'route_to': r.route_to,
             'required_documents': r.required_documents, 'status': r.status, 'source': r.source,
             'created_by': r.created_by, 'created_at': r.created_at.isoformat()} for r in rows]


@app.get('/api/transactions/{txn_id}')
def transaction(txn_id: str, s: Session = Depends(get_session)):
    t = s.get(Transaction, txn_id)
    if t is None:
        raise HTTPException(404, f'Không tìm thấy giao dịch {txn_id}')
    return {c.name: getattr(t, c.name) for c in Transaction.__table__.columns}


# ---------------------------------------------------------------- agent điều tra (hướng A)
from app.services import jobs  # noqa: E402


class InvestigateIn(BaseModel):
    strategy: Literal['agent', 'fixed', 'hybrid', 'evidence', 'reconcile'] = 'fixed'
    user: str
    role: str = 'ke_toan'


@app.post('/api/cases/{case_id:path}/investigate')
def investigate(case_id: str, body: InvestigateIn, s: Session = Depends(get_session), svc=Depends(need_services)):
    case = get_case(s, case_id)
    running = jobs.running(case_id)
    if running:
        return {'job_id': running}
    ids = case_txn_ids(s, case_id)
    notes = [x['text'] for x in svc.calibration.for_case(s, ids)]
    # Agent đề xuất HƯỚNG KẾT LUẬN: các thao tác của bước "Đang review" (Điều 6: cảnh báo cao không được Chấp nhận)
    allowed = [k for k, a in ACTIONS.items() if a.from_status == 'Đang review' and a.role == 'ke_toan'
               and not (k == 'chap_nhan' and case.level == 'Cảnh báo cao')]
    labels = {k: a.label for k, a in ACTIONS.items()}
    job_id, new = jobs.start(svc, case_id, ids, allowed, labels, body.user, level=case.level,
                             calibrations=notes, strategy=body.strategy)
    if new:
        s.add(AuditLog(case_id=case_id, user=body.user, action='bat_dau_dieu_tra', detail={'job_id': job_id, 'strategy': body.strategy}))
        s.commit()
    return {'job_id': job_id}


@app.get('/api/jobs/{job_id}')
def job_status(job_id: str):
    job = jobs.jobs.get(job_id)
    if job is None:
        raise HTTPException(404, 'Không tìm thấy phiên điều tra (máy chủ có thể đã khởi động lại)')
    return job


class ReviewFromDraftIn(BaseModel):
    user: str
    txn_id: str
    reason: str
    route_to: str
    required_documents: list[str] = Field(default_factory=list)


@app.post('/api/cases/{case_id:path}/review-requests')
def create_review_request(case_id: str, body: ReviewFromDraftIn, s: Session = Depends(get_session)):
    """Người dùng bấm xác nhận bản nháp yêu cầu review do agent soạn."""
    get_case(s, case_id)
    if body.route_to not in ('ke_toan', 'quan_ly'):
        raise HTTPException(422, 'Nơi nhận không hợp lệ')
    if body.txn_id not in case_txn_ids(s, case_id):
        raise HTTPException(422, f'Giao dịch {body.txn_id} không thuộc hồ sơ {case_id}')
    rr = ReviewRequest(case_id=case_id, txn_id=body.txn_id, reason=body.reason, route_to=body.route_to,
                       required_documents=body.required_documents, source='agent', created_by=body.user)
    s.add(rr)
    s.add(AuditLog(case_id=case_id, user=body.user, action='tao_yeu_cau_review', detail=body.model_dump()))
    s.commit()
    return {'id': rr.id, 'status': rr.status}


# ---------------------------------------------------------------- học từ phản hồi (hướng B)
from app.calibration import CalibrationError  # noqa: E402


@app.get('/api/calibration')
def calibration_state(s: Session = Depends(get_session), svc=Depends(need_services)):
    return svc.calibration.state(s)


class CalibrationDecisionIn(BaseModel):
    version: str
    key: str
    decision: str          # ap_dung | tu_choi | go_bo
    user: str
    role: str
    note: str = ''


@app.post('/api/calibration/decide')
def calibration_decide(body: CalibrationDecisionIn, s: Session = Depends(get_session), svc=Depends(need_services)):
    try:
        out = svc.calibration.decide(s, body.key, body.decision, body.user, body.role, body.note, version=body.version)
    except CalibrationError as e:
        raise HTTPException(409, str(e))
    s.commit()
    return out
