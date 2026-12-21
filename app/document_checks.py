"""Manual document verification. Never infer confirmation from OCR alone."""
from sqlalchemy import select
from app.models import Transaction, RuleHit, AuditLog, Explanation

EVENT = 'xac_minh_chung_tu'
KINDS = {'hoa_don': 'Hóa đơn chi tiết', 'bang_ke': 'Bản kê mặt hàng',
         'giai_trinh': 'Giải trình mất hóa đơn có xác nhận của thủ trưởng'}


def checklist(s, case):
    rows = s.scalars(select(Transaction).where(Transaction.case_id == case.id)
                     .order_by(Transaction.txn_id)).all()
    flagged = set(s.scalars(select(RuleHit.txn_id).join(Transaction, RuleHit.txn_id == Transaction.txn_id)
                             .where(Transaction.case_id == case.id, RuleHit.rule_id == 'R01')))
    # Legacy imports may retain only the case-level rule.
    if not flagged and 'R01' in (case.rules or '').split(','):
        flagged.update(row.txn_id for row in rows)
    checks = {}
    for row in rows:
        late = (row.post_date - row.tx_date).days > 30
        if late or row.txn_id in flagged:
            checks[row.txn_id] = dict(txn_id=row.txn_id, amount=str(row.amount), r01=row.txn_id in flagged, late=late,
                                      date=row.tx_date.isoformat(), posted=row.post_date.isoformat(),
                                      verification=None)
    for entry in s.scalars(select(AuditLog).where(AuditLog.case_id == case.id,
                                                   AuditLog.action == EVENT).order_by(AuditLog.id)):
        d = entry.detail
        item = checks.get(d.get('txn_id'))
        if item and all(item[k] == d.get(k) for k in ('date','posted','r01','late','amount')):
            item['verification'] = dict(**d, user=entry.user, at=entry.created_at.isoformat())
    return checks


def verify_document(s, case, user, role, txn_id, kind, reference, note, confirmed,
                    original_checked=False, period='', approver='', receipt_id=None):
    from app.workflow import WorkflowError, FINAL
    s.refresh(case, with_for_update=True)
    if role != 'ke_toan' or not user.strip() or case.status in FINAL:
        raise WorkflowError('Chỉ kế toán được xác minh hồ sơ đang mở.')
    item = checklist(s,case).get(txn_id)
    if not item or kind not in KINDS or not confirmed or not reference.strip() or not note.strip():
        raise WorkflowError('Cần đúng giao dịch, loại giấy tờ, số tham chiếu, kết quả đối chiếu và xác nhận.')
    if kind == 'giai_trinh' and not approver.strip():
        raise WorkflowError('Thiếu người xác nhận giải trình mất hóa đơn.')
    if item['late']:
        import re
        if not original_checked or kind != 'hoa_don' or not re.fullmatch(r'[0-9]{4}-(0[1-9]|1[0-2])',period):
            raise WorkflowError('Điều 9 yêu cầu đối chiếu ngày trên hóa đơn gốc và ghi kỳ hạch toán.')
    if receipt_id is not None:
        doc = s.get(Explanation,receipt_id)
        if not (doc and doc.kind == 'chung_tu' and doc.case_id == case.id and
                doc.payload.get('txn_id') == txn_id and doc.payload.get('ket_luan') == 'khop'
                and kind == 'hoa_don'):
            raise WorkflowError('Chứng từ đính kèm không khớp giao dịch. Cần kiểm tra lại bản gốc.')
    item.pop('verification')
    detail = dict(**item,kind=kind,reference=reference.strip(),note=note.strip(),period=period,
                  original_checked=original_checked,approver=approver.strip(),receipt_id=receipt_id)
    s.add(AuditLog(case_id=case.id,user=user,action=EVENT,detail=detail))
    s.flush()


def require_documents(s,case):
    from app.workflow import WorkflowError
    missing = [t for t,r in checklist(s,case).items() if not r['verification']]
    if missing:
        raise WorkflowError('Chưa xác minh chứng từ theo Điều 7 hoặc Điều 9 cho ' + ', '.join(missing))
