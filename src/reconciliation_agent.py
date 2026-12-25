"""Hybrid v7: reconcile before drafting and check the narrative."""
import re
import time
from src.agent import InvestigationAgent
from src.evidence_agent import GUIDE, assemble, evidence_schema
from src.hybrid import CHECKS, compact, mandatory
from src.llm import BAD_REPORT, SHORTER, chat_json, get_client, llm_view
from src.reconciliation import reconcile, reasoning_flags

INSTRUCTIONS = GUIDE + """
Nêu rõ bằng chứng trong reason: trùng số tiền, dấu hiệu chia nhỏ so với hạn mức, tình trạng duyệt
nhà cung cấp tùy cảnh báo. candidate_only và candidate_pair chỉ là ứng viên. conflicting_reference là khoản khác mã, không bù trừ. Dù tổng bằng
giao dịch, khi thiếu mã đơn không khẳng định đã hoàn. Giải thích khoản âm trong credit_review.
Khi có ứng viên hoàn đủ nhưng thiếu liên kết thì chưa đủ thông tin và cần yêu cầu chứng từ.
Nếu không có căn cứ bù trừ, khoản trùng hoặc chia nhỏ còn đáng lo. Khi price_doubled là true,
nêu tăng giá so với các kỳ trước, coi là dấu hiệu đáng lo. Giao dịch định kỳ ổn định có thể
giải thích được nhưng vẫn phải kiểm tra trạng thái nhà cung cấp. Không tự suy ra ý định."""


class ReconciliationAgent(InvestigationAgent):
    def run(self, txn_id, allowed_actions, action_labels=None, on_event=None, case_txn_ids=None,
            level=None, calibrations=()):
        emit = on_event or (lambda *_: None)
        start = time.monotonic()
        engine = self.engine
        case = engine.case_for(case_txn_ids, level, calibrations) if case_txn_ids else engine.case(txn_id)
        self._current_txn = tid = case['txn_id']
        rules = [h['rule_id'] for h in case['rule_hits']]
        chunks = self.retriever.required_for(rules,case['anomaly']['signals'],[case['expense_group']['group']])
        if not chunks:
            chunks = self.retriever.search(engine.retrieval_query(case), k=2)
        if not chunks:
            raise ValueError('Thiếu quy chế để kiểm tra.')
        articles = {c.id:dict(title=c.title,text=c.text) for c in chunks}
        rows, origins, facts, trace = {}, {}, {}, []
        keys = mandatory(case)[:min(8,self.max_tool_calls)]
        plan = [dict(tool=k,check=CHECKS[k],why='Tra cứu theo cảnh báo') for k in keys]
        emit('plan',plan)

        def remember(r, source):
            uid = r['txn_id']
            if uid != tid:
                rows[uid] = dict(date=r['ngay'],merchant=r['cua_hang'],item=r['mat_hang'],amount=r['so_tien'])
                origins.setdefault(uid,set()).add(source)

        for uid in dict.fromkeys(case_txn_ids or []):
            if uid != tid:
                row = engine.row(uid)
                remember(dict(txn_id=uid,ngay=row.tx_date.strftime('%d/%m/%Y'),cua_hang=row.merchant,
                              mat_hang=row.item_desc,so_tien=float(row.amount)), 'case')
        for k in keys:
            before = time.monotonic()
            if k == 'history':
                facts[k] = dict(engine.cardholder_history(tid))
                facts[k].pop('recent',None)
            else:
                result = self.tool('get_related_transactions',dict(txn_id=tid,kind=k),{})
                for item in result.get('giao_dich',[]):
                    remember(item,k)
                facts[k] = dict(count=result.get('so_giao_dich',0),limited=result.get('da_cat_bot',False))
                if result.get('error'):
                    facts[k]['error'] = result['error']
            trace.append(dict(step=len(trace)+1,tool=k,label=CHECKS[k],args={'txn_id':tid},
                              result_preview=compact(facts[k])[:220],error=facts[k].get('error'),
                              seconds=round(time.monotonic()-before,3)))
            emit('step',trace[-1])
        related, credits, signals = reconcile(case,rows,origins)
        total = signals['same_reference_credit_amount']
        unverified = any(r['basis'] != 'same_reference' for r in credits.values())
        selected = {tid,*related,*credits}
        context = sorted(set(rows)-selected)
        packet = dict(case=llm_view(case),related=related,credits=credits,lookups=facts,articles=articles,
                      actions={k:(action_labels or {}).get(k,k) for k in allowed_actions})
        packet['comparison'] = signals
        messages = [{'role':'system','content':INSTRUCTIONS},{'role':'user','content':compact(packet)}]
        schema = evidence_schema(articles, allowed_actions, credits)
        usage = dict(llm_calls=0,prompt_tokens=0,completion_tokens=0,api_time_s=0.0)
        client = self.client or get_client()
        served = set()
        sources = [compact(related),compact(credits),compact(facts),compact(signals)]
        if credits:
            sources.extend(compact({'credit_amount':x}) for x in [total,*[abs(r['amount']) for r in credits.values()]])
        emit('writing',None)
        report = None
        for attempt in range(2):
            try:
                out, data = chat_json(client,model=self.model,temperature=0.2,reasoning_effort='low',
                           messages=messages,max_completion_tokens=1700,
                           response_format={'type':'json_schema','json_schema':dict(
                               name='investigation',strict=True,schema=schema)})
            except RuntimeError:
                if report is None:
                    raise
                break                                    # hết hạn mức ở lần sửa: giữ báo cáo trước
            usage['llm_calls'] += 1
            if out is not None:
                served.add(getattr(out,'model',None) or self.model)
                for k in ('prompt_tokens','completion_tokens'):
                    usage[k] += getattr(out.usage,k,0) or 0
                usage['api_time_s'] += getattr(out.usage,'total_time',0) or 0
            if data is None:
                # Lần sửa bị hỏng thì giữ báo cáo trước cùng cảnh báo của nó, không làm mất hồ sơ.
                messages.append({'role':'user','content':SHORTER})
                continue
            report = assemble(data,tid,related,credits)
            warnings = self.validate(report,case,chunks,sources)
            if not report['citations']:
                warnings.append('Cần trích nguyên văn điều khoản liên quan.')
            if any(not f['text'].strip() for f in report['findings']):
                warnings.append('Giải thích từng nhóm bằng chứng được cung cấp.')
            if re.search(r'\b\d{6}-\d{6}\b', compact(data)):
                warnings.append('Bỏ mã giao dịch trong văn bản. Hệ thống tự gắn mã.')
            warnings += reasoning_flags(report,rules,unverified,signals.get('price_doubled',False))
            if not warnings:
                break
            messages.extend([{'role':'assistant','content':compact(data)},
                             {'role':'user','content':'Sửa lỗi sau. '+compact(warnings)}])
        if report is None:
            raise RuntimeError(BAD_REPORT)
        return dict(txn_id=tid,risk=case['risk'],plan=plan,trace=trace,report=report,warnings=warnings,
                    revisions=attempt,n_tool_calls=len(trace),observed_ids=sorted(selected),articles=articles,
                    model=', '.join(sorted(served)),latency_s=round(time.monotonic()-start,2),usage=usage,
                    strategy='reconcile',comparison=signals,
                    basis={k:v['basis'] for k,v in {**related,**credits}.items()},excluded_ids=context,
                    evidence_sources={t:sorted(origins[t]) for t in selected if t!=tid})
