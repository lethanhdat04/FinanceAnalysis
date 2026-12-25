import { useMutation, useQuery, useQueryClient } from '@tanstack/react-query'
import { useEffect, useState } from 'react'
import { agentApi, ApiError, type AgentJob, type AgentStrategy, type AgentRun, type AgentStep, type CaseDetail, type Meta } from '../api'
import { ErrorNote, PolicyNotes, Section } from '../components'
import { useUser } from '../user'

const ASSESSMENT = {
  dang_lo_ngai: { label: 'Đáng lo ngại', cls: 'as-bad' },
  co_the_giai_thich: { label: 'Có thể giải thích', cls: 'as-ok' },
  chua_du_thong_tin: { label: 'Chưa đủ thông tin', cls: 'as-unknown' },
} as const

const STRATEGIES: Record<AgentStrategy, string> = {
  fixed: 'Lấy sẵn dữ liệu',
  agent: 'Agent tự lập kế hoạch',
  evidence: 'Hệ thống chọn bằng chứng',
  reconcile: 'Hệ thống đối chiếu khoản hoàn',
  hybrid: 'Tra cứu theo cảnh báo',
}
const MAIN: AgentStrategy[] = ['fixed', 'agent']
const TRIAL: AgentStrategy[] = ['hybrid', 'evidence', 'reconcile']
const HELP: Record<AgentStrategy, string> = {
  fixed: 'Hệ thống chạy sẵn sáu truy vấn cố định rồi AI viết báo cáo. Đạt kết quả tốt hơn agent tự lập kế hoạch trong các bộ thử.',
  agent: 'AI tự lập kế hoạch và chọn công cụ tra cứu ở từng bước. Thường lâu hơn và tốn nhiều lượt gọi AI hơn.',
  evidence: 'Hệ thống tự chọn giao dịch làm bằng chứng. AI chỉ giải thích và đề xuất cách xử lý.',
  reconcile: 'Hệ thống ghép các khoản hoàn với khoản chi khi không có mã đơn, rồi AI giải thích. Phù hợp khi nghi thu trùng.',
  hybrid: 'Hệ thống tra cứu theo loại cảnh báo. AI chọn thêm tối đa hai lần tra cứu khi thiếu dữ liệu.',
}

// Tên tiếng Việt của công cụ và loại truy vấn; báo cáo đã lưu trước đây có thể thiếu nhãn.
const TOOL: Record<string, string> = {
  get_related_transactions: 'Giao dịch liên quan',
  get_cardholder_history: 'Lịch sử người chi',
  get_merchant_profile: 'Hồ sơ nhà cung cấp',
  check_budget: 'Ngân sách',
  search_policy: 'Quy chế',
  get_past_decisions: 'Kết luận trước đây',
}
const QUERY: Record<string, string> = {
  cung_ngay: 'cùng ngày',
  cung_cua_hang_30_ngay: 'cùng cửa hàng trong 30 ngày',
  cung_cua_hang_6_thang: 'cùng cửa hàng trong 6 tháng',
  lien_quan_rule: 'liên quan quy tắc',
  cung_mat_hang: 'cùng mặt hàng',
  doi_ung: 'khoản hoàn',
}

const stepText = (t: AgentStep) =>
  `${t.label ?? TOOL[t.tool] ?? t.tool}: ${Object.values(t.args).map((v) => QUERY[String(v)] ?? String(v)).join(', ')}`

const PHASE = {
  lap_ke_hoach: 'Đang lập kế hoạch điều tra',
  dieu_tra: 'Đang thu thập bằng chứng',
  viet_ho_so: 'Đang viết hồ sơ và tự kiểm tra',
  xong: 'Xong',
} as const

export default function AgentPanel({ d, meta }: { d: CaseDetail; meta: Meta }) {
  const qc = useQueryClient()
  const { user } = useUser()
  const [strategy, setStrategy] = useState<AgentStrategy>('fixed')
  // Giữ mã phiên đang chạy theo hồ sơ: đổi vai trò hay sang trang khác rồi quay lại vẫn theo dõi tiếp được.
  const jobKey = ['job-cua-ho-so', d.case.id]
  const [jobId, setJobId] = useState<string | null>(() => qc.getQueryData<string>(jobKey) ?? null)
  const saved = d.explanations.find((e) => e.kind === 'dieu_tra') as unknown as AgentRun | undefined

  const start = useMutation({
    mutationFn: () => agentApi.start(d.case.id, user.id, user.role, strategy),
    onSuccess: (r) => {
      qc.setQueryDefaults(['job-cua-ho-so'], { gcTime: Infinity })
      qc.setQueryData(jobKey, r.job_id)
      setJobId(r.job_id)
      qc.invalidateQueries({ queryKey: ['job', r.job_id] })       // cùng mã phiên cũ thì vẫn hỏi lại
    },
  })
  const job = useQuery({
    queryKey: ['job', jobId],
    queryFn: () => agentApi.job(jobId!),
    enabled: Boolean(jobId),
    // dừng hỏi khi job xong, lỗi, hoặc không còn trên máy chủ (vd máy chủ khởi động lại thì trả 404)
    refetchInterval: (q) => (q.state.error || q.state.data?.status !== 'dang_chay' ? false : 2500),
    retry: (n, e) => !(e instanceof ApiError && e.status === 404) && n < 3,
  })
  const finished = Boolean(jobId && job.data && job.data.status !== 'dang_chay')
  const lost = Boolean(jobId && job.error)
  useEffect(() => {
    if (!finished) return
    qc.removeQueries({ queryKey: ['job-cua-ho-so', d.case.id] })
    if (job.data?.status === 'xong') setJobId(null)       // giữ job lỗi để hiện thông báo
    qc.invalidateQueries({ queryKey: ['case', d.case.id] })
  }, [finished, job.data?.status, qc, d.case.id])

  // máy chủ khởi động lại thì phiên không còn: bỏ mã đã giữ để lần mở sau không báo lỗi nữa
  const gone = job.error instanceof ApiError && job.error.status === 404
  useEffect(() => {
    if (gone) qc.removeQueries({ queryKey: ['job-cua-ho-so', d.case.id] })
  }, [gone, qc, d.case.id])

  const running = start.isPending || (!lost && Boolean(jobId) && (job.isPending || job.data?.status === 'dang_chay'))
  return (
    <Section
      title="Hồ sơ điều tra của agent"
      aside={
        <button type="button" className="btn" disabled={running} aria-busy={running} onClick={() => start.mutate()}>
          {running ? 'Agent đang điều tra…' : saved ? 'Điều tra lại' : 'Cho agent điều tra'}
        </button>
      }
    >
      <div className="strategy">
        <label className="field">
          Cách điều tra
          <select
            value={strategy}
            disabled={running}
            aria-describedby="strategy-help"
            onChange={(e) => setStrategy(e.target.value as AgentStrategy)}
          >
            {MAIN.map((x) => <option key={x} value={x}>{STRATEGIES[x]}</option>)}
            <optgroup label="Phương án thử nghiệm">
              {TRIAL.map((x) => <option key={x} value={x}>{STRATEGIES[x]}</option>)}
            </optgroup>
          </select>
        </label>
        <p className="hint" id="strategy-help">{HELP[strategy]} Agent chỉ đề xuất, bạn quyết định cách xử lý.</p>
      </div>
      {start.error && <ErrorNote error={start.error} />}
      {job.data?.status === 'loi' && <ErrorNote error={new Error(job.data.error ?? 'Agent gặp lỗi')} />}
      {lost && (
        <ErrorNote error={new Error('Không theo dõi được phiên điều tra (máy chủ có thể đã khởi động lại). Bấm điều tra lại để chạy phiên mới.')} />
      )}
      {running && job.data && <Progress job={job.data} />}
      {!running && !saved && (
        <p className="empty">
          Chọn cách điều tra và bấm “Cho agent điều tra” để tạo hồ sơ đầu tiên.
        </p>
      )}
      {!running && saved && <Report run={saved} d={d} meta={meta} />}
    </Section>
  )
}

function Progress({ job }: { job: AgentJob }) {
  return (
    <div className="agent-live" aria-live="polite">
      <p className="phase">{job.strategy && STRATEGIES[job.strategy] + ' · '}{PHASE[job.phase]}</p>
      {job.plan.length > 0 && (
        <ol className="steps">
          {job.plan.map((p, i) => {
            const done = job.trace.some((t) => t.tool === p.tool)
            return (
              <li key={i} className={done ? 'done' : ''}>
                {p.check}
              </li>
            )
          })}
        </ol>
      )}
      {job.plan.length === 0 && job.trace.length > 0 && (
        <ol className="steps">
          {job.trace.map((t) => <li key={t.step} className="done">{stepText(t)}</li>)}
        </ol>
      )}
    </div>
  )
}

function Report({ run, d, meta }: { run: AgentRun; d: CaseDetail; meta: Meta }) {
  const r = run.report
  const { user } = useUser()
  const qc = useQueryClient()
  const create = useMutation({
    mutationFn: () =>
      agentApi.createReview(d.case.id, {
        user: user.id,
        txn_id: run.txn_id,
        reason: r.draft_review_request.reason,
        route_to: r.draft_review_request.route_to,
        required_documents: r.draft_review_request.required_documents,
      }),
    onSuccess: () => {
      qc.invalidateQueries({ queryKey: ['case', d.case.id] })
      qc.invalidateQueries({ queryKey: ['review-requests'] })
    },
  })
  const alreadyCreated = d.review_requests.some((x) => x.source === 'agent' && x.reason === r.draft_review_request.reason)
  const action = r.recommended_action === 'khong_de_xuat' ? null : meta.actions[r.recommended_action]?.label

  return (
    <div className="memo">
      <div className="memo-body">
        {r.final_assessment && ASSESSMENT[r.final_assessment] && (
          <strong>Kết luận chung · {ASSESSMENT[r.final_assessment].label}</strong>
        )}
        <p className="memo-summary">{r.summary}</p>
        {run.strategy && (
          <p className="hint">
            {STRATEGIES[run.strategy]}
            {run.strategy === 'hybrid' && (run.expanded?.length ? ` · Thêm ${run.expanded.length} truy vấn` : ' · Dùng truy vấn ban đầu')}
            {' · '}{run.usage.llm_calls} lượt gọi mô hình
            {' · '}{(run.usage.prompt_tokens + run.usage.completion_tokens).toLocaleString('vi-VN')} token
          </p>
        )}
        {run.warnings.length > 0 && <p className="over" role="alert">Cần kiểm tra lại. {run.warnings.join(' · ')}</p>}
        <h3>Phát hiện</h3>
        <ul className="agent-findings">
          {r.findings.map((f, i) => (
            <li key={i}>
              <span className={`assess ${ASSESSMENT[f.assessment].cls}`}>{f.role === 'credit' ? 'Đối chiếu khoản hoàn' : f.role === 'counter' ? 'Bằng chứng phản biện' : ASSESSMENT[f.assessment].label}</span>
              {f.text}
              <span className="evidence">Bằng chứng: {f.evidence.join(', ')}</span>
            </li>
          ))}
        </ul>
        {run.comparison && (
          <p className="hint">
            {run.comparison.pair_count > 0 && `Có ${run.comparison.pair_count} cặp hoàn có tổng bằng số tiền chính. `}
            {run.comparison.ambiguous && 'Có nhiều cách ghép. '}
            {Object.values(run.basis ?? {}).some((x) => x.startsWith('candidate')) && 'Giao dịch ứng viên cần đối chiếu với chứng từ gốc. '}
            {run.comparison.price_doubled && 'Số tiền ít nhất gấp đôi trung vị các kỳ trước.'}
          </p>
        )}
        {(run.strategy === 'evidence' || run.strategy === 'reconcile') && (
          <details>
            <summary>Nguồn bằng chứng do hệ thống chọn</summary>
            <p>Giao dịch chính · {run.txn_id}</p>
            {Object.entries(run.evidence_sources ?? {}).map(([id, sources]) => (
              <p key={id}>{id}{run.basis?.[id]?.startsWith('candidate') ? ' (ứng viên)' : run.basis?.[id] === 'conflicting_reference' ? ' (khác mã đơn)' : ''} · {sources.map((s) => run.plan.find((p) => p.tool === s)?.check ?? 'Cùng hồ sơ').join(', ')}</p>
            ))}
            <p className="hint">{run.excluded_ids?.length ?? 0} giao dịch tra cứu thêm đã được loại khỏi bằng chứng.</p>
          </details>
        )}
        {r.context_ids?.length ? (
          <p className="hint">Giao dịch tham khảo thêm · {r.context_ids.join(', ')}</p>
        ) : null}
        <h3>Cần kiểm tra</h3>
        <ul>
          {r.items_to_verify.map((x, i) => <li key={i}>{x}</li>)}
        </ul>
        <div className="recommend">
          <h3>Agent đề xuất</h3>
          <p>
            <strong>{action ?? 'Chưa đủ căn cứ để đề xuất'}</strong>
            {'. '}
            {r.recommendation_reason}
          </p>
          <p className="hint">Bạn quyết định ở phần Xử lý hồ sơ; agent không thực hiện thao tác.</p>
        </div>
        {r.draft_review_request.needed && (
          <div className="proposal">
            <h3>Bản nháp yêu cầu review</h3>
            <p>
              {r.draft_review_request.reason.replace(/[.\s]+$/, '')}. Gửi {r.draft_review_request.route_to === 'quan_ly' ? 'quản lý' : 'kế toán'}; chứng
              từ: {r.draft_review_request.required_documents.join(', ') || 'không'}.
            </p>
            {alreadyCreated || create.isSuccess ? (
              <p className="ok">Đã tạo yêu cầu review.</p>
            ) : (
              <button type="button" className="btn-primary" disabled={create.isPending} onClick={() => create.mutate()}>
                Tạo yêu cầu review theo bản nháp
              </button>
            )}
            {create.error && <ErrorNote error={create.error} />}
          </div>
        )}
      </div>
      <PolicyNotes citations={r.citations} articles={run.articles} />
      <footer className="memo-foot">
        <details>
          <summary>
            Các bước đã thực hiện: {run.n_tool_calls} lần tra cứu, {run.revisions} lần tự sửa, {run.latency_s.toLocaleString('vi-VN')}{' '}
            giây
          </summary>
          {run.plan.length > 0 && (
            <>
              <h3>Kế hoạch</h3>
              <ol>
                {run.plan.map((p, i) => (
                  <li key={i}>
                    {p.check} <span className="muted">({p.why})</span>
                  </li>
                ))}
              </ol>
            </>
          )}
          <h3>Tra cứu đã thực hiện</h3>
          <ol>
            {run.trace.map((t) => (
              <li key={t.step}>
                {stepText(t)}
                {t.error && <span className="over"> (lỗi: {t.error})</span>}
              </li>
            ))}
          </ol>
          <p>
            {run.model}, {run.usage.llm_calls} lượt gọi LLM, {(run.usage.prompt_tokens + run.usage.completion_tokens).toLocaleString('vi-VN')}{' '}
            token
          </p>
        </details>
      </footer>
    </div>
  )
}
