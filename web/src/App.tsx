import { useState } from 'react'
import { NavLink, Route, Routes, useLocation } from 'react-router-dom'
import { Icon, PageErrorBoundary } from './components'
import Assistant from './pages/Assistant'
import Calibration from './pages/Calibration'
import CaseDetail from './pages/CaseDetail'
import CaseList from './pages/CaseList'
import Reviews from './pages/Reviews'
import { USERS, useUser } from './user'

const ROLE_LABEL = { ke_toan: 'Kế toán', quan_ly: 'Quản lý' } as const

const NAV = [
  { to: '/', label: 'Hồ sơ cần xem', icon: 'shield', end: true },
  { to: '/tro-ly', label: 'Trợ lý tra cứu', icon: 'search' },
  { to: '/yeu-cau-review', label: 'Yêu cầu review', icon: 'check' },
  { to: '/hieu-chinh', label: 'Hiệu chỉnh cảnh báo', icon: 'settings' },
]

function sectionTitle(path: string) {
  if (path.startsWith('/ho-so/')) return 'Hồ sơ cần xem'
  return NAV.find((n) => n.to === path)?.label ?? 'Kiểm soát chi tiêu'
}

type Theme = 'light' | 'dark'
function useTheme() {
  const [theme, setTheme] = useState<Theme>(() => (document.documentElement.dataset.theme as Theme) ?? 'light')
  const toggle = () => {
    const next: Theme = theme === 'dark' ? 'light' : 'dark'
    document.documentElement.dataset.theme = next
    try {
      localStorage.setItem('theme', next)
    } catch {
      /* bỏ qua nếu trình duyệt chặn lưu trữ */
    }
    setTheme(next)
  }
  return { theme, toggle }
}

export default function App() {
  const { user, setUserId } = useUser()
  const { theme, toggle } = useTheme()
  const { pathname } = useLocation()
  return (
    <div className="shell">
      <a className="skip-link" href="#noi-dung">
        Bỏ qua menu, tới nội dung
      </a>
      <nav className="dock" aria-label="Điều hướng chính">
        <span className="brand-mark" aria-hidden="true">
          <Icon name="check" />
        </span>
        <div className="dock-links">
          {NAV.map((n) => (
            <NavLink key={n.to} to={n.to} end={n.end} className="dock-link" aria-label={n.label}>
              <Icon name={n.icon} />
              <span className="dock-label">{n.label}</span>
            </NavLink>
          ))}
        </div>
        <button
          type="button"
          className="dock-link theme-toggle"
          onClick={toggle}
          aria-pressed={theme === 'dark'}
          aria-label="Giao diện tối"
        >
          <Icon name={theme === 'dark' ? 'moon' : 'sun'} />
          <span className="dock-label">{theme === 'dark' ? 'Đang dùng giao diện tối' : 'Đang dùng giao diện sáng'}</span>
        </button>
      </nav>

      <div className="workspace">
        <header className="topbar">
          <div className="topbar-title">
            <span className="brand-name">Kiểm soát chi tiêu</span>
            <span className="crumb">{sectionTitle(pathname)}</span>
          </div>
          <label className="who">
            <Icon name="user" />
            <span className="sr-only">Đang làm việc với vai trò</span>
            <select value={user.id} onChange={(e) => setUserId(e.target.value)}>
              {USERS.map((u) => (
                <option key={u.id} value={u.id}>
                  {u.name} ({ROLE_LABEL[u.role]})
                </option>
              ))}
            </select>
          </label>
        </header>
        <main className="page" id="noi-dung" tabIndex={-1}>
          <PageErrorBoundary key={pathname}>
            <Routes>
              <Route path="/" element={<CaseList />} />
              <Route path="/ho-so/:id" element={<CaseDetail />} />
              <Route path="/tro-ly" element={<Assistant />} />
              <Route path="/yeu-cau-review" element={<Reviews />} />
              <Route path="/hieu-chinh" element={<Calibration />} />
              <Route path="*" element={<p className="empty">Không tìm thấy trang này.</p>} />
            </Routes>
          </PageErrorBoundary>
        </main>
      </div>
    </div>
  )
}
