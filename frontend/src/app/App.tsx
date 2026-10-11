import { BrowserRouter } from 'react-router-dom'
import { ThemeProvider } from './theme'
import { StageContextProvider } from '../state/StageContext'
import { SessionProvider } from '../marketplace/SessionProvider'
import { AppRouter } from './router'

export function App() {
  return (
    <ThemeProvider>
      <BrowserRouter>
        <StageContextProvider>
          {/* Idle until a marketplace screen uses the session: research pages never call /auth/me. */}
          <SessionProvider>
            <AppRouter />
          </SessionProvider>
        </StageContextProvider>
      </BrowserRouter>
    </ThemeProvider>
  )
}
